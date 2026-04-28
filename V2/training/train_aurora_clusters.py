#!/usr/bin/env python3
"""Phase-aware trainer for AURORA Au/Ag cluster data.

This is an initial research trainer. It builds one configuration model per
item, relaxes carrier latents per geometry, and carries trainable global
parameter values forward between items/checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aurora_active_space import default_device, initialize_carriers
from aurora_dynamics import relax_electrons
from ReaxFF_lite import AuroraHostLattice
from aurora_net import AuroraNet, tensor_breakdown_to_float

from aurora_parameter_groups import (
    compatible_load_trainable_state,
    make_parameter_groups,
    thaw_active_latents,
    trainable_state_dict,
)


def build_host(elements, R):
    unique = sorted(set(elements))
    element_to_type = {e: i for i, e in enumerate(unique)}
    atom_types = torch.tensor([element_to_type[e] for e in elements], dtype=torch.long, device=R.device)
    n_elem = len(unique)
    has_pi = torch.zeros((n_elem, n_elem), dtype=torch.bool, device=R.device)
    has_pi2 = torch.zeros((n_elem, n_elem), dtype=torch.bool, device=R.device)
    return AuroraHostLattice(n_elem, atom_types, has_pi, has_pi2, device=str(R.device), element_symbols=unique)


def build_model_for_item(item, phase, device):
    R = item["R"].to(device=device, dtype=torch.float32)
    elements = list(item["atoms"])
    charge = int(item["charge"])
    injected = 1 if charge == -1 else 0
    init = initialize_carriers(elements, R, mode="metal-explicit", injected_electrons=injected)
    model = AuroraNet(
        elements,
        init,
        host=build_host(elements, R),
        strict_neutrality=(charge == 0),
        allow_net_charge=(charge != 0),
    ).to(device)
    return model, R


def force_from_energy(model, R, create_graph: bool = True):
    R = R.detach().clone().requires_grad_(True)
    E, info = model(R)
    F = -torch.autograd.grad(E, R, create_graph=create_graph)[0]
    return E, F, info, R


def carrier_guard_loss(model, R, info):
    x = model.active.x
    zero = R.sum() * 0.0
    if x.numel() == 0:
        return zero
    s = model.active.s
    c1 = model.active.c1_effective
    C2 = model.active.C2
    # Only penalise collapse for MOBILE carriers. Frozen d-band carriers legitimately
    # sit at r≈0 on their home nucleus (Pauli core) — checking them would fire always.
    mob = model.active.mobile
    loss = zero
    if mob.any():
        x_mob = x[mob]
        r_ne_mob = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1).clamp(min=1e-8)
        loss = loss + 100.0 * torch.relu(0.045 - r_ne_mob.min()).pow(2)
    loss = loss + 1.0 * torch.relu(s.max() - 6.0).pow(2)
    loss = loss + 1.0 * torch.relu(0.15 - s.min()).pow(2)
    loss = loss + 0.1 * torch.relu(c1.norm(dim=1).max() - 3.0).pow(2)
    loss = loss + 0.1 * torch.relu(C2.flatten(1).norm(dim=1).max() - 3.0).pow(2)
    return loss


def carrier_metrics(model, R, info):
    x = model.active.x.detach()
    if x.numel() == 0:
        return {
            "min_r_Ne": float("nan"), "min_r_Ne_mobile": float("nan"),
            "mean_s": float("nan"), "max_s": float("nan"),
            "max_c1": 0.0, "max_C2": 0.0, "ownership_entropy": float("nan"),
        }
    w = info["ownership"].detach().clamp(min=1e-12)
    entropy = -(w * w.log()).sum(dim=0).mean()
    R_d = R.detach()
    min_r_all = float((R_d[:, None, :] - x[None, :, :]).norm(dim=-1).min().cpu())
    mob = model.active.mobile
    if mob.any():
        x_mob = x[mob]
        min_r_mob = float((R_d[:, None, :] - x_mob[None, :, :]).norm(dim=-1).min().cpu())
    else:
        min_r_mob = float("nan")
    return {
        "min_r_Ne": min_r_all,
        "min_r_Ne_mobile": min_r_mob,
        "mean_s": float(model.active.s.detach().mean().cpu()),
        "max_s": float(model.active.s.detach().max().cpu()),
        "max_c1": float(model.active.c1_effective.detach().norm(dim=1).max().cpu()),
        "max_C2": float(model.active.C2.detach().flatten(1).norm(dim=1).max().cpu()),
        "ownership_entropy": float(entropy.cpu()),
    }


def load_dataset(path, phase, max_items=None):
    items = torch.load(path, map_location="cpu", weights_only=False)
    if phase == 1:
        items = [x for x in items if int(x["charge"]) == 0]
    elif phase in {2, 3}:
        items = [x for x in items if int(x["charge"]) in {0, -1}]
    if max_items is not None:
        items = items[:max_items]
    if not items:
        raise ValueError(f"no usable items in {path} for phase {phase}")
    return items


def get_group_key(item):
    """Hashable identity for the isomer family of an item.  Matches build_trainset_from_orca.py."""
    return (item.get("element"), item.get("n"), item.get("charge"))


def precompute_group_references(dataset, phase, device, relax_steps, relax_lr,
                                carried_state, old_elements=None):
    """Compute predicted energy for each group's lowest-energy (dE=0) geometry.

    Only groups that contain at least one non-reference item (dE > 0) are
    evaluated; pure-reference groups are skipped for efficiency.

    Returns dict: group_key -> float  (E_pred in kcal/mol, graph-detached).

    Raises ValueError if a group has non-zero dE items but no reference item.
    """
    # Collect reference candidate and nonref flag per group.
    groups: dict = {}
    for item in dataset:
        dE = float(item["dE_family_kcal"])
        key = get_group_key(item)
        if key not in groups:
            groups[key] = {"ref": None, "has_nonref": False}
        if abs(dE) < 1e-6:
            groups[key]["ref"] = item
        else:
            groups[key]["has_nonref"] = True

    ref_E_pred: dict = {}
    for key, ginfo in groups.items():
        if not ginfo["has_nonref"]:
            continue
        ref_item = ginfo["ref"]
        if ref_item is None:
            raise ValueError(
                f"group {key} has non-zero dE_family_kcal items but no reference "
                f"item (dE=0) in dataset.  Cannot compute relative-energy loss."
            )
        model, R = build_model_for_item(ref_item, phase, device)
        make_parameter_groups(model, phase)
        if carried_state is not None:
            compatible_load_trainable_state(model, carried_state, old_elements=old_elements)
        if relax_steps > 0:
            thaw_active_latents(model)
            relax_electrons(model, R, n_inner=relax_steps, lr=relax_lr)
        with torch.no_grad():
            E_pred, _ = model(R.detach())
        ref_E_pred[key] = float(E_pred.item())

    return ref_E_pred


def phase_loss(model, item, phase, device, ref_E_pred=None, create_graph: bool = True):
    R = item["R"].to(device=device, dtype=torch.float32)
    E_ref = item["E_kcal"].to(device=device, dtype=torch.float32)
    F_ref = item["F_kcal_A"].to(device=device, dtype=torch.float32)
    dE_kcal = float(item["dE_family_kcal"])

    E_pred, F_pred, info, R_req = force_from_energy(model, R, create_graph=create_graph)
    loss_F = (F_pred - F_ref).pow(2).mean()
    loss_E_abs = (E_pred - E_ref).pow(2)

    zero = R_req.sum() * 0.0
    if abs(dE_kcal) > 1e-6:
        if ref_E_pred is None:
            raise ValueError(
                f"item {item.get('id')} has dE_family_kcal={dE_kcal:.4f} kcal/mol "
                "but ref_E_pred was not provided.  Call precompute_group_references "
                "before phase_loss for items with non-zero dE."
            )
        dE_t = torch.tensor(dE_kcal, device=device, dtype=torch.float32)
        ref_t = torch.tensor(ref_E_pred, device=device, dtype=torch.float32)
        loss_relE = (E_pred - ref_t - dE_t).pow(2)
    else:
        loss_relE = zero

    guard = carrier_guard_loss(model, R_req, info)

    if phase == 1:
        loss = 1.0 * loss_F + 1e-6 * loss_E_abs + guard
    else:
        loss = 1.0 * loss_F + 1e-4 * loss_E_abs + 1e-4 * loss_relE + guard

    return {
        "loss": loss,
        "loss_F": loss_F.detach(),
        "loss_E_abs": loss_E_abs.detach(),
        "loss_relE": loss_relE.detach(),
        "loss_guard": guard.detach(),
        "info": info,
        "R": R_req,
    }


GATE_FILE = ROOT / "results" / "sanity" / "ag2_gate_passed.json"


def _check_ag2_gate():
    if not GATE_FILE.exists():
        raise RuntimeError(
            f"Ag₂ sanity gate not passed.\n"
            f"Run the following and ensure all pass before cluster training:\n"
            f"  python scripts/test4_carrier_wall.py\n"
            f"  python scripts/test3_electron_localization.py\n"
            f"  python scripts/sanity_bond_curve.py --relax-steps 80\n"
            f"  python training/train_ag2_sanity.py --dry-run\n"
            f"Gate file expected at: {GATE_FILE}"
        )


def train(args):
    _check_ag2_gate()
    device = default_device(args.device)
    dataset = load_dataset(args.dataset, args.phase, args.max_items)
    dataset_elements = sorted(set(e for item in dataset for e in item["atoms"]))
    ckpt_path = Path(args.checkpoint)
    log_path = Path(args.log)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    carried_state = None
    old_elements = None  # element list of the model that produced carried_state
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        carried_state = ckpt["trainable_state"]
        old_elements = ckpt.get("elements", None)

    write_header = not log_path.exists() or not args.resume
    with open(log_path, "a", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "epoch", "item", "loss", "loss_F", "loss_E_abs", "loss_relE", "loss_guard",
                "E_total", "E_host", "E_coul", "E_Ne", "E_ee", "E_wall_Ne", "E_exchange",
                "E_corr", "E_aniso_ne", "E_constraints", "min_r_Ne", "min_r_Ne_mobile",
                "mean_s", "max_s", "max_c1", "max_C2", "ownership_entropy", "explicit_total_charge",
            ],
        )
        if write_header:
            writer.writeheader()

        for epoch in range(args.epochs):
            epoch_ref_E = precompute_group_references(
                dataset, args.phase, device,
                args.relax_steps, args.relax_lr,
                carried_state, old_elements=old_elements,
            )

            for idx, item in enumerate(dataset):
                model, R = build_model_for_item(item, args.phase, device)
                pg = make_parameter_groups(model, args.phase)
                if carried_state is not None:
                    compatible_load_trainable_state(model, carried_state, old_elements=old_elements)

                if args.relax_steps > 0:
                    thaw_active_latents(model)
                    relax_electrons(model, R, n_inner=args.relax_steps, lr=args.relax_lr)
                    pg = make_parameter_groups(model, args.phase)

                optimizer = torch.optim.AdamW(pg, betas=(0.9, 0.99)) if pg else None
                if optimizer is None:
                    raise RuntimeError("no trainable parameter groups for selected phase")

                ref_E = epoch_ref_E.get(get_group_key(item))
                optimizer.zero_grad(set_to_none=True)
                parts = phase_loss(model, item, args.phase, device, ref_E_pred=ref_E,
                                   create_graph=args.create_graph)
                loss = parts["loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss for item {item.get('id', idx)}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                model.active.project_in_place()

                carried_state = trainable_state_dict(model)
                old_elements = sorted(set(model.elements))

                breakdown = tensor_breakdown_to_float(parts["info"]["breakdown"])
                metrics = carrier_metrics(model, parts["R"], parts["info"])
                row = {
                    "epoch": epoch,
                    "item": item.get("id", str(idx)),
                    "loss": float(loss.detach().cpu()),
                    "loss_F": float(parts["loss_F"].cpu()),
                    "loss_E_abs": float(parts["loss_E_abs"].cpu()),
                    "loss_relE": float(parts["loss_relE"].cpu()),
                    "loss_guard": float(parts["loss_guard"].cpu()),
                    "explicit_total_charge": model.validate_charge_policy(),
                    **{k: breakdown.get(k, float("nan")) for k in [
                        "E_total", "E_host", "E_coul", "E_Ne", "E_ee", "E_wall_Ne",
                        "E_exchange", "E_corr", "E_aniso_ne", "E_constraints",
                    ]},
                    **metrics,
                }
                writer.writerow(row)
                fh.flush()
                min_r_mob = metrics.get("min_r_Ne_mobile", float("nan"))
                if args.fail_on_collapse and min_r_mob < args.min_r_ne:
                    raise RuntimeError(
                        f"carrier collapse: min_r_Ne_mobile={min_r_mob:.4f} for {row['item']}"
                    )

            torch.save({
                "phase": args.phase,
                "epoch": epoch,
                "trainable_state": carried_state,
                "elements": old_elements,
            }, ckpt_path)
            print(f"epoch {epoch} complete; checkpoint {ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="training/trainset/auag_orca_trainset.pt")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3, 4], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default="results/auag_training/checkpoint.pt")
    parser.add_argument("--log", default="results/auag_training/train_log.csv")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--relax-steps", type=int, default=20)
    parser.add_argument("--relax-lr", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--fail-on-collapse", action="store_true")
    parser.add_argument("--min-r-ne", type=float, default=0.35)
    parser.add_argument("--no-create-graph", dest="create_graph", action="store_false",
                        help="disable create_graph in autograd.grad (faster but breaks higher-order grads)")
    parser.set_defaults(create_graph=True)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
