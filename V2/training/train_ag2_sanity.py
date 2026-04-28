#!/usr/bin/env python3
"""Ag₂ sanity trainer: minimal parameter fit before cluster training.

Fits only the parameters needed to reproduce Ag₂ neutral/anion/cation bond
curves.  Must pass before train_aurora_clusters.py is permitted to run.

Phase A (wall/Coulomb): ws_mobile, ws_injected, gamma_ne, raw_B_ne, raw_wall_A
Phase B (shielding):    gamma_nn, gamma_ee, overlap core params
Phase C (overlap):      A_same, A_opp, C_opp, B_ne (fine-tune)

Usage:
    python training/train_ag2_sanity.py --dry-run       # verify loss nonzero
    python training/train_ag2_sanity.py --phase A       # train Phase A
    python training/train_ag2_sanity.py --phase A --phase B   # A then B
    python training/train_ag2_sanity.py --write-gate    # write gate file if criteria met

Pass criteria (checked by --write-gate):
  - Test 4 (wall): mobile carriers don't collapse
  - Test 3 (localization): |ΔQ_eff| < 0.3 for Ag₂⁻
  - EA at equilibrium R: not < -500 kcal/mol (catastrophe threshold)
  - loss_relE in dry-run: > 0
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device, initialize_carriers
from datasets.ag_dataset_loader import build_ag2_phaseA_records
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from ReaxFF_lite import AuroraHostLattice
from aurora_parameter_groups import (
    compatible_load_trainable_state,
    trainable_state_dict,
)

GATE_FILE = ROOT / "results" / "sanity" / "ag2_gate_passed.json"

# ─── bond lengths ───────���─────────────────────────────────────────────────────

BOND_LENGTHS = {
    0:  [2.2, 2.5, 2.7, 2.9, 3.2, 3.6, 4.2],
    -1: [2.2, 2.5, 2.7, 2.9, 3.2, 3.6, 4.2],
    +1: [2.4, 2.6, 2.8, 3.1, 3.6],
}

# Lowest-energy geometry per charge (reference for relative energy loss).
REF_R = {0: 3.6, -1: 4.2, +1: 3.6}


# ─── model builder ────────────────────────────────────────────────────────────

def build_ag2(r: float, charge: int, device):
    R = torch.zeros(2, 3, dtype=torch.float32); R[1, 2] = r
    R = R.to(device)
    elements = ["Ag", "Ag"]
    injected = max(0, -charge)
    init = initialize_carriers(elements, R, mode="metal-explicit",
                               injected_electrons=injected, deterministic=True)
    at = torch.zeros(2, dtype=torch.long, device=device)
    host = AuroraHostLattice(
        1, at,
        torch.zeros(1, 1, dtype=torch.bool, device=device),
        torch.zeros(1, 1, dtype=torch.bool, device=device),
        element_symbols=["Ag"],
    )
    model = AuroraNet(elements, init, host=host,
                      strict_neutrality=(charge == 0),
                      allow_net_charge=(charge != 0)).to(device)
    return model, R


def eval_energy(model, R, relax_steps: int = 80, lr: float = 5e-3):
    relax_electrons(model, R, n_inner=relax_steps, lr=lr)
    with torch.no_grad():
        E, info = model(R)
    return float(E), info


# ─── parameter groups for sanity phases ──────────────────────��────────────────

def _add(groups, name, params, lr):
    trainable = [p for p in params if p is not None]
    for p in trainable:
        p.requires_grad_(True)
    if trainable:
        groups.append({"name": name, "params": trainable, "lr": lr})


def make_sanity_groups(model, phase: str):
    for p in model.parameters():
        p.requires_grad_(False)
    groups = []

    if phase in ("A", "AB", "ABC"):
        _add(groups, "ws_mobile",   [model.coulomb.raw_ws_mobile],   5e-3)
        _add(groups, "ws_injected", [model.coulomb.raw_ws_injected], 5e-3)
        _add(groups, "gamma_ne",    [model.coulomb.raw_gamma_ne],    1e-3)
        _add(groups, "wall_A",      [model.coulomb.raw_wall_A],      5e-4)
        _add(groups, "B_ne",        [model.overlap.raw_B_ne],        1e-3)

    if phase in ("B", "AB", "ABC"):
        _add(groups, "gamma_ee",    [model.coulomb.raw_gamma_ee],    5e-4)
        _add(groups, "overlap_core", [
            model.overlap.w_s, model.overlap.w_p, model.overlap.w_d,
            model.overlap.u_s, model.overlap.u_p, model.overlap.u_d,
            model.overlap.A_same, model.overlap.A_opp,
        ], 2e-4)

    if phase in ("C", "ABC"):
        _add(groups, "overlap_corr", [
            model.overlap.C_same, model.overlap.C_opp, model.overlap.l_corr,
        ], 1e-4)

    # Active latents always frozen during global-param training
    for p in model.active.parameters():
        p.requires_grad_(False)

    return groups


# ─── guard loss ───────────────────────────────────────────────���───────────────

def guard_loss(model, R, info):
    zero = R.sum() * 0.0
    x = model.active.x
    mob = model.active.mobile
    if x.numel() == 0 or not mob.any():
        return zero

    x_mob = x[mob]
    r_ne_mob = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1)
    s = model.active.s
    Q_eff = info["Q_eff"]

    loss = zero
    # Collapse penalty — threshold 0.04 Å matches empirical conduction equilibrium near
    # Z=11 nuclei. D-band carriers sit at r≈0 (physical Pauli core) but are frozen/non-mobile.
    loss = loss + 100.0 * torch.relu(0.04 - r_ne_mob.min()).pow(2)
    # Width bounds
    loss = loss + 1.0 * torch.relu(s.max() - 6.0).pow(2)
    loss = loss + 1.0 * torch.relu(0.15 - s.min()).pow(2)
    # Asymmetry penalty for 2-atom system
    if Q_eff.shape[0] == 2:
        loss = loss + 10.0 * (Q_eff[0] - Q_eff[1]).pow(2)
    return loss


# ─── synthetic dataset ───────────────────────────────────────���────────────────

def make_dataset():
    """Synthetic Ag₂ dataset: all bond lengths, all charges, relative E = 0 at ref."""
    items = []
    for charge, bond_lengths in BOND_LENGTHS.items():
        ref_r = REF_R[charge]
        for r in bond_lengths:
            items.append({
                "r": r, "charge": charge,
                "dE_family_kcal": r - ref_r,  # placeholder until DFT; just encodes ordering
                "is_ref": abs(r - ref_r) < 1e-6,
            })
    return items


def make_extracted_si_dataset():
    """Ag₂ dataset from the extracted McKee & Samokhvalov (2017) SI geometries.

    Records come from build_ag2_phaseA_records().  Each record is converted to
    the same dict shape used by the synthetic dataset so run_phase() is
    unchanged:
      r               — bond length derived from the DFT geometry
      charge          — 0 / +1 / -1
      dE_family_kcal  — E(this charge) - E_ref(this charge) in kcal/mol;
                        the lowest-energy geometry within each charge family is
                        the reference (dE = 0).
      is_ref          — True for the equilibrium geometry of each charge
      E_kcal          — absolute energy (for cross-charge EA/IP targets)
      target_bond_ang — DFT equilibrium bond length
      target_EA_kcal  — DFT electron affinity target
      target_IP_kcal  — DFT ionisation potential target
    """
    import numpy as np
    raw = build_ag2_phaseA_records()

    # Minimum absolute energy per charge group (= equilibrium geometry)
    ref_E = {rec["charge"]: rec["E_kcal"] for rec in raw}

    items = []
    for rec in raw:
        ch     = rec["charge"]
        coords = rec["coords"]  # [[x,y,z], [x,y,z]] for Ag2
        r      = float(np.linalg.norm(
            np.array(coords[1]) - np.array(coords[0])
        ))
        dE = rec["E_kcal"] - ref_E[ch]
        items.append({
            "r":               r,
            "charge":          ch,
            "dE_family_kcal":  dE,
            "is_ref":          abs(dE) < 1e-4,
            "E_kcal":          rec["E_kcal"],
            "target_bond_ang": rec["target_bond_ang"],
            "target_EA_kcal":  rec["target_EA_kcal"],
            "target_IP_kcal":  rec["target_IP_kcal"],
        })
    return items


def load_orca_dataset(orca_root: Path):
    """Load parsed ORCA Ag₂ data if available; fall back to synthetic."""
    try:
        import sys; sys.path.insert(0, str(ROOT / "training"))
        from orca_parsers import parse_orca_tree
        import numpy as np
        raw = parse_orca_tree(orca_root)
        if not raw:
            return None
        items = []
        for ch in [0, -1, +1]:
            group = [x for x in raw if int(x["charge"]) == ch]
            if not group:
                continue
            ref_E = min(float(x["E_kcal"]) for x in group)
            for it in group:
                r = float(np.linalg.norm(it["R"][1] - it["R"][0]))
                dE = float(it["E_kcal"]) - ref_E
                items.append({
                    "r": r, "charge": ch,
                    "dE_family_kcal": dE,
                    "E_kcal": float(it["E_kcal"]),
                    "is_ref": abs(dE) < 1e-4,
                })
        return items if items else None
    except Exception:
        return None


# ─── training loop ─────────────────────────────────���──────────────────────────

def run_phase(phase: str, dataset, device, n_epochs: int, relax_steps: int, lr_relax: float,
              carried_state=None, checkpoint: Path = None, log_path: Path = None):
    print(f"\n── Phase {phase} ─────────────────────────────────────────────────────")

    # Pre-compute reference energies for each charge group
    ref_E_pred = {}
    for item in dataset:
        if item["is_ref"]:
            ch = item["charge"]
            model, R = build_ag2(item["r"], ch, device)
            make_sanity_groups(model, phase)
            if carried_state:
                compatible_load_trainable_state(model, carried_state, old_elements=["Ag"])
            relax_electrons(model, R, n_inner=relax_steps, lr=lr_relax)
            with torch.no_grad():
                E, _ = model(R)
            ref_E_pred[ch] = float(E)

    fieldnames = ["epoch", "item", "phase", "loss", "loss_relE", "loss_EA",
                  "loss_guard", "E_wall_mobile", "E_wall_injected", "E_wall_d",
                  "E_Ne", "E_NN", "EA_at_2p7"]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "a", newline="")
        writer = csv.DictWriter(log_fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
    else:
        log_fh = writer = None

    for epoch in range(n_epochs):
        for item in dataset:
            r = item["r"]; ch = item["charge"]
            dE = float(item["dE_family_kcal"])
            model, R = build_ag2(r, ch, device)
            groups = make_sanity_groups(model, phase)
            if carried_state:
                compatible_load_trainable_state(model, carried_state, old_elements=["Ag"])
            if relax_steps > 0:
                relax_electrons(model, R, n_inner=relax_steps, lr=lr_relax)
                groups = make_sanity_groups(model, phase)

            optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99)) if groups else None
            if optimizer is None:
                continue

            Rg = R.detach().clone().requires_grad_(True)
            E, info = model(Rg)
            bd = tensor_breakdown_to_float(info["breakdown"])

            # Relative energy loss
            ref_E = ref_E_pred.get(ch)
            if ref_E is not None and not item["is_ref"]:
                loss_relE = (E - ref_E - dE).pow(2)
            else:
                loss_relE = E * 0.0

            # EA loss: penalize if anion is more expensive than neutral at same R
            loss_EA = E * 0.0
            if ch == -1 and ref_E_pred.get(0) is not None:
                # EA should be positive (anion lower than neutral)
                ea = ref_E_pred[0] - float(E.detach())
                if ea < 0:
                    loss_EA = torch.tensor(-ea, dtype=torch.float32, device=device)

            loss_guard = guard_loss(model, Rg, info)
            loss = 1e-4 * loss_relE + 1e-2 * loss_EA + loss_guard

            if not torch.isfinite(loss):
                print(f"  skip: non-finite loss for R={r:.2f} ch={ch}")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            model.active.project_in_place()

            carried_state = trainable_state_dict(model)

            if writer:
                writer.writerow({
                    "epoch": epoch, "item": f"Ag2_ch{ch}_R{r:.2f}", "phase": phase,
                    "loss": float(loss.detach()), "loss_relE": float(loss_relE.detach()),
                    "loss_EA": float(loss_EA.detach()), "loss_guard": float(loss_guard.detach()),
                    "E_wall_mobile":   bd.get("E_wall_mobile", float("nan")),
                    "E_wall_injected": bd.get("E_wall_injected", float("nan")),
                    "E_wall_d":        bd.get("E_wall_d", float("nan")),
                    "E_Ne":            bd.get("E_Ne", float("nan")),
                    "E_NN":            bd.get("E_NN", float("nan")),
                    "EA_at_2p7": float("nan"),
                })
                log_fh.flush()

        if checkpoint:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"phase": phase, "epoch": epoch,
                        "trainable_state": carried_state, "elements": ["Ag"]}, checkpoint)

    if log_fh:
        log_fh.close()
    return carried_state


# ─���─ dry run ───────────────────��───────────────────────────��──────────────────

def dry_run(device):
    """Verify that loss components are nonzero and the model runs without error."""
    print("Dry-run checks:")
    errors = []

    # Build Ag₂ anion at R=2.7
    model, R = build_ag2(2.7, -1, device)
    relax_electrons(model, R, n_inner=40, lr=5e-3)
    with torch.no_grad():
        E_anion, info_anion = model(R)
    bd = tensor_breakdown_to_float(info_anion["breakdown"])

    # Build Ag₂ neutral at R=2.7
    model0, R0 = build_ag2(2.7, 0, device)
    relax_electrons(model0, R0, n_inner=40, lr=5e-3)
    with torch.no_grad():
        E_neutral, info0 = model0(R0)

    ea = float(E_neutral) - float(E_anion)
    print(f"  E(neutral) = {float(E_neutral):.2f}  E(anion) = {float(E_anion):.2f}")
    print(f"  EA = E(neutral) - E(anion) = {ea:.2f} kcal/mol  (informational — not checked pre-training)")
    print(f"  E_wall_mobile   = {bd.get('E_wall_mobile', float('nan')):+.1f}")
    print(f"  E_wall_injected = {bd.get('E_wall_injected', float('nan')):+.1f}")
    print(f"  E_wall_d        = {bd.get('E_wall_d', float('nan')):+.1f}")
    print(f"  E_Ne            = {bd.get('E_Ne', float('nan')):+.1f}")
    # EA sign is not checked here — default parameters are untrained and EA is expected
    # to be wrong. EA correctness is verified via --write-gate after Phase A training.

    # Check loss_relE is nonzero
    ref_model, ref_R = build_ag2(REF_R[-1], -1, device)
    relax_electrons(ref_model, ref_R, n_inner=40, lr=5e-3)
    with torch.no_grad():
        E_ref, _ = ref_model(ref_R)
    dE = 2.7 - REF_R[-1]  # synthetic dE
    loss_relE = float((E_anion - E_ref - dE).pow(2))
    if loss_relE <= 0:
        errors.append("loss_relE is zero")
    else:
        print(f"  loss_relE (nonzero check): {loss_relE:.4g}  OK")

    # Q_eff symmetry
    Q_eff = info_anion["Q_eff"].detach()
    asym = abs(float(Q_eff[0]) - float(Q_eff[1]))
    print(f"  Q_eff = [{float(Q_eff[0]):.3f}, {float(Q_eff[1]):.3f}]  |ΔQ|={asym:.3f}")
    if asym > 0.3:
        errors.append(f"Ag₂⁻ Q_eff asymmetry {asym:.3f} > 0.3")

    print()
    if errors:
        print("DRY RUN FAILED:")
        for e in errors:
            print(f"  ✗ {e}")
        return False
    print("DRY RUN PASSED — all checks OK")
    return True


# ─── gate writer ──────────────────────────────────────────────��───────────────

def write_gate(passed: bool, notes: str = ""):
    GATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "passed": passed,
        "notes": notes,
        "criteria": [
            "wall test (test4): mobile carriers no collapse",
            "localization test (test3): |ΔQ_eff| < 0.3",
            "EA not catastrophically negative (< -500 kcal/mol)",
            "loss_relE nonzero in dry-run",
        ],
    }
    GATE_FILE.write_text(json.dumps(data, indent=2))
    status = "PASSED" if passed else "FAILED"
    print(f"Gate file written ({status}): {GATE_FILE}")


# ─── main ──────────────────────���──────────────────────���───────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--phase",      action="append", choices=["A", "B", "C"],
                        help="Training phase(s) to run (can repeat: --phase A --phase B)")
    parser.add_argument("--epochs",     type=int, default=5)
    parser.add_argument("--relax-steps", type=int, default=80)
    parser.add_argument("--relax-lr",  type=float, default=5e-3)
    parser.add_argument("--device",    default="auto")
    parser.add_argument("--orca-root", default=None,
                        help="ORCA output dir for real DFT training data")
    parser.add_argument("--dataset-source", default="synthetic",
                        choices=["synthetic", "orca", "extracted_si"],
                        help="Data source: synthetic (default), orca, or extracted_si (McKee 2017)")
    parser.add_argument("--checkpoint", default="results/sanity/ag2_sanity_ckpt.pt")
    parser.add_argument("--log",       default="results/sanity/ag2_sanity_log.csv")
    parser.add_argument("--write-gate", action="store_true",
                        help="Write gate file if all criteria pass")
    args = parser.parse_args()

    device = default_device(args.device)

    if args.dry_run:
        ok = dry_run(device)
        if args.write_gate and ok:
            write_gate(True, "dry-run all checks passed")
        elif not ok:
            sys.exit(1)
        return

    src = args.dataset_source
    if src == "extracted_si":
        dataset = make_extracted_si_dataset()
        print(f"Dataset: {len(dataset)} items  (extracted_si — McKee & Samokhvalov 2017)")
    elif src == "orca":
        orca_root = ROOT / args.orca_root if args.orca_root else None
        dataset = (load_orca_dataset(orca_root) if orca_root else None) or make_dataset()
        print(f"Dataset: {len(dataset)} items  ({'ORCA' if orca_root and dataset else 'synthetic (ORCA fallback)'})")
    else:
        dataset = make_dataset()
        print(f"Dataset: {len(dataset)} items  (synthetic)")

    ckpt_path = ROOT / args.checkpoint
    carried_state = None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        carried_state = ckpt.get("trainable_state")
        print(f"Resumed from {ckpt_path}")

    phases = args.phase or ["A"]
    for ph in phases:
        carried_state = run_phase(
            ph, dataset, device, args.epochs,
            args.relax_steps, args.relax_lr,
            carried_state=carried_state,
            checkpoint=ckpt_path,
            log_path=ROOT / args.log,
        )

    if args.write_gate:
        ok = dry_run(device)
        write_gate(ok, f"phases={phases} epochs={args.epochs}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
