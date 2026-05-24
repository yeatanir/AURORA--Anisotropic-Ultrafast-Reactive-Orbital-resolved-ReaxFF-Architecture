#!/usr/bin/env python3
"""Phase E: multi-cluster training on Ag2–Ag6 with transfer validation.

Key engineering decision — per-atom parameter broadcasting:
  AuroraCoulomb.raw_wall_A has shape (n_atoms,), not (n_elements,).
  For a pure-Ag cluster this means a fresh Ag3 model gets the default wall_A=2500
  instead of the Phase A calibrated value, producing ~280 kcal/mol EA/IP errors.
  Fix: treat raw_wall_A as a scalar Ag-element value; broadcast to all n atoms on
  load; accumulate per-atom gradients by summation (correct by chain rule).

Trainable parameters (Phase E):
  Coulomb (scalar):  raw_gamma_ne, raw_gamma_ee, raw_ws_mobile, raw_ws_injected
  Coulomb (per-atom → scalar): raw_wall_A (broadcast to n atoms)
  Overlap (scalar):  A_same, A_opp, C_same, C_opp, w_s, w_p, w_d

Frozen:
  carrier_offset.eps_* (Phase D values, must not change)
  overlap.raw_B_ne    (per-atom, not in Phase E scope)
  coulomb.raw_wall_B  (secondary wall exponent)
  all u_* overlap params

Usage:
    python training/train_ag_multi_cluster.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --epochs 500

    python training/train_ag_multi_cluster.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --epochs 2 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch

ROOT     = Path(__file__).resolve().parents[1]
SRC      = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device, initialize_carriers
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from aurora_parameter_groups import compatible_load_trainable_state
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from ReaxFF_lite import AuroraHostLattice
from train_ag2_sanity import make_sanity_groups

# ─── training configuration ──────────────────────────────────────────────────

TRAIN_SIZES = [2, 3, 4, 5, 6]
VAL_SIZES   = [7, 8, 9, 10]
SCALE       = 20.0     # kcal/mol — loss = ((dEA)/SCALE)^2 + ((dIP)/SCALE)^2
L2_REG      = 1e-4     # applied to raw parameter values
MAX_GRAD_NORM = 20.0   # global grad-norm clip

# Per-parameter SGD learning rates (from Phase E spec).
# These are higher than Phase A because we have large initial errors (~270 kcal/mol)
# and need to explore farther in parameter space. Gradient clipping keeps it safe.
LR_BY_PARAM: dict[str, float] = {
    "coulomb.raw_gamma_ne":    5e-3,
    "coulomb.raw_gamma_ee":    5e-3,
    "coulomb.raw_wall_A":      1e-3,
    "coulomb.raw_ws_mobile":   1e-3,
    "coulomb.raw_ws_injected": 1e-3,
    "overlap.A_same":          1e-3,
    "overlap.A_opp":           1e-3,
    "overlap.C_same":          1e-3,
    "overlap.C_opp":           1e-3,
    "overlap.w_s":             1e-3,
    "overlap.w_p":             1e-3,
    "overlap.w_d":             1e-3,
}

# Scalar parameters: same shape for all cluster sizes — gradient flows normally.
SCALAR_TRAINABLE: list[str] = [
    "coulomb.raw_gamma_ne",
    "coulomb.raw_gamma_ee",
    "coulomb.raw_ws_mobile",
    "coulomb.raw_ws_injected",
    "overlap.A_same",
    "overlap.A_opp",
    "overlap.C_same",
    "overlap.C_opp",
    "overlap.w_s",
    "overlap.w_p",
    "overlap.w_d",
]

# Per-atom parameters: shape (n_atoms,) — broadcast from scalar on load,
# accumulate gradient by sum over atoms (∂L/∂scalar = Σ_i ∂L/∂raw_i).
PER_ATOM_TRAINABLE: list[str] = [
    "coulomb.raw_wall_A",
]

ALL_TRAINABLE = SCALAR_TRAINABLE + PER_ATOM_TRAINABLE


# ─── parameter helpers ────────────────────────────────────────────────────────

def _get_param(model, name: str) -> torch.nn.Parameter | None:
    """Navigate dotted name path and return the nn.Parameter, or None."""
    obj = model
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj if isinstance(obj, torch.nn.Parameter) else None


def _init_master_state(ckpt_path: Path, device) -> dict[str, torch.Tensor]:
    """Load Phase D checkpoint → extract scalar master state.

    Scalar params: copied directly.
    Per-atom params: stored as scalar mean (the shared Ag-element value).
    Frozen params: kept in state for loading into models.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src: dict = dict(ckpt["trainable_state"])

    # Get defaults from a fresh Ag2 model in case any key is missing
    from train_ag2_sanity import build_ag2
    m_ref, _ = build_ag2(2.590, 0, device)
    make_sanity_groups(m_ref, "A")
    ref_state = {name: p.detach().cpu() for name, p in m_ref.named_parameters()}

    master: dict[str, torch.Tensor] = {}

    for name in SCALAR_TRAINABLE:
        val = src.get(name, ref_state.get(name))
        if val is None:
            raise KeyError(f"Cannot find {name} in checkpoint or defaults")
        master[name] = val.float().squeeze().clone()

    for name in PER_ATOM_TRAINABLE:
        val = src.get(name, ref_state.get(name))
        if val is None:
            raise KeyError(f"Cannot find {name} in checkpoint or defaults")
        # Reduce per-atom (2,) → scalar mean (the universal Ag value)
        master[name] = val.float().mean().clone()

    # Keep all other state keys for loading into models (frozen params)
    for name, val in src.items():
        if name not in master:
            master[name] = val.float().clone()

    return master


def _load_state_into_model(model, master: dict[str, torch.Tensor]):
    """Copy master state into a model of any cluster size.

    Scalar params → direct copy.
    Per-atom params → broadcast scalar to all n atoms.
    Frozen params → copy where shapes match exactly.
    """
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name in SCALAR_TRAINABLE:
            if name in master and name in params:
                params[name].copy_(master[name].to(params[name].device))

        for name in PER_ATOM_TRAINABLE:
            if name in master and name in params:
                # Reduce to scalar first (handles Phase D shape (n,) and Phase E scalar).
                scalar_val = master[name].float().mean().item()
                params[name].fill_(scalar_val)

        # Frozen parameters — copy only if shape matches
        for name, val in master.items():
            if name in ALL_TRAINABLE:
                continue
            if name in params:
                if val.shape == params[name].shape:
                    params[name].copy_(val.to(params[name].device))
                # else: shape mismatch (per-atom frozen param), leave at default


# ─── model builder for arbitrary Agn ─────────────────────────────────────────

def _relax_with_frozen_globals(model, R, n_inner: int, lr: float):
    """Relax carrier positions with all global parameters frozen.

    relax_electrons calls E.backward() internally, which requires at least one
    tensor with requires_grad=True in the computation graph. The active space
    params (x, log_s, c0, c1, C2_raw) fill this role — they're enabled here,
    relaxed, then re-frozen so the global training backward is clean.
    """
    # Enable active space for relax
    for p in [model.active.x, model.active.log_s, model.active.c0,
              model.active.c1, model.active.C2_raw]:
        p.requires_grad_(True)

    relax_electrons(model, R, n_inner=n_inner, lr=lr)

    # Re-freeze active space (global training backward must not touch carriers)
    for p in model.active.parameters():
        p.requires_grad_(False)


def build_agn(coords: list, charge: int, device) -> tuple[AuroraNet, torch.Tensor]:
    """Build AuroraNet for an Agₙ cluster from DFT geometry.

    Mirrors build_ag2 in train_ag2_sanity.py but accepts arbitrary geometry.
    """
    n = len(coords)
    R = torch.tensor(coords, dtype=torch.float32, device=device)
    elements = ["Ag"] * n
    injected = max(0, -charge)
    holes    = max(0,  charge)
    init = initialize_carriers(elements, R, mode="metal-explicit",
                               injected_electrons=injected,
                               injected_holes=holes,
                               deterministic=True)
    at   = torch.zeros(n, dtype=torch.long, device=device)
    host = AuroraHostLattice(
        1, at,
        torch.zeros(1, 1, dtype=torch.bool, device=device),
        torch.zeros(1, 1, dtype=torch.bool, device=device),
        element_symbols=["Ag"],
    )
    model = AuroraNet(elements, init, host=host,
                      strict_neutrality=(charge == 0),
                      allow_net_charge=(charge != 0),
                      cluster_charge=charge).to(device)
    return model, R


# ─── training step ────────────────────────────────────────────────────────────

def _train_step_cluster(
    n: int,
    records: dict,
    master: dict[str, torch.Tensor],
    device,
    relax_steps: int,
    lr_relax: float,
) -> tuple[float, float, float, dict[str, float]] | None:
    """One forward-backward step for cluster Agₙ.

    Builds separate models for charge 0, -1, +1 with the current master state.
    Returns (loss, EA_pred, IP_pred, grad_dict) or None if a cluster is missing.

    Gradient design for per-atom params:
      ∂L/∂scalar_raw_wall_A = Σ_i ∂L/∂raw_wall_A[i]   (chain rule, all atoms = same element)
    """
    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None

    E_ch: dict[int, torch.Tensor] = {}
    ch_models: dict[int, AuroraNet] = {}

    for ch in [0, -1, +1]:
        coords = records[(n, ch)]["coords"]
        if coords is None:
            return None
        m, R = build_agn(coords, ch, device)

        # Load master state (broadcast per-atom params to n atoms)
        _load_state_into_model(m, master)

        # Freeze all global params, relax active space, then re-freeze active.
        for p in m.parameters():
            p.requires_grad_(False)
        _relax_with_frozen_globals(m, R, n_inner=relax_steps, lr=lr_relax)

        # Collapse check — exclude d-band cores (r<0.1 Å by design; see lessons_learnt #4)
        x_mob = m.active.x[m.active.mobile].detach()
        if x_mob.numel() > 0:
            r_all = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1)  # [N_atoms, N_mob]
            min_r_to_nuc = r_all.min(dim=0).values   # [N_mob] min dist to any nucleus
            non_core = min_r_to_nuc > 0.1            # exclude intentional d-band cores
            if non_core.any():
                r_min = float(r_all[:, non_core].min())
                if r_min < 0.04:
                    print(f"    [collapse] Ag{n} ch={ch:+d} r_min={r_min:.4f} — skipping cluster")
                    return None

        # Enable grad for trainable params only (carrier positions remain frozen)
        for name in ALL_TRAINABLE:
            p = _get_param(m, name)
            if p is not None:
                p.requires_grad_(True)

        E, _ = m(R)
        E_ch[ch] = E
        ch_models[ch] = m

    EA = E_ch[0] - E_ch[-1]
    IP = E_ch[+1] - E_ch[0]

    ea_ref = ea_kcal(n)
    ip_ref = ip_kcal(n)

    loss_n = ((EA - ea_ref) / SCALE) ** 2 + ((IP - ip_ref) / SCALE) ** 2

    loss_n.backward()

    # Extract and accumulate gradients from all 3 charge models
    grads: dict[str, float] = {}
    for ch, m in ch_models.items():
        for name in SCALAR_TRAINABLE:
            p = _get_param(m, name)
            if p is not None and p.grad is not None:
                grads[name] = grads.get(name, 0.0) + p.grad.item()

        for name in PER_ATOM_TRAINABLE:
            p = _get_param(m, name)
            if p is not None and p.grad is not None:
                # Sum over atoms = ∂L/∂scalar (all atoms share the same Ag value)
                grads[name] = grads.get(name, 0.0) + p.grad.sum().item()

    return loss_n.item(), float(EA.detach()), float(IP.detach()), grads


# ─── evaluation (no grad) ─────────────────────────────────────────────────────

def eval_cluster(n: int, records: dict, master: dict, device,
                 relax_steps: int, lr_relax: float) -> dict | None:
    """Evaluate EA/IP for cluster n using the current master state.

    No-grad is applied only around the final evaluation forward pass.
    relax_electrons needs backward internally (active space Adam), so the
    @torch.no_grad() decorator cannot wrap the full function.
    """
    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None

    E_ch: dict[int, float] = {}
    offsets: dict[int, float] = {}

    for ch in [0, -1, +1]:
        coords = records[(n, ch)]["coords"]
        if coords is None:
            return None
        m, R = build_agn(coords, ch, device)
        _load_state_into_model(m, master)

        for p in m.parameters():
            p.requires_grad_(False)
        _relax_with_frozen_globals(m, R, n_inner=relax_steps, lr=lr_relax)

        with torch.no_grad():
            E, info = m(R)
        E_ch[ch] = float(E)
        bd = tensor_breakdown_to_float(info["breakdown"])
        offsets[ch] = bd.get("E_carrier_offset", 0.0)

    EA = E_ch[0] - E_ch[-1]
    IP = E_ch[+1] - E_ch[0]

    return {
        "n": n,
        "EA_pred": EA,
        "IP_pred": IP,
        "EA_ref": ea_kcal(n),
        "IP_ref": ip_kcal(n),
        "EA_error": EA - ea_kcal(n),
        "IP_error": IP - ip_kcal(n),
        "E_offset_anion":  offsets.get(-1, 0.0),
        "E_offset_cation": offsets.get(+1, 0.0),
    }


# ─── main training loop ───────────────────────────────────────────────────────

def run_phase_E(
    ckpt_path: Path,
    out_ckpt: Path,
    device,
    n_epochs: int = 500,
    relax_steps: int = 20,        # fewer steps than spec (80) for training speed
    lr_relax: float = 5e-3,
    eval_every: int = 10,         # evaluation frequency (no-grad, slower relax_steps)
    eval_relax_steps: int = 40,
    log_csv: Path | None = None,
    dry_run: bool = False,
) -> dict[str, torch.Tensor]:
    """Train on Ag2–Ag6, evaluate on Ag7–Ag10.

    Returns final master state dict.
    """
    print(f"\n── Phase E: multi-cluster training (Ag2–Ag6) ──────────────────────────")
    print(f"  Checkpoint:   {ckpt_path}")
    print(f"  Output:       {out_ckpt}")
    print(f"  Epochs:       {n_epochs}")
    print(f"  Relax steps:  {relax_steps} (train) / {eval_relax_steps} (eval)")
    print(f"  Train set:    Ag{TRAIN_SIZES[0]}–Ag{TRAIN_SIZES[-1]}")
    print(f"  Val set:      Ag{VAL_SIZES[0]}–Ag{VAL_SIZES[-1]}")

    master = _init_master_state(ckpt_path, device)

    # Log initial scalar values
    print(f"\nInitial parameter values:")
    import torch.nn.functional as F
    for name in SCALAR_TRAINABLE + PER_ATOM_TRAINABLE:
        raw = master[name].item()
        phys = float(F.softplus(torch.tensor(raw)))
        print(f"  {name:40s}  raw={raw:+.4f}  phys={phys:.4f}")

    # Build record lookup
    all_records_list = build_cluster_records(n_min=2, n_max=max(TRAIN_SIZES + VAL_SIZES))
    records: dict[tuple[int, int], dict] = {
        (r["n"], r["charge"]): r for r in all_records_list
        if r["coords"] is not None
    }

    # Check which training clusters are available
    available_train = [n for n in TRAIN_SIZES
                       if all((n, ch) in records for ch in [0, -1, +1])]
    available_val   = [n for n in VAL_SIZES
                       if all((n, ch) in records for ch in [0, -1, +1])]
    print(f"\nAvailable train: Ag{available_train}")
    print(f"Available val:   Ag{available_val}")

    if not available_train:
        print("ERROR: no training data available")
        return master

    # Sanity check: evaluate before any training
    print(f"\nPre-training evaluation:")
    pre_results = {}
    for n in available_train[:3]:  # quick: only first 3
        res = eval_cluster(n, records, master, device,
                           relax_steps=eval_relax_steps, lr_relax=lr_relax)
        if res:
            pre_results[n] = res
            print(f"  Ag{n}: EA={res['EA_pred']:+.2f} (ref {res['EA_ref']:+.2f})  "
                  f"IP={res['IP_pred']:+.2f} (ref {res['IP_ref']:+.2f})  "
                  f"|dEA|={abs(res['EA_error']):.1f}  |dIP|={abs(res['IP_error']):.1f}")

    # CSV logging
    log_rows: list[dict] = []
    fieldnames = ["epoch", "n", "EA_ref", "EA_pred", "EA_error",
                  "IP_ref", "IP_pred", "IP_error", "loss", "grad_norm", "clip_coef"]

    best_mean_mae = float("inf")

    print(f"\n{'Epoch':>6}  {'Loss':>8}  {'GradN':>7}  {'Clip':>5}  "
          + "  ".join(f"Ag{n}|ΔEA/ΔIP" for n in available_train[:3]))
    print("─" * 90)

    for epoch in range(1, n_epochs + 1):
        epoch_grads: dict[str, float] = {}
        epoch_loss = 0.0
        epoch_results: dict[int, tuple[float, float, float]] = {}
        n_done = 0

        for n in available_train:
            result = _train_step_cluster(n, records, master, device,
                                         relax_steps, lr_relax)
            if result is None:
                continue

            loss_n, EA_n, IP_n, grads_n = result
            epoch_loss += loss_n
            epoch_results[n] = (EA_n, IP_n, loss_n)
            n_done += 1

            for name, g in grads_n.items():
                epoch_grads[name] = epoch_grads.get(name, 0.0) + g

        if n_done == 0:
            print(f"  Epoch {epoch}: all clusters skipped (collapse?)")
            continue

        epoch_loss /= n_done

        # Normalize gradients by number of clusters processed
        for name in epoch_grads:
            epoch_grads[name] /= n_done

        # L2 regularization gradient on raw values
        for name in ALL_TRAINABLE:
            if name in master:
                epoch_grads[name] = epoch_grads.get(name, 0.0) + L2_REG * 2 * master[name].item()

        # Global gradient norm and clipping
        total_norm_sq = sum(g ** 2 for g in epoch_grads.values())
        total_norm = math.sqrt(total_norm_sq + 1e-30)
        clip_coef = min(1.0, MAX_GRAD_NORM / (total_norm + 1e-6))

        # SGD step — update master state
        for name, g in epoch_grads.items():
            lr = LR_BY_PARAM.get(name, 0.0)
            if lr > 0.0 and name in master:
                master[name] = master[name] - lr * clip_coef * g

        # Console log (first 3 train clusters)
        cluster_str = "  ".join(
            f"{EA - ea_kcal(n):+.1f}/{IP - ip_kcal(n):+.1f}"
            for n, (EA, IP, _) in sorted(epoch_results.items())[:3]
        )
        print(f"  {epoch:>5}  {epoch_loss:>8.4f}  {total_norm:>7.3f}  "
              f"{clip_coef:>5.3f}  {cluster_str}")

        # Abort on NaN
        if not math.isfinite(epoch_loss):
            print(f"  ABORT: NaN loss at epoch {epoch}")
            break

        # Periodic full evaluation (no-grad, more relax steps)
        if epoch % eval_every == 0 or epoch == n_epochs:
            print(f"\n  ── Epoch {epoch} full evaluation ──")
            mae_ea = []
            mae_ip = []
            for n in available_train:
                res = eval_cluster(n, records, master, device,
                                   eval_relax_steps, lr_relax)
                if res is None:
                    continue
                print(f"    Ag{n:2d}: EA={res['EA_pred']:+7.2f} (ref {res['EA_ref']:+6.2f})"
                      f"  IP={res['IP_pred']:+7.2f} (ref {res['IP_ref']:+6.2f})"
                      f"  |ΔEA|={abs(res['EA_error']):5.1f}  |ΔIP|={abs(res['IP_error']):5.1f}"
                      f"  Eoff_an={res['E_offset_anion']:+.3f}")
                mae_ea.append(abs(res["EA_error"]))
                mae_ip.append(abs(res["IP_error"]))
                log_rows.append({
                    "epoch": epoch, "n": n,
                    "EA_ref": res["EA_ref"], "EA_pred": res["EA_pred"],
                    "EA_error": res["EA_error"], "IP_ref": res["IP_ref"],
                    "IP_pred": res["IP_pred"], "IP_error": res["IP_error"],
                    "loss": res.get("loss", float("nan")),
                    "grad_norm": total_norm, "clip_coef": clip_coef,
                })

            if mae_ea:
                mean_mae = (sum(mae_ea) / len(mae_ea) + sum(mae_ip) / len(mae_ip)) / 2
                print(f"    Train MAE EA={sum(mae_ea)/len(mae_ea):.2f}  "
                      f"IP={sum(mae_ip)/len(mae_ip):.2f} kcal/mol")

                # Offset dominance check for n>=4
                large = [n for n in available_train if n >= 4]
                eps_e = master.get("carrier_offset.eps_injected_electron",
                                   torch.tensor(0.0)).item()
                eps_h = master.get("carrier_offset.eps_injected_hole",
                                   torch.tensor(0.0)).item()
                if large:
                    avg_ea = sum(ea_kcal(n) for n in large) / len(large)
                    avg_ip = sum(ip_kcal(n) for n in large) / len(large)
                    if abs(eps_e) > 0.2 * avg_ea or abs(eps_h) > 0.2 * avg_ip:
                        print(f"    WARNING: offset dominance detected "
                              f"eps_e={eps_e:.3f} vs avg_EA={avg_ea:.1f}  "
                              f"eps_h={eps_h:.3f} vs avg_IP={avg_ip:.1f}")

                # Checkpoint if improved
                if mean_mae < best_mean_mae:
                    best_mean_mae = mean_mae
                    _save_checkpoint(master, out_ckpt, epoch, mean_mae)
                    print(f"    ✓ Checkpoint saved (mean MAE={mean_mae:.2f})")

            print()

        if dry_run and epoch >= 2:
            print("  [dry-run] stopping after 2 epochs")
            break

    # Final checkpoint regardless
    _save_checkpoint(master, out_ckpt, n_epochs, best_mean_mae, tag="final")

    # Write CSV log
    if log_csv and log_rows:
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(log_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in log_rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        print(f"Training log → {log_csv}")

    # Transfer evaluation
    print(f"\n── Phase E transfer evaluation (Ag{VAL_SIZES[0]}–Ag{VAL_SIZES[-1]}) ──")
    transfer_results = []
    for n in available_val:
        res = eval_cluster(n, records, master, device,
                           relax_steps=eval_relax_steps, lr_relax=lr_relax)
        if res:
            transfer_results.append(res)
            print(f"  Ag{n:2d}: EA={res['EA_pred']:+7.2f} (ref {res['EA_ref']:+6.2f})"
                  f"  IP={res['IP_pred']:+7.2f} (ref {res['IP_ref']:+6.2f})"
                  f"  |ΔEA|={abs(res['EA_error']):6.1f}  |ΔIP|={abs(res['IP_error']):6.1f}")

    if transfer_results:
        t_mae_ea = sum(abs(r["EA_error"]) for r in transfer_results) / len(transfer_results)
        t_mae_ip = sum(abs(r["IP_error"]) for r in transfer_results) / len(transfer_results)
        print(f"\n  Transfer MAE: EA={t_mae_ea:.2f}  IP={t_mae_ip:.2f} kcal/mol "
              f"(Ag{VAL_SIZES[0]}–Ag{VAL_SIZES[-1]})")
        print(f"  Compare against Phase D baseline "
              f"(EA={273.9:.1f}  IP={633.5:.1f} kcal/mol) to judge improvement.")

    return master


def _save_checkpoint(master: dict, path: Path, epoch: int, mean_mae: float,
                     tag: str = "best"):
    """Save master state to checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "phase": "E",
        "epoch": epoch,
        "trainable_state": master,
        "elements": ["Ag"],
        "meta": {"mean_mae": mean_mae, "tag": tag},
    }, path)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results" / "ag_phaseE.pt")
    ap.add_argument("--epochs",       type=int,   default=500)
    ap.add_argument("--relax-steps",  type=int,   default=20,
                    help="Relax steps during training (default 20; fewer = faster)")
    ap.add_argument("--eval-steps",   type=int,   default=40,
                    help="Relax steps during periodic evaluation (default 40)")
    ap.add_argument("--lr-relax",     type=float, default=5e-3)
    ap.add_argument("--eval-every",   type=int,   default=10)
    ap.add_argument("--device",       type=str,   default="auto")
    ap.add_argument("--log-csv",      type=Path,
                    default=ROOT / "results" / "ag_phaseE_train_log.csv")
    ap.add_argument("--dry-run",      action="store_true",
                    help="Run only 2 epochs (smoke test)")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_phase_E(
        ckpt_path       = args.checkpoint,
        out_ckpt        = args.output,
        device          = device,
        n_epochs        = args.epochs,
        relax_steps     = args.relax_steps,
        lr_relax        = args.lr_relax,
        eval_every      = args.eval_every,
        eval_relax_steps= args.eval_steps,
        log_csv         = args.log_csv,
        dry_run         = args.dry_run,
    )


if __name__ == "__main__":
    main()
