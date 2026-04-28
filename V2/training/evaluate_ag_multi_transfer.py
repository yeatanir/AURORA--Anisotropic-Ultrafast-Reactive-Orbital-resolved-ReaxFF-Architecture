#!/usr/bin/env python3
"""Phase E transfer evaluation: Ag7–Ag10 EA/IP after Ag2–Ag6 training.

Key difference from evaluate_ag_transfer.py:
  raw_wall_A and raw_B_ne are per-atom parameters (shape n_atoms).
  A Phase E checkpoint stores raw_wall_A as a scalar (mean of Ag2 values).
  This script broadcasts that scalar to all n atoms on load.

  The original evaluate_ag_transfer.py silently skips these parameters,
  producing ~270 kcal/mol errors.  This script loads them correctly.

Usage:
    # After Phase E training:
    python training/evaluate_ag_multi_transfer.py \\
        --checkpoint results/ag_phaseE.pt

    # Compare with Phase D (no multi-cluster training):
    python training/evaluate_ag_multi_transfer.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --broadcast-per-atom   # broadcast Ag2 values to all clusters

    # Pure baseline (default wall/B_ne, no broadcast):
    python training/evaluate_ag_multi_transfer.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --no-broadcast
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

from aurora_active_space import default_device
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from aurora_parameter_groups import compatible_load_trainable_state
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_ag_multi_cluster import (
    build_agn,
    _load_state_into_model,
    SCALAR_TRAINABLE,
    PER_ATOM_TRAINABLE,
)
from train_ag2_sanity import make_sanity_groups


# ─── evaluation helpers ───────────────────────────────────────────────────────

def evaluate_agn(n: int, records: dict, state: dict, device,
                 phase: str, relax_steps: int, lr_relax: float,
                 broadcast_per_atom: bool = True) -> dict | None:
    """Evaluate EA and IP for Agₙ with correct per-atom parameter loading.

    When broadcast_per_atom=True (default), per-atom params in the checkpoint
    (raw_wall_A, raw_B_ne) are broadcast from their scalar/mean value to all n
    atoms.  This is the physically correct approach for a single-element cluster.

    When broadcast_per_atom=False, falls back to compatible_load_trainable_state
    which silently skips mismatched shapes.
    """
    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None

    E_ch: dict[int, float] = {}
    offsets: dict[int, float] = {}
    q_asyms: dict[int, float] = {}
    collapse_flags: dict[int, bool] = {}

    for ch in [0, -1, +1]:
        coords = records[(n, ch)]["coords"]
        if coords is None:
            return None

        m, R = build_agn(coords, ch, device)
        make_sanity_groups(m, phase)

        if broadcast_per_atom:
            _load_state_into_model(m, state)
        else:
            compatible_load_trainable_state(m, state, old_elements=["Ag"])

        # Freeze global params, relax active space, re-freeze active.
        for p in m.parameters():
            p.requires_grad_(False)
        from train_ag_multi_cluster import _relax_with_frozen_globals
        _relax_with_frozen_globals(m, R, n_inner=relax_steps, lr=lr_relax)

        # Collapse check (no_grad safe — no backward needed)
        with torch.no_grad():
            x_mob = m.active.x[m.active.mobile]
            if x_mob.numel() > 0:
                r_all = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1)
                min_r_to_nuc = r_all.min(dim=0).values
                non_core = min_r_to_nuc > 0.1  # exclude intentional d-band cores
                if non_core.any():
                    r_min = float(r_all[:, non_core].min())
                    collapse_flags[ch] = (r_min < 0.04)
                else:
                    collapse_flags[ch] = False
            else:
                collapse_flags[ch] = False

            E, info = m(R)
        E_ch[ch] = float(E)
        bd = tensor_breakdown_to_float(info["breakdown"])
        offsets[ch] = bd.get("E_carrier_offset", 0.0)

        if ch == -1:
            Q_eff = info["Q_eff"].detach().cpu()
            q_asyms[-1] = float((Q_eff[0] - Q_eff[-1]).abs()) if Q_eff.numel() >= 2 else 0.0

    EA = E_ch[0] - E_ch[-1]
    IP = E_ch[+1] - E_ch[0]

    ea_ref = ea_kcal(n)
    ip_ref = ip_kcal(n)

    return {
        "n": n,
        "EA_pred": EA,
        "EA_ref": ea_ref,
        "EA_error": EA - ea_ref,
        "IP_pred": IP,
        "IP_ref": ip_ref,
        "IP_error": IP - ip_ref,
        "E_offset_anion":  offsets.get(-1, 0.0),
        "E_offset_cation": offsets.get(+1, 0.0),
        "Q_asym_anion":    q_asyms.get(-1, float("nan")),
        "collapse_any":    any(collapse_flags.values()),
    }


def run_transfer(
    ckpt_path: Path,
    out_csv: Path,
    device,
    phase: str = "A",
    n_eval_min: int = 2,
    n_eval_max: int = 10,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
    broadcast_per_atom: bool = True,
    label: str = "Phase E",
):
    """Evaluate EA/IP for Agₙ (n_eval_min..n_eval_max) and write CSV.

    Separates training range (Ag2–Ag6) from transfer range (Ag7–Ag10) in output.
    """
    print(f"\n── {label} transfer evaluation ────────────────────────────────────")
    print(f"  Checkpoint:          {ckpt_path}")
    print(f"  Broadcast per-atom:  {broadcast_per_atom}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state: dict = dict(ckpt.get("trainable_state", ckpt))

    eps_e = float(state.get("carrier_offset.eps_injected_electron", torch.tensor(0.0)))
    eps_h = float(state.get("carrier_offset.eps_injected_hole",     torch.tensor(0.0)))
    print(f"  eps_injected_electron = {eps_e:+.4f} kcal/mol")
    print(f"  eps_injected_hole     = {eps_h:+.4f} kcal/mol")

    all_records = build_cluster_records(n_min=n_eval_min, n_max=n_eval_max)
    records = {(r["n"], r["charge"]): r for r in all_records if r["coords"] is not None}

    rows = []
    train_rows = []
    transfer_rows = []

    print(f"\n  {'n':>3}  {'EA_ref':>8}  {'EA_pred':>8}  {'EA_err':>8}  "
          f"{'IP_ref':>8}  {'IP_pred':>8}  {'IP_err':>8}  {'Eoff_an':>9}  "
          f"{'col':>3}  {'range':>8}")
    print("  " + "─" * 90)

    for n in range(n_eval_min, n_eval_max + 1):
        result = evaluate_agn(n, records, state, device, phase,
                              relax_steps, lr_relax, broadcast_per_atom)
        if result is None:
            print(f"  Ag{n}: geometry missing — skip")
            continue

        rows.append(result)
        range_label = "TRAIN" if n <= 6 else "TRANSFER"
        if n <= 6:
            train_rows.append(result)
        else:
            transfer_rows.append(result)

        col_str = "YES" if result["collapse_any"] else "no"
        print(f"  {n:>3}  {result['EA_ref']:>+8.2f}  {result['EA_pred']:>+8.2f}"
              f"  {result['EA_error']:>+8.2f}  "
              f"{result['IP_ref']:>+8.2f}  {result['IP_pred']:>+8.2f}"
              f"  {result['IP_error']:>+8.2f}  "
              f"{result['E_offset_anion']:>+9.3f}  {col_str:>3}  {range_label:>8}")

    # Summary statistics
    print()
    if train_rows:
        mae_ea_tr = sum(abs(r["EA_error"]) for r in train_rows) / len(train_rows)
        mae_ip_tr = sum(abs(r["IP_error"]) for r in train_rows) / len(train_rows)
        print(f"  Training MAE (Ag2–Ag6):    EA={mae_ea_tr:.2f}  IP={mae_ip_tr:.2f} kcal/mol")
    if transfer_rows:
        mae_ea_tf = sum(abs(r["EA_error"]) for r in transfer_rows) / len(transfer_rows)
        mae_ip_tf = sum(abs(r["IP_error"]) for r in transfer_rows) / len(transfer_rows)
        print(f"  Transfer MAE  (Ag7–Ag10):  EA={mae_ea_tf:.2f}  IP={mae_ip_tf:.2f} kcal/mol")
        has_collapse = any(r["collapse_any"] for r in transfer_rows)
        has_nan = any(not math.isfinite(r["EA_pred"]) or not math.isfinite(r["IP_pred"])
                      for r in transfer_rows)
        print()
        if has_nan:
            print("  TRANSFER STATUS: FAIL — NaN in predictions")
        elif has_collapse:
            print("  TRANSFER STATUS: FAIL — carrier collapse in transfer range")
        else:
            print("  TRANSFER STATUS: PASS — no NaN, no collapse")
            print(f"  Phase D baseline: EA=273.9  IP=633.5 kcal/mol (Ag7–Ag10, no broadcast)")
            if mae_ea_tf < 273.9 or mae_ip_tf < 633.5:
                print(f"  IMPROVEMENT DETECTED vs Phase D baseline.")
            else:
                print(f"  No improvement vs Phase D baseline — model lacks size-dependent physics.")

    # Write CSV
    fieldnames = ["n", "range", "EA_ref", "EA_pred", "EA_error",
                  "IP_ref", "IP_pred", "IP_error",
                  "E_offset_anion", "E_offset_cation", "Q_asym_anion", "collapse_any"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            r["range"] = "TRAIN" if r["n"] <= 6 else "TRANSFER"
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"\n  CSV written → {out_csv}")
    return rows


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "ag_phaseE.pt")
    ap.add_argument("--csv", type=Path,
                    default=ROOT / "results" / "ag_transfer_phaseE.csv")
    ap.add_argument("--n-min",         type=int,   default=2)
    ap.add_argument("--n-max",         type=int,   default=10)
    ap.add_argument("--relax-steps",   type=int,   default=40)
    ap.add_argument("--lr-relax",      type=float, default=5e-3)
    ap.add_argument("--phase",         type=str,   default="A")
    ap.add_argument("--device",        type=str,   default="auto")
    ap.add_argument("--no-broadcast",  action="store_true",
                    help="Disable per-atom broadcasting (shows legacy behaviour)")
    ap.add_argument("--label",         type=str,   default="Phase E")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_transfer(
        ckpt_path         = args.checkpoint,
        out_csv           = args.csv,
        device            = device,
        phase             = args.phase,
        n_eval_min        = args.n_min,
        n_eval_max        = args.n_max,
        relax_steps       = args.relax_steps,
        lr_relax          = args.lr_relax,
        broadcast_per_atom= not args.no_broadcast,
        label             = args.label,
    )


if __name__ == "__main__":
    main()
