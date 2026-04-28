#!/usr/bin/env python3
"""Part 1 — Full energy-channel audit for Agₙ (n=2..10), all charges.

For each (n, charge) tuple, loads the Phase D checkpoint, broadcasts
per-atom parameters, relaxes carriers, evaluates E_total, and writes every
breakdown term to a CSV.  The output lets us see *which* channels change most
between Ag2 and Ag5 (and Ag7..10) without any training.

Output:
    results/audit/ag_energy_channels.csv
    (printed summary table to stdout)

Usage:
    python analysis/audit_ag_energy_channels.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --n-min 2 --n-max 10 \\
        --out results/audit/ag_energy_channels.csv
"""

from __future__ import annotations

import argparse
import csv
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
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_ag_multi_cluster import build_agn, _load_state_into_model
from train_ag2_sanity import make_sanity_groups

# Ordered list of breakdown columns we want in the CSV
CHANNEL_KEYS = [
    "E_total",
    "E_host",
    "E_coul",
    "E_NN",
    "E_Ne",
    "E_ee",
    "E_wall_Ne",
    "E_wall_d",
    "E_wall_mobile",
    "E_wall_injected",
    "E_exchange",
    "E_corr",
    "E_signed_bonding",
    "E_aniso_ne",
    "E_valence_corr",
    "E_constraints",
    "E_kin_width",
    "E_forbidden_l",
    "E_mobile_lock",
    "E_carrier_offset",
    "E_offset_injected_electron",
    "E_offset_injected_hole",
]


def evaluate_single(n: int, charge: int, coords, state: dict, device,
                    relax_steps: int = 40) -> dict | None:
    """Load model, relax, evaluate all channels. Returns flat dict or None."""
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)

    for p in m.parameters():
        p.requires_grad_(False)

    # Re-enable active space for relax
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=5e-3)
    for p in m.active.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        E, info = m(R)
    bd = tensor_breakdown_to_float(info["breakdown"])

    Q_eff = info["Q_eff"].detach().cpu().tolist()
    q_asym = max(Q_eff) - min(Q_eff)

    row = {"n": n, "charge": charge}
    for k in CHANNEL_KEYS:
        row[k] = bd.get(k, float("nan"))
    row["Q_asym"] = q_asym
    return row


def run_audit(ckpt_path: Path, out_csv: Path, device,
              n_min: int = 2, n_max: int = 10,
              relax_steps: int = 40) -> list[dict]:

    print(f"\n── Energy channel audit ─────────────────────────────────────────────────")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Clusters:   Ag{n_min}..Ag{n_max}, charges {{0, -1, +1}}")

    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = dict(ckpt.get("trainable_state", ckpt))

    all_records = build_cluster_records(n_min=n_min, n_max=n_max)
    records = {(r["n"], r["charge"]): r for r in all_records if r["coords"] is not None}

    rows: list[dict] = []
    for n in range(n_min, n_max + 1):
        for ch in [0, -1, +1]:
            if (n, ch) not in records:
                print(f"  Ag{n} charge={ch:+d}: no geometry — skip")
                continue
            coords = records[(n, ch)]["coords"]
            row = evaluate_single(n, ch, coords, state, device, relax_steps)
            if row is None:
                print(f"  Ag{n} charge={ch:+d}: evaluation failed")
                continue
            rows.append(row)

    # Print compact summary (E_total + key channels per cluster, neutral only)
    print(f"\n  {'n':>3}  {'E_total':>10}  {'E_coul':>10}  {'E_exchange':>10}"
          f"  {'E_corr':>10}  {'E_aniso_ne':>10}  {'E_wall_Ne':>10}  {'E_kin_w':>10}")
    print("  " + "─" * 95)
    for row in rows:
        if row["charge"] != 0:
            continue
        print(f"  {row['n']:>3}  {row['E_total']:>+10.2f}  {row['E_coul']:>+10.2f}"
              f"  {row['E_exchange']:>+10.2f}  {row['E_corr']:>+10.2f}"
              f"  {row['E_aniso_ne']:>+10.2f}  {row['E_wall_Ne']:>+10.2f}"
              f"  {row['E_kin_width']:>+10.2f}")

    # EA / IP computed from triplet rows
    print(f"\n  {'n':>3}  {'EA_pred':>9}  {'EA_ref':>9}  {'EA_err':>9}"
          f"  {'IP_pred':>9}  {'IP_ref':>9}  {'IP_err':>9}")
    print("  " + "─" * 70)
    triplets = {}
    for row in rows:
        triplets.setdefault(row["n"], {})[row["charge"]] = row["E_total"]
    for n, es in sorted(triplets.items()):
        if not all(ch in es for ch in [0, -1, +1]):
            continue
        ea_pred = es[0] - es[-1]
        ip_pred = es[+1] - es[0]
        ea_ref  = ea_kcal(n)
        ip_ref  = ip_kcal(n)
        print(f"  {n:>3}  {ea_pred:>+9.2f}  {ea_ref:>+9.2f}  {ea_pred-ea_ref:>+9.2f}"
              f"  {ip_pred:>+9.2f}  {ip_ref:>+9.2f}  {ip_pred-ip_ref:>+9.2f}")

    # Write CSV
    fieldnames = ["n", "charge"] + CHANNEL_KEYS + ["Q_asym"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  CSV written → {out_csv}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "audit" / "ag_energy_channels.csv")
    ap.add_argument("--n-min",       type=int,   default=2)
    ap.add_argument("--n-max",       type=int,   default=10)
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--device",      type=str,   default="auto")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_audit(args.checkpoint, args.out, device,
              n_min=args.n_min, n_max=args.n_max,
              relax_steps=args.relax_steps)


if __name__ == "__main__":
    main()
