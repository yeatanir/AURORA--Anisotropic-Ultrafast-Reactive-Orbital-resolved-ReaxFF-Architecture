#!/usr/bin/env python3
"""Part 3 — Energy channel toggle ablation for Ag2, Ag3, Ag5.

For each cluster, evaluates EA and IP under six ablations:
  baseline           — all channels on (reference)
  no_aniso_ne        — enable_aniso_ne=False
  no_corr            — enable_corr=False
  no_pauli           — enable_pauli=False (kills exchange)
  no_carrier_offset  — enable_carrier_offset=False
  no_wall            — enable_wall=False
  no_kin_width       — enable_kin_width=False

For each ablation, the verdict is:
  INACTIVE — |ΔEA| < 1 and |ΔIP| < 1 kcal/mol vs baseline → channel does nothing
  ACTIVE   — channel shifts EA/IP meaningfully
  DANGEROUS — channel disabled makes |error| > 2× worse

Output:
    results/audit/ag_channel_toggle.csv  (one row per cluster × ablation)
    Printed summary table with INACTIVE/ACTIVE/DANGEROUS verdict

Usage:
    python analysis/test_energy_channel_toggles.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt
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

# Ablation configurations: (label, kwargs to AuroraNet.forward)
ABLATIONS = [
    ("baseline",          {}),
    ("no_aniso_ne",       {"enable_aniso_ne":       False}),
    ("no_corr",           {"enable_corr":            False}),
    ("no_pauli",          {"enable_pauli":           False}),
    ("no_carrier_offset", {"enable_carrier_offset":  False}),
    ("no_wall",           {"enable_wall":            False}),
    ("no_kin_width",      {"enable_kin_width":       False}),
]

EVAL_CLUSTERS = [2, 3, 5]   # Ag2 (calibrated), Ag3 (good transfer), Ag5 (catastrophe)


def _relax_model(m, R, relax_steps):
    for p in m.parameters():
        p.requires_grad_(False)
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=5e-3)
    for p in m.active.parameters():
        p.requires_grad_(False)


def eval_ea_ip(n: int, charge: int, coords, state: dict, device,
               relax_steps: int, toggle_kwargs: dict) -> float | None:
    """Return E_total for one (cluster, charge) with given channel toggles."""
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)
    _relax_model(m, R, relax_steps)
    with torch.no_grad():
        E, _ = m(R, **toggle_kwargs)
    return float(E)


def run_toggles(ckpt_path: Path, out_csv: Path, device, relax_steps: int = 40):
    print(f"\n── Channel toggle ablation ──────────────────────────────────────────────")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Clusters:   {EVAL_CLUSTERS}")

    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = dict(ckpt.get("trainable_state", ckpt))

    all_records = build_cluster_records(n_min=min(EVAL_CLUSTERS),
                                         n_max=max(EVAL_CLUSTERS))
    records = {(r["n"], r["charge"]): r for r in all_records if r["coords"] is not None}

    rows: list[dict] = []

    for n in EVAL_CLUSTERS:
        if not all((n, ch) in records for ch in [0, -1, +1]):
            print(f"  Ag{n}: missing charge states — skip")
            continue

        ea_ref = ea_kcal(n)
        ip_ref = ip_kcal(n)

        # Baseline EA/IP (needed to compute ΔEA/ΔIP for each ablation)
        ea_base = None
        ip_base = None

        print(f"\n  Ag{n}  (EA_ref={ea_ref:+.2f}  IP_ref={ip_ref:+.2f} kcal/mol)")
        print(f"    {'ablation':25s}  {'EA':>8}  {'IP':>8}  "
              f"{'ΔEA':>8}  {'ΔIP':>8}  {'verdict':12s}")
        print("    " + "─" * 78)

        for label, kwargs in ABLATIONS:
            E = {}
            ok = True
            for ch in [0, -1, +1]:
                coords = records[(n, ch)]["coords"]
                val = eval_ea_ip(n, ch, coords, state, device, relax_steps, kwargs)
                if val is None:
                    ok = False
                    break
                E[ch] = val
            if not ok:
                print(f"    {label:25s}  evaluation failed")
                continue

            ea_pred = E[0] - E[-1]
            ip_pred = E[+1] - E[0]
            ea_err  = ea_pred - ea_ref
            ip_err  = ip_pred - ip_ref

            if label == "baseline":
                ea_base = ea_pred
                ip_base = ip_pred
                delta_ea = 0.0
                delta_ip = 0.0
            else:
                delta_ea = ea_pred - ea_base if ea_base is not None else float("nan")
                delta_ip = ip_pred - ip_base if ip_base is not None else float("nan")

            # Verdict logic
            inactive_thresh = 1.0    # kcal/mol
            dangerous_mult  = 2.0
            base_ea_err = abs(ea_base - ea_ref) if ea_base is not None else 0.0
            base_ip_err = abs(ip_base - ip_ref) if ip_base is not None else 0.0

            if label == "baseline":
                verdict = "BASELINE"
            elif abs(delta_ea) < inactive_thresh and abs(delta_ip) < inactive_thresh:
                verdict = "INACTIVE"
            elif (abs(ea_err) > dangerous_mult * max(base_ea_err, 1.0) or
                  abs(ip_err) > dangerous_mult * max(base_ip_err, 1.0)):
                verdict = "DANGEROUS"
            else:
                verdict = "ACTIVE"

            print(f"    {label:25s}  {ea_pred:>+8.2f}  {ip_pred:>+8.2f}  "
                  f"{delta_ea:>+8.2f}  {delta_ip:>+8.2f}  {verdict:12s}")

            rows.append({
                "n": n,
                "ablation": label,
                "EA_pred": ea_pred,
                "IP_pred": ip_pred,
                "EA_ref":  ea_ref,
                "IP_ref":  ip_ref,
                "EA_error": ea_err,
                "IP_error": ip_err,
                "delta_EA": delta_ea,
                "delta_IP": delta_ip,
                "verdict":  verdict,
            })

    # Write CSV
    fieldnames = ["n", "ablation", "EA_pred", "IP_pred", "EA_ref", "IP_ref",
                  "EA_error", "IP_error", "delta_EA", "delta_IP", "verdict"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  CSV written → {out_csv}")

    # Overall summary
    print(f"\n  ── Verdict summary ──")
    for label, _ in ABLATIONS:
        if label == "baseline":
            continue
        verdicts = [r["verdict"] for r in rows if r["ablation"] == label]
        if not verdicts:
            continue
        dangerous = verdicts.count("DANGEROUS")
        inactive  = verdicts.count("INACTIVE")
        active    = verdicts.count("ACTIVE")
        print(f"    {label:25s}  INACTIVE={inactive}  ACTIVE={active}  DANGEROUS={dangerous}")

    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "audit" / "ag_channel_toggle.csv")
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--device",      type=str,   default="auto")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_toggles(args.checkpoint, args.out, device, args.relax_steps)


if __name__ == "__main__":
    main()
