#!/usr/bin/env python3
"""1D Phase B preconditioning scan for coulomb.raw_gamma_ee.

Loads the Phase A locked checkpoint, sweeps gamma_ee over a multiplicative
grid around the current value, evaluates EA/IP for each candidate, and saves
the best to ag2_phaseB_gammaee_preconditioned.pt.

Usage:
    python training/precondition_ag2_phaseB_gammaee.py \
        --input  results/sanity/ag2_phaseA_locked.pt \
        --output results/sanity/ag2_phaseB_gammaee_preconditioned.pt \
        --csv    results/sanity/ag2_gammaee_scan.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device
from aurora_parameter_groups import compatible_load_trainable_state, trainable_state_dict
from datasets.ag_dataset_loader import build_ag2_phaseA_records
from train_ag2_sanity import (
    build_ag2,
    evaluate_ag2_physics,
    make_sanity_groups,
)

# ─── scan grid ────────────────────────────────────────────────────────────────

GAMMA_EE_MULTS = [0.25, 0.35, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0, 3.0, 4.0]

EA_TARGET = 24.46   # kcal/mol
IP_TARGET = 179.65  # kcal/mol

# Acceptance windows
EA_LO, EA_HI = 15.0, 35.0
IP_LO, IP_HI = 150.0, 210.0
MAX_Q_ASYM   = 0.3
MIN_RNE      = 0.04   # Å — for non-core mobile carriers


def softplus_inv(y: float) -> float:
    """Inverse of softplus: given y = log(1+exp(x)), return x."""
    if y <= 0:
        raise ValueError(f"softplus_inv: y must be positive, got {y}")
    # Numerically stable: x = log(exp(y) - 1) = y + log(1 - exp(-y))
    return math.log(math.expm1(y))


def hard_rejected(phys: dict) -> tuple[bool, str]:
    """Return (rejected, reason) based on physical sanity checks."""
    EA = phys.get("EA", float("nan"))
    IP = phys.get("IP", float("nan"))
    q_asym = phys.get("Q_eff_asym_anion", float("nan"))
    min_rne = phys.get("min_r_Ne_mobile_anion", float("inf"))

    if not (math.isfinite(EA) and math.isfinite(IP)):
        return True, "nonfinite EA/IP"
    if not (EA_LO <= EA <= EA_HI):
        return True, f"EA={EA:.2f} outside [{EA_LO},{EA_HI}]"
    if not (IP_LO <= IP <= IP_HI):
        return True, f"IP={IP:.2f} outside [{IP_LO},{IP_HI}]"
    if math.isfinite(q_asym) and q_asym > MAX_Q_ASYM:
        return True, f"|ΔQ|={q_asym:.3f} > {MAX_Q_ASYM}"
    if math.isfinite(min_rne) and min_rne < MIN_RNE:
        return True, f"min_rne={min_rne:.4f} < {MIN_RNE}"
    return False, ""


def run_scan(
    input_path: Path,
    output_path: Path,
    csv_path: Path,
    device,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
    phase: str = "AB",
):
    # Load Phase A locked checkpoint
    ckpt = torch.load(input_path, map_location="cpu", weights_only=False)
    base_state: dict = ckpt["trainable_state"]

    records = build_ag2_phaseA_records()

    # Extend base_state with Phase B defaults so evaluate_ag2_physics can run
    # under phase "AB" (gamma_ee needs to be in the state dict).
    r_ref = 2.590  # approximate Ag2 neutral bond length
    m_ref, _ = build_ag2(r_ref, 0, device)
    make_sanity_groups(m_ref, phase)
    compatible_load_trainable_state(m_ref, base_state, old_elements=["Ag"])
    ref_full_state = trainable_state_dict(m_ref)
    # Merge: base_state values take priority; add any missing Phase B keys from ref
    full_state = dict(ref_full_state)
    full_state.update(base_state)

    # Read current raw_gamma_ee and derive physical (softplus) value
    raw_gee_key = "coulomb.raw_gamma_ee"
    if raw_gee_key not in full_state:
        print(f"WARNING: {raw_gee_key} not found in state dict after merge.")
        print(f"  Available keys: {list(full_state.keys())}")
        sys.exit(1)

    current_raw_gee = float(full_state[raw_gee_key])
    current_gee     = float(F.softplus(torch.tensor(current_raw_gee)))
    print(f"Phase A locked state loaded from {input_path}")
    print(f"  Current raw_gamma_ee = {current_raw_gee:+.6f}")
    print(f"  Current gamma_ee     = {current_gee:.6f} Å³")
    print(f"  EA target = {EA_TARGET:.2f}  IP target = {IP_TARGET:.2f} kcal/mol")
    print()

    rows = []
    best_score  = float("inf")
    best_state  = None
    best_mult   = None

    fieldnames = [
        "mult", "gamma_ee_physical", "raw_gamma_ee",
        "EA", "IP", "EA_error", "IP_error",
        "score", "rejected", "reject_reason",
        "Q_eff_asym_anion", "min_r_Ne_mobile_anion",
        "E_Ne_anion", "E_ee_anion",
        "E_wall_injected_anion", "E_wall_mobile_anion",
    ]

    print(f"{'mult':>6}  {'gamma_ee':>10}  {'EA':>10}  {'IP':>10}  "
          f"{'ΔEA':>8}  {'ΔIP':>8}  {'score':>10}  status")
    print("-" * 90)

    for mult in GAMMA_EE_MULTS:
        new_gee = current_gee * mult
        try:
            new_raw = softplus_inv(new_gee)
        except ValueError:
            print(f"  mult={mult:.2f}: softplus_inv failed (new_gee={new_gee:.4f}) — skip")
            rows.append({
                "mult": mult, "gamma_ee_physical": new_gee, "raw_gamma_ee": float("nan"),
                "EA": float("nan"), "IP": float("nan"),
                "EA_error": float("nan"), "IP_error": float("nan"),
                "score": float("inf"), "rejected": True,
                "reject_reason": "softplus_inv failed",
                **{k: float("nan") for k in fieldnames if k not in [
                    "mult", "gamma_ee_physical", "raw_gamma_ee",
                    "EA", "IP", "EA_error", "IP_error",
                    "score", "rejected", "reject_reason"]},
            })
            continue

        # Build candidate state: copy full_state, override gamma_ee only
        candidate_state = {
            k: (torch.tensor(new_raw, dtype=v.dtype) if k == raw_gee_key else v.clone())
            for k, v in full_state.items()
        }

        phys = evaluate_ag2_physics(
            candidate_state, phase, device, records,
            relax_steps=relax_steps, lr_relax=lr_relax,
        )

        rejected, reason = hard_rejected(phys)
        score = (abs(phys["EA"] - EA_TARGET) + abs(phys["IP"] - IP_TARGET)
                 if not rejected else float("inf"))

        bd_an = phys.get("breakdowns", {}).get(-1, {})
        row = {
            "mult":                  mult,
            "gamma_ee_physical":     new_gee,
            "raw_gamma_ee":          new_raw,
            "EA":                    phys["EA"],
            "IP":                    phys["IP"],
            "EA_error":              phys["EA_error"],
            "IP_error":              phys["IP_error"],
            "score":                 score,
            "rejected":              rejected,
            "reject_reason":         reason,
            "Q_eff_asym_anion":      phys.get("Q_eff_asym_anion", float("nan")),
            "min_r_Ne_mobile_anion": phys.get("min_r_Ne_mobile_anion", float("nan")),
            "E_Ne_anion":            bd_an.get("E_Ne",             float("nan")),
            "E_ee_anion":            bd_an.get("E_ee",             float("nan")),
            "E_wall_injected_anion": bd_an.get("E_wall_injected",  float("nan")),
            "E_wall_mobile_anion":   bd_an.get("E_wall_mobile",    float("nan")),
        }
        rows.append(row)

        status = f"REJECT ({reason})" if rejected else f"score={score:.3f}"
        print(f"  {mult:>5.2f}  {new_gee:>10.4f}  {phys['EA']:>10.3f}  {phys['IP']:>10.3f}"
              f"  {phys['EA_error']:>+8.3f}  {phys['IP_error']:>+8.3f}"
              f"  {score:>10.3f}  {status}")

        if not rejected and score < best_score:
            best_score = score
            best_state = candidate_state
            best_mult  = mult

    print()

    # Write CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV written → {csv_path}")

    # Print top valid candidates
    valid = [r for r in rows if not r["rejected"] and math.isfinite(r["score"])]
    valid.sort(key=lambda r: r["score"])

    if not valid:
        print("\nNo valid candidates. All candidates hard-rejected.")
        print("Consider widening GAMMA_EE_MULTS or relaxing acceptance windows.")
        return None

    print(f"\nTop {min(5, len(valid))} valid candidates:")
    print(f"  {'mult':>6}  {'gamma_ee':>10}  {'EA':>10}  {'IP':>10}  {'score':>10}")
    for r in valid[:5]:
        print(f"  {r['mult']:>6.2f}  {r['gamma_ee_physical']:>10.4f}"
              f"  {r['EA']:>10.3f}  {r['IP']:>10.3f}  {r['score']:>10.4f}")

    # Save best
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "phase":           phase,
        "epoch":           -1,
        "trainable_state": best_state,
        "elements":        ["Ag"],
        "scan_meta": {
            "source":          str(input_path),
            "best_mult":       best_mult,
            "best_gamma_ee":   float(F.softplus(torch.tensor(
                float(best_state[raw_gee_key])))),
            "best_EA":         valid[0]["EA"],
            "best_IP":         valid[0]["IP"],
            "best_score":      best_score,
        },
    }, output_path)
    print(f"\nBest candidate (mult={best_mult:.2f}) saved → {output_path}")
    print(f"  gamma_ee = {float(F.softplus(torch.tensor(float(best_state[raw_gee_key])))):.4f} Å³")
    print(f"  EA = {valid[0]['EA']:+.3f}  IP = {valid[0]['IP']:+.3f} kcal/mol"
          f"  score = {best_score:.4f}")

    return best_state


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input",  type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseA_locked.pt",
                    help="Phase A locked checkpoint (default: results/sanity/ag2_phaseA_locked.pt)")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseB_gammaee_preconditioned.pt",
                    help="Output checkpoint path")
    ap.add_argument("--csv",    type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_gammaee_scan.csv",
                    help="Output CSV path")
    ap.add_argument("--relax-steps", type=int, default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--phase",       type=str,   default="AB",
                    help="Phase for make_sanity_groups (default: AB)")
    ap.add_argument("--device",      type=str,   default="auto")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")
    print(f"Input:  {args.input}")

    if not args.input.exists():
        print(f"ERROR: input checkpoint not found: {args.input}")
        sys.exit(1)

    run_scan(
        input_path   = args.input,
        output_path  = args.output,
        csv_path     = args.csv,
        device       = device,
        relax_steps  = args.relax_steps,
        lr_relax     = args.lr_relax,
        phase        = args.phase,
    )


if __name__ == "__main__":
    main()
