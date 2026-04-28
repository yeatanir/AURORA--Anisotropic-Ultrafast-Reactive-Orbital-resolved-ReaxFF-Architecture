#!/usr/bin/env python3
"""Parameter sensitivity diagnostic for Ag₂ EA/IP separation.

For each trainable parameter, perturbs it by ±1% around the Phase A locked
checkpoint and measures how much EA and IP change independently.  The key
metric is the separation_score = |dIP| / (|dEA| + ε): a high value means
the parameter can move IP without moving EA by the same amount.

If no existing parameter achieves separation_score > 3 with |dIP| > 0.5,
the model lacks the necessary degrees of freedom to independently tune EA and
IP and a new physics term is required.

Usage:
    python training/diagnose_ag2_parameter_sensitivity.py
    python training/diagnose_ag2_parameter_sensitivity.py --dry-run
    python training/diagnose_ag2_parameter_sensitivity.py --pct 0.05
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
from train_ag2_sanity import build_ag2, evaluate_ag2_physics, make_sanity_groups

# ─── parameters to scan ───────────────────────────────────────────────────────

# Full list of candidates. Missing params are warned and skipped.
PARAMS_TO_SCAN = [
    "coulomb.raw_gamma_ne",
    "coulomb.raw_gamma_ee",
    "coulomb.raw_wall_A",
    "coulomb.raw_ws_mobile",
    "coulomb.raw_ws_injected",
    "overlap.A_same",
    "overlap.A_opp",
    "overlap.C_same",
    "overlap.C_opp",
    "overlap.w_s",
    "overlap.w_p",
    "overlap.w_d",
    "overlap.u_s",
    "overlap.u_p",
    "overlap.u_d",
    "overlap.raw_B_ne",
    "overlap.l_corr",
]

# Params that are stored as raw values passed through softplus().
# For these, perturbation is applied to the physical (post-softplus) value
# and then converted back, so the perturbation is meaningful in physical units.
RAW_SOFTPLUS_PARAMS = frozenset(
    p for p in PARAMS_TO_SCAN if p.split(".")[-1].startswith("raw_")
)

# Evaluation phase: use AB so the full state dict (Phase A + model defaults
# for Phase B params) is loaded into the model before forward pass.
EVAL_PHASE = "AB"

# Decision thresholds (from spec)
GOOD_SEP_SCORE = 3.0
GOOD_MIN_DIP   = 0.5
EA_SAFE_LO     = 20.0
EA_SAFE_HI     = 30.0

# ─── math helpers ─────────────────────────────────────────────────────────────

def softplus_inv(y: float) -> float:
    """Inverse of softplus: given y = log(1 + exp(x)), return x.

    Numerically stable form: x = log(exp(y) - 1).
    Raises ValueError for y ≤ 0 (outside the range of softplus).
    """
    if y <= 0.0:
        raise ValueError(f"softplus_inv: input must be positive, got {y:.6g}")
    return math.log(math.expm1(y))


def perturb_state(
    base_state: dict,
    param_name: str,
    sign: float,
    pct: float = 0.01,
) -> dict | None:
    """Return a new state dict with exactly one parameter perturbed.

    Does NOT mutate base_state.  Returns None if the perturbation would produce
    an invalid physical value (e.g. negative softplus input).

    Perturbation rules:
      - raw softplus params: perturb the physical value (post-softplus) then
        convert back via softplus_inv, so the perturbation is in physical units.
      - unconstrained params with |value| > 1e-4: multiplicative ×(1 ± pct).
      - unconstrained params near zero: additive ± 1e-3.
    """
    val = base_state[param_name]
    new_state = {k: v.clone() for k, v in base_state.items()}

    if param_name in RAW_SOFTPLUS_PARAMS:
        # Perturb physical value (post-softplus) element-wise, then invert back.
        phys_t = F.softplus(val.float())
        new_phys_t = phys_t * (1.0 + sign * pct)
        if (new_phys_t <= 0.0).any():
            return None
        try:
            new_raw_vals = [softplus_inv(float(y)) for y in new_phys_t.flatten()]
        except ValueError:
            return None
        new_raw_t = torch.tensor(new_raw_vals, dtype=val.dtype, device=val.device).reshape(val.shape)
        new_state[param_name] = new_raw_t
    else:
        if val.abs().max() < 1e-4:
            new_state[param_name] = val + sign * 1e-3
        else:
            new_state[param_name] = val * (1.0 + sign * pct)

    return new_state


# ─── state-dict builder ───────────────────────────────────────────────────────

def build_full_state(ckpt_path: Path, device) -> dict:
    """Load Phase A checkpoint and extend with model defaults for Phase B params.

    Returns a merged state dict where:
      - Phase A trained values take priority (from checkpoint)
      - Phase B / AB params not in the checkpoint are filled from a fresh model
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_state: dict = ckpt["trainable_state"]

    # Fresh reference model with AB groups → discover all AB param names
    r_ref = 2.590  # approximate Ag₂ neutral bond length (Å)
    m_ref, _ = build_ag2(r_ref, 0, device)
    make_sanity_groups(m_ref, EVAL_PHASE)
    compatible_load_trainable_state(m_ref, base_state, old_elements=["Ag"])
    ref_state = trainable_state_dict(m_ref)

    # Merge: base_state (Phase A trained) overrides ref_state (model defaults)
    full_state = dict(ref_state)
    full_state.update(base_state)
    return full_state


# ─── sensitivity calculation ──────────────────────────────────────────────────

def classify(dEA: float, dIP: float, sep_score: float, opp_lock: float) -> str:
    """Assign status label to a parameter based on its sensitivity profile."""
    if sep_score > GOOD_SEP_SCORE and abs(dIP) > GOOD_MIN_DIP:
        return "GOOD"
    if opp_lock < 0.1 and abs(dEA) > 0.5:
        return "DEGENERATE"
    if abs(dEA) < 0.1 and abs(dIP) < 0.1:
        return "WEAK"
    return "MIXED"


def run_sensitivity(
    ckpt_path: Path,
    out_csv: Path,
    device,
    records,
    pct: float = 0.01,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
    dry_run: bool = False,
) -> list[dict]:
    """Run the full parameter sensitivity scan and return rows sorted by separation_score."""

    full_state = build_full_state(ckpt_path, device)

    # Baseline evaluation — all three charge states with the same parameters
    print(f"Evaluating baseline from {ckpt_path.name} ...")
    base = evaluate_ag2_physics(full_state, EVAL_PHASE, device, records,
                                 relax_steps=relax_steps, lr_relax=lr_relax)
    EA0 = base["EA"]
    IP0 = base["IP"]
    S0  = EA0 + IP0
    print(f"  Baseline: EA={EA0:+.3f}  IP={IP0:+.3f}  EA+IP={S0:+.3f} kcal/mol")
    print(f"  Targets:  EA={base['EA'] - base['EA_error']:+.3f}  IP={IP0 - base['IP_error']:+.3f}")
    print()

    params_to_probe = PARAMS_TO_SCAN[:3] if dry_run else PARAMS_TO_SCAN
    if dry_run:
        print(f"[dry-run] Scanning only first {len(params_to_probe)} parameters.")

    rows = []
    for param in params_to_probe:
        if param not in full_state:
            print(f"  SKIP {param}: not found in state dict")
            rows.append({
                "param": param, "shape": "missing",
                "EA_base": EA0, "IP_base": IP0,
                "EA_plus": float("nan"), "IP_plus": float("nan"),
                "EA_minus": float("nan"), "IP_minus": float("nan"),
                "dEA": float("nan"), "dIP": float("nan"), "dSUM": float("nan"),
                "separation_score": float("nan"), "opposite_lock": float("nan"),
                "status": "MISSING",
            })
            continue

        val = full_state[param]
        shape_str = str(tuple(val.shape)) if val.dim() > 0 else "scalar"
        print(f"  {param} ({shape_str})", end="  ", flush=True)

        # Perturb +
        state_plus = perturb_state(full_state, param, sign=+1.0, pct=pct)
        if state_plus is None:
            print("skip: + perturbation invalid")
            rows.append({
                "param": param, "shape": shape_str,
                "EA_base": EA0, "IP_base": IP0,
                "EA_plus": float("nan"), "IP_plus": float("nan"),
                "EA_minus": float("nan"), "IP_minus": float("nan"),
                "dEA": float("nan"), "dIP": float("nan"), "dSUM": float("nan"),
                "separation_score": float("nan"), "opposite_lock": float("nan"),
                "status": "SKIP",
            })
            continue

        r_plus = evaluate_ag2_physics(state_plus, EVAL_PHASE, device, records,
                                       relax_steps=relax_steps, lr_relax=lr_relax)
        EA_plus = r_plus["EA"]
        IP_plus = r_plus["IP"]

        # Perturb −
        state_minus = perturb_state(full_state, param, sign=-1.0, pct=pct)
        if state_minus is None:
            print("skip: − perturbation invalid")
            rows.append({
                "param": param, "shape": shape_str,
                "EA_base": EA0, "IP_base": IP0,
                "EA_plus": EA_plus, "IP_plus": IP_plus,
                "EA_minus": float("nan"), "IP_minus": float("nan"),
                "dEA": float("nan"), "dIP": float("nan"), "dSUM": float("nan"),
                "separation_score": float("nan"), "opposite_lock": float("nan"),
                "status": "SKIP",
            })
            continue

        r_minus = evaluate_ag2_physics(state_minus, EVAL_PHASE, device, records,
                                        relax_steps=relax_steps, lr_relax=lr_relax)
        EA_minus = r_minus["EA"]
        IP_minus = r_minus["IP"]

        # Central finite differences
        dEA  = (EA_plus - EA_minus) / 2.0
        dIP  = (IP_plus - IP_minus) / 2.0
        dSUM = ((EA_plus + IP_plus) - (EA_minus + IP_minus)) / 2.0

        # Separation score: high → parameter moves IP much more than EA
        sep_score = abs(dIP) / (abs(dEA) + 1e-6)

        # Opposite-lock: near 0 → dEA ≈ −dIP (bad degeneracy, like E0 shift)
        opp_lock  = abs(dEA + dIP) / (abs(dEA) + abs(dIP) + 1e-6)

        status = classify(dEA, dIP, sep_score, opp_lock)
        print(f"dEA={dEA:+.3f}  dIP={dIP:+.3f}  dSUM={dSUM:+.3f}  "
              f"sep={sep_score:.2f}  lock={opp_lock:.2f}  [{status}]")

        rows.append({
            "param": param, "shape": shape_str,
            "EA_base": EA0, "IP_base": IP0,
            "EA_plus": EA_plus, "IP_plus": IP_plus,
            "EA_minus": EA_minus, "IP_minus": IP_minus,
            "dEA": dEA, "dIP": dIP, "dSUM": dSUM,
            "separation_score": sep_score,
            "opposite_lock": opp_lock,
            "status": status,
        })

    # ── ranked output ─────────────────────────────────────────────────────────
    valid = [r for r in rows if math.isfinite(r.get("separation_score", float("nan")))]
    valid.sort(key=lambda r: -r["separation_score"])

    print()
    print("─" * 100)
    print(f"  {'param':<35}  {'dEA':>8}  {'dIP':>8}  {'dSUM':>8}  "
          f"{'sep_score':>10}  {'opp_lock':>9}  status")
    print("─" * 100)
    for r in valid:
        print(f"  {r['param']:<35}  {r['dEA']:>+8.3f}  {r['dIP']:>+8.3f}  "
              f"{r['dSUM']:>+8.3f}  {r['separation_score']:>10.3f}  "
              f"{r['opposite_lock']:>9.3f}  {r['status']}")
    print("─" * 100)

    # ── write CSV ─────────────────────────────────────────────────────────────
    fieldnames = [
        "param", "shape", "EA_base", "IP_base",
        "EA_plus", "IP_plus", "EA_minus", "IP_minus",
        "dEA", "dIP", "dSUM", "separation_score", "opposite_lock", "status",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV written → {out_csv}")

    # ── decision rule ─────────────────────────────────────────────────────────
    good_params = [
        r for r in valid
        if r["status"] == "GOOD"
        and abs(r.get("dIP", 0)) > GOOD_MIN_DIP
        and EA_SAFE_LO <= r["EA_plus"] <= EA_SAFE_HI
        and EA_SAFE_LO <= r["EA_minus"] <= EA_SAFE_HI
    ]

    print()
    if good_params:
        print("=" * 70)
        for r in good_params:
            print(f"FOUND SEPARATING PARAMETER: {r['param']}")
        print("Next step: train only these separating parameters.")
        print("=" * 70)
    else:
        print("=" * 70)
        print("NO EXISTING PARAMETER BREAKS EA/IP DEGENERACY.")
        print("Do not keep training overlap blindly.")
        print("Next step: add minimal injected electron/hole carrier offset")
        print("           and validate transfer to Ag3–Ag10.")
        print("=" * 70)

    return rows


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseA_locked.pt")
    ap.add_argument("--csv", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_parameter_sensitivity.csv")
    ap.add_argument("--pct",         type=float, default=0.01,
                    help="Perturbation size as fraction of current value (default: 0.01 = 1%%)")
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--device",      type=str,   default="auto")
    ap.add_argument("--dry-run",     action="store_true",
                    help="Evaluate only first 3 parameters (for fast testing)")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device:     {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Perturbation: ±{args.pct * 100:.1f}%")
    print()

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    records = build_ag2_phaseA_records()

    run_sensitivity(
        ckpt_path   = args.checkpoint,
        out_csv     = args.csv,
        device      = device,
        records     = records,
        pct         = args.pct,
        relax_steps = args.relax_steps,
        lr_relax    = args.lr_relax,
        dry_run     = args.dry_run,
    )


if __name__ == "__main__":
    main()
