#!/usr/bin/env python3
"""Ag₂ carrier-type offset calibration (Phase D).

Sets eps_injected_electron and eps_injected_hole to exactly hit the DFT EA/IP
targets using the analytic solution (no iterative training required):

    eps_e = EA_current - EA_target   →  EA_new = EA_current - eps_e = target
    eps_h = IP_target  - IP_current  →  IP_new = IP_current + eps_h = target

The analytic solve is exact because the offset term is constant w.r.t. carrier
positions and therefore does not affect carrier relaxation.

After solving, the result is verified by calling evaluate_ag2_physics with the
new state dict to confirm EA and IP hit the targets.

Output: results/sanity/ag2_phaseD_offset.pt

Usage:
    python training/train_ag2_offsets.py --analytic-solve
    python training/train_ag2_offsets.py --checkpoint results/sanity/ag2_phaseA_locked.pt
"""

from __future__ import annotations

import argparse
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
from aurora_parameter_groups import compatible_load_trainable_state, trainable_state_dict
from datasets.ag_dataset_loader import build_ag2_phaseA_records
from train_ag2_sanity import (
    build_ag2,
    evaluate_ag2_physics,
    make_sanity_groups,
)

EA_TARGET = 24.46   # kcal/mol (McKee & Samokhvalov 2017)
IP_TARGET = 179.65  # kcal/mol


def build_extended_state(ckpt_path: Path, device, phase: str = "AD") -> dict:
    """Load Phase A checkpoint and extend with Phase A+D model defaults.

    Returns a state dict that contains both Phase A trained values and the
    carrier_offset parameters (initialised to 0.0 from a fresh model).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_state: dict = ckpt["trainable_state"]

    r_ref = 2.590
    m_ref, _ = build_ag2(r_ref, 0, device)
    # Enable Phase A and D params so their names appear in named_parameters
    make_sanity_groups(m_ref, "A")
    make_sanity_groups(m_ref, "D")  # second call re-enables D group

    # Re-enable both A and D to capture all keys we care about
    for p in m_ref.parameters():
        p.requires_grad_(False)
    make_sanity_groups(m_ref, "A")
    m_ref.carrier_offset.eps_injected_electron.requires_grad_(True)
    m_ref.carrier_offset.eps_injected_hole.requires_grad_(True)

    compatible_load_trainable_state(m_ref, base_state, old_elements=["Ag"])
    ref_state = trainable_state_dict(m_ref)

    # Merge: Phase A trained values dominate; carrier_offset keys come from ref (=0)
    full_state = dict(ref_state)
    full_state.update(base_state)
    return full_state


def run_analytic_solve(
    ckpt_path: Path,
    out_path: Path,
    device,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
):
    records = build_ag2_phaseA_records()

    print(f"Loading Phase A checkpoint: {ckpt_path}")
    full_state = build_extended_state(ckpt_path, device)

    # ── Baseline evaluation ───────────────────────────────────────────────────
    # Use phase "A" so only Phase A Coulomb params are required in the state.
    # carrier_offset params are loaded unconditionally by compatible_load_trainable_state.
    print("\nBaseline evaluation (eps_e = 0, eps_h = 0):")
    base = evaluate_ag2_physics(full_state, "A", device, records,
                                relax_steps=relax_steps, lr_relax=lr_relax)
    EA_base = base["EA"]
    IP_base = base["IP"]
    print(f"  EA = {EA_base:+.4f}  IP = {IP_base:+.4f} kcal/mol")
    print(f"  EA error = {base['EA_error']:+.4f}  IP error = {base['IP_error']:+.4f}")

    # ── Analytic solve ────────────────────────────────────────────────────────
    # Derivation (exact, not an approximation):
    #   E_anion_new = E_anion_base + eps_e
    #   EA_new = E0 - E_anion_new = EA_base - eps_e  →  eps_e = EA_base - target
    #
    #   E_cation_new = E_cation_base + eps_h
    #   IP_new = E_cation_new - E0 = IP_base + eps_h  →  eps_h = target - IP_base
    eps_e = EA_base - EA_TARGET
    eps_h = IP_TARGET - IP_base
    print(f"\nAnalytic solution:")
    print(f"  eps_injected_electron = {eps_e:+.6f} kcal/mol")
    print(f"  eps_injected_hole     = {eps_h:+.6f} kcal/mol")
    print(f"  Expected EA_new = {EA_base - eps_e:+.4f}  (target {EA_TARGET})")
    print(f"  Expected IP_new = {IP_base + eps_h:+.4f}  (target {IP_TARGET})")

    # ── Build new state dict ──────────────────────────────────────────────────
    new_state = dict(full_state)
    new_state["carrier_offset.eps_injected_electron"] = torch.tensor(eps_e, dtype=torch.float32)
    new_state["carrier_offset.eps_injected_hole"]     = torch.tensor(eps_h, dtype=torch.float32)

    # ── Verification ──────────────────────────────────────────────────────────
    print("\nVerification evaluation (with analytic offsets applied):")
    check = evaluate_ag2_physics(new_state, "A", device, records,
                                  relax_steps=relax_steps, lr_relax=lr_relax)
    EA_check = check["EA"]
    IP_check = check["IP"]
    print(f"  EA = {EA_check:+.4f}  (target {EA_TARGET:+.4f})")
    print(f"  IP = {IP_check:+.4f}  (target {IP_TARGET:+.4f})")
    print(f"  EA residual = {EA_check - EA_TARGET:+.4f} kcal/mol")
    print(f"  IP residual = {IP_check - IP_TARGET:+.4f} kcal/mol")

    tol = 0.05  # kcal/mol — should be much smaller if analytic solve is exact
    ea_ok = abs(EA_check - EA_TARGET) < tol
    ip_ok = abs(IP_check - IP_TARGET) < tol
    if ea_ok and ip_ok:
        print("\n  VERIFICATION PASSED: EA and IP hit targets within 0.05 kcal/mol.")
    else:
        print("\n  WARNING: residual larger than 0.05 kcal/mol.")
        print("  This may indicate carrier relaxation changed the energy non-trivially.")
        print("  Offset term should be constant w.r.t. carrier positions —")
        print("  investigate if residual exceeds 0.1 kcal/mol.")

    # ── Also verify that neutral offset = 0 ──────────────────────────────────
    # The neutral Ag2 should have E_carrier_offset = 0 (no injected carriers).
    # We verify this by checking the breakdown energy directly.
    m0, R0 = build_ag2(2.590, 0, device)
    make_sanity_groups(m0, "A")
    compatible_load_trainable_state(m0, new_state, old_elements=["Ag"])
    from aurora_dynamics import relax_electrons
    relax_electrons(m0, R0, n_inner=relax_steps, lr=lr_relax)
    with torch.no_grad():
        _, info0 = m0(R0)
    bd0 = {k: float(v) for k, v in info0["breakdown"].items() if v.ndim == 0}
    E_offset_neutral = bd0.get("E_carrier_offset", float("nan"))
    print(f"\n  Neutral E_carrier_offset = {E_offset_neutral:.6f} kcal/mol  "
          f"(expected exactly 0)")
    if abs(E_offset_neutral) > 1e-9:
        print("  ERROR: neutral offset is non-zero — carrier_type_id mismatch!")
    else:
        print("  OK: neutral offset is zero as required.")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "phase": "D",
        "epoch": 0,
        "trainable_state": new_state,
        "elements": ["Ag"],
        "offset_meta": {
            "eps_injected_electron": eps_e,
            "eps_injected_hole":     eps_h,
            "EA_before": EA_base,
            "IP_before": IP_base,
            "EA_after":  EA_check,
            "IP_after":  IP_check,
            "EA_target": EA_TARGET,
            "IP_target": IP_TARGET,
            "source_checkpoint": str(ckpt_path),
        },
    }, out_path)
    print(f"\nCheckpoint saved → {out_path}")
    return new_state


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseA_locked.pt",
                    help="Phase A locked checkpoint to load (default: ag2_phaseA_locked.pt)")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--relax-steps", type=int, default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--device",      type=str,   default="auto")
    ap.add_argument("--analytic-solve", action="store_true",
                    help="Run the analytic solve (currently the only mode)")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_analytic_solve(
        ckpt_path   = args.checkpoint,
        out_path    = args.output,
        device      = device,
        relax_steps = args.relax_steps,
        lr_relax    = args.lr_relax,
    )


if __name__ == "__main__":
    main()
