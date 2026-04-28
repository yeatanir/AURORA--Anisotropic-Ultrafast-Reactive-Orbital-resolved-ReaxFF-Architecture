#!/usr/bin/env python3
"""Transfer evaluation: Ag3–Ag10 EA/IP without refitting.

Loads the Phase D (offset-fitted) checkpoint trained on Ag2, then evaluates
EA and IP for Ag3–Ag10 using the same parameters without any further fitting.
This is the falsification test for the carrier-type offset.

A parameter that generalises correctly should show the same or better EA/IP
errors on Ag3–Ag10 compared to a no-offset baseline.  If the offset term
makes things WORSE, it should be rejected.

The offset must not account for >50% of the average EA/IP magnitude for n≥6
(a cluster-size-dependent dominance check).

Output: results/sanity/ag_transfer_EAIP.csv

Usage:
    python training/evaluate_ag_transfer.py \
        --checkpoint results/sanity/ag2_phaseD_offset.pt
    python training/evaluate_ag_transfer.py --no-offset  # baseline comparison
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


def build_agn(coords: list, charge: int, device) -> tuple:
    """Build AuroraNet for an Agₙ cluster from DFT geometry.

    Mirrors build_ag2 in train_ag2_sanity.py but accepts arbitrary coordinates
    for clusters with n>2.  All atoms are Ag with Z_eff=11 in metal-explicit mode.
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
                      allow_net_charge=(charge != 0)).to(device)
    return model, R


def evaluate_agn_physics(n: int, records_by_key: dict, state: dict, device,
                          phase: str, relax_steps: int, lr_relax: float) -> dict | None:
    """Evaluate EA and IP for Agₙ using the given state dict.

    Returns None if any charge state geometry is missing in the dataset.
    """
    energies = {}
    bds = {}
    offsets = {}
    q_asyms = {}
    min_rnes = {}

    for ch in (0, -1, +1):
        key = f"Ag{n}_{'0' if ch==0 else ('plus' if ch==1 else 'minus')}"
        rec = records_by_key.get(key)
        if rec is None or rec.get("coords") is None:
            return None

        m, R = build_agn(rec["coords"], ch, device)
        make_sanity_groups(m, phase)
        compatible_load_trainable_state(m, state, old_elements=["Ag"])
        relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)

        with torch.no_grad():
            E, info = m(R)
        energies[ch] = float(E)
        bd = tensor_breakdown_to_float(info["breakdown"])
        bds[ch] = bd
        offsets[ch] = bd.get("E_carrier_offset", 0.0)

        # Charge asymmetry for anion
        if ch == -1:
            Q_eff = info["Q_eff"].detach().cpu()
            q_asyms[-1] = float((Q_eff[0] - Q_eff[-1]).abs()) if Q_eff.shape[0] >= 2 else 0.0
            x_mob = m.active.x.detach()[m.active.mobile]
            if x_mob.numel() > 0:
                r_ne = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1)
                min_r_to_nuc = r_ne.min(dim=0).values
                non_core = min_r_to_nuc > 0.1
                min_rnes[-1] = float(r_ne[:, non_core].min()) if non_core.any() else float("inf")
            else:
                min_rnes[-1] = float("inf")

    if len(energies) < 3:
        return None

    EA_pred = energies[0] - energies[-1]
    IP_pred = energies[+1] - energies[0]
    try:
        EA_ref = ea_kcal(n)
        IP_ref = ip_kcal(n)
    except KeyError:
        return None

    return {
        "n": n,
        "EA_ref": EA_ref,
        "EA_pred": EA_pred,
        "EA_error": EA_pred - EA_ref,
        "IP_ref": IP_ref,
        "IP_pred": IP_pred,
        "IP_error": IP_pred - IP_ref,
        "Q_asym_anion": q_asyms.get(-1, float("nan")),
        "min_rne_mobile": min_rnes.get(-1, float("nan")),
        "E_offset_anion":  offsets.get(-1, 0.0),
        "E_offset_cation": offsets.get(+1, 0.0),
    }


def run_transfer(
    ckpt_path: Path,
    out_csv: Path,
    device,
    phase: str = "A",
    n_min: int = 3,
    n_max: int = 10,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
    no_offset: bool = False,
):
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state: dict = ckpt["trainable_state"]

    if no_offset:
        # Zero out the offset params to compare against no-offset baseline
        state = dict(state)
        state["carrier_offset.eps_injected_electron"] = torch.tensor(0.0)
        state["carrier_offset.eps_injected_hole"]     = torch.tensor(0.0)
        print("  [no-offset baseline: eps_e=0, eps_h=0]")

    eps_e = float(state.get("carrier_offset.eps_injected_electron", torch.tensor(0.0)))
    eps_h = float(state.get("carrier_offset.eps_injected_hole",     torch.tensor(0.0)))
    print(f"  eps_injected_electron = {eps_e:+.4f} kcal/mol")
    print(f"  eps_injected_hole     = {eps_h:+.4f} kcal/mol")

    # Build lookup dict from all cluster records
    all_records = build_cluster_records(n_min=n_min, n_max=n_max)
    records_by_key = {r["group_key"]: r for r in all_records}

    rows = []
    print()
    print(f"{'n':>3}  {'EA_ref':>8}  {'EA_pred':>8}  {'EA_err':>8}  "
          f"{'IP_ref':>8}  {'IP_pred':>8}  {'IP_err':>8}  "
          f"{'E_off_an':>10}  {'E_off_cat':>10}")
    print("-" * 100)

    for n in range(n_min, n_max + 1):
        result = evaluate_agn_physics(n, records_by_key, state, device,
                                       phase, relax_steps, lr_relax)
        if result is None:
            print(f"  Ag{n}: geometry missing — skip")
            continue

        rows.append(result)
        print(f"  {n:>2}  {result['EA_ref']:>+8.2f}  {result['EA_pred']:>+8.2f}"
              f"  {result['EA_error']:>+8.2f}  "
              f"{result['IP_ref']:>+8.2f}  {result['IP_pred']:>+8.2f}"
              f"  {result['IP_error']:>+8.2f}  "
              f"{result['E_offset_anion']:>+10.3f}  {result['E_offset_cation']:>+10.3f}")

    if not rows:
        print("\nNo Ag3–Ag10 geometries available in dataset — cannot evaluate transfer.")
        return rows

    # ── Summary statistics ─────────────────────────────────────────────────────
    print()
    ea_errors = [abs(r["EA_error"]) for r in rows]
    ip_errors = [abs(r["IP_error"]) for r in rows]
    mae_ea = sum(ea_errors) / len(ea_errors)
    mae_ip = sum(ip_errors) / len(ip_errors)
    print(f"Transfer MAE: EA={mae_ea:.3f}  IP={mae_ip:.3f} kcal/mol "
          f"(Ag{rows[0]['n']}–Ag{rows[-1]['n']})")

    # Dominance check: offset should not dominate EA/IP for large clusters
    large = [r for r in rows if r["n"] >= 6]
    if large:
        avg_ea = sum(abs(r["EA_ref"]) for r in large) / len(large)
        avg_ip = sum(abs(r["IP_ref"]) for r in large) / len(large)
        if avg_ea > 0 and abs(eps_e) > 0.5 * avg_ea:
            print(f"  WARNING: |eps_e|={abs(eps_e):.2f} > 50% of avg EA ({avg_ea:.2f}) "
                  f"for Ag6–Ag{rows[-1]['n']}")
        if avg_ip > 0 and abs(eps_h) > 0.5 * avg_ip:
            print(f"  WARNING: |eps_h|={abs(eps_h):.2f} > 50% of avg IP ({avg_ip:.2f}) "
                  f"for Ag6–Ag{rows[-1]['n']}")

    # ── Pass/fail verdict ─────────────────────────────────────────────────────
    has_nan    = any(not math.isfinite(r["EA_pred"]) or not math.isfinite(r["IP_pred"]) for r in rows)
    has_collapse = any(r["min_rne_mobile"] < 0.04 for r in rows
                       if math.isfinite(r["min_rne_mobile"]))

    print()
    if has_nan:
        print("TRANSFER STATUS: FAIL — NaN in EA/IP predictions")
    elif has_collapse:
        print("TRANSFER STATUS: FAIL — carrier collapse detected")
    else:
        print("TRANSFER STATUS: PASS — no NaN, no collapse, transfer evaluated")
        print(f"  Verify: transfer MAE EA={mae_ea:.3f}  IP={mae_ip:.3f} kcal/mol")
        print("  Compare manually against no-offset baseline to confirm improvement.")

    # ── Write CSV ─────────────────────────────────────────────────────────────
    fieldnames = ["n", "EA_ref", "EA_pred", "EA_error", "IP_ref", "IP_pred", "IP_error",
                  "Q_asym_anion", "min_rne_mobile", "E_offset_anion", "E_offset_cation"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV written → {out_csv}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--csv", type=Path,
                    default=ROOT / "results" / "sanity" / "ag_transfer_EAIP.csv")
    ap.add_argument("--n-min",       type=int,   default=3)
    ap.add_argument("--n-max",       type=int,   default=10)
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--phase",       type=str,   default="A",
                    help="Phase for make_sanity_groups (default: A)")
    ap.add_argument("--device",      type=str,   default="auto")
    ap.add_argument("--no-offset",   action="store_true",
                    help="Zero out carrier_offset to evaluate no-offset baseline")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_transfer(
        ckpt_path   = args.checkpoint,
        out_csv     = args.csv,
        device      = device,
        phase       = args.phase,
        n_min       = args.n_min,
        n_max       = args.n_max,
        relax_steps = args.relax_steps,
        lr_relax    = args.lr_relax,
        no_offset   = args.no_offset,
    )


if __name__ == "__main__":
    main()
