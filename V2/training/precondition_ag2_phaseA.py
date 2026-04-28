#!/usr/bin/env python3
"""Analytic preconditioning for Ag2 Phase A parameters.

Scans a grid of Phase A parameters without gradient training to find a
starting point where EA and IP are in the physically correct range.

Quick scan: evaluate_ag2_physics with --relax-quick steps per candidate.
Top N candidates re-evaluated with --relax-full steps.
Best candidate saved as checkpoint only if it improves over the
fresh-model baseline score by >= 50%.

Hard-rejection criteria (candidate immediately discarded):
  - nonfinite EA or IP
  - EA < -2000 kcal/mol
  - IP > +3000 kcal/mol
  - Ag2⁻ |ΔQ_eff| > 0.3
  - min mobile carrier distance to any nucleus < 0.04 Å

Usage:
    cd V2/
    python training/precondition_ag2_phaseA.py
    python training/precondition_ag2_phaseA.py --top 20 --relax-full 60
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device
from aurora_parameter_groups import trainable_state_dict
from datasets.ag_dataset_loader import build_ag2_phaseA_records
from train_ag2_sanity import (
    build_ag2,
    evaluate_ag2_physics,
    make_sanity_groups,
)

# ── Grid (3000 combinations, focused on feasible region) ─────────────────────
# Probe with relax_steps=20 identified gee_mult∈[0.25,8], gne_mult∈[0.5,8],
# wa_mult∈[0.05,0.3], ws_inj∈[0.05,0.25] as the in-window region.
# Best probe point: gee=4, gne=4, wa=0.10, ws_inj=0.10 → EA=+16, IP=+176.

WS_INJECTED_VALUES = [0.05, 0.10, 0.15, 0.20, 0.25]          # 5
WS_MOBILE_VALUES   = [0.05, 0.10, 0.15, 0.20]                 # 4
GAMMA_NE_MULTS     = [0.5, 1.0, 2.0, 4.0, 8.0]               # 5
GAMMA_EE_MULTS     = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]         # 6
WALL_A_MULTS       = [0.05, 0.10, 0.20, 0.30, 1.0]           # 5

# ── Acceptance window ─────────────────────────────────────────────────────────

EA_LO, EA_HI = -500.0,  +200.0    # kcal/mol
IP_LO, IP_HI =  +50.0, +1000.0   # kcal/mol

# Hard-rejection thresholds
HARD_EA_LO = -2000.0   # kcal/mol
HARD_IP_HI = +3000.0   # kcal/mol
HARD_QASYM =  0.3      # Ag2⁻ |ΔQ_eff|
HARD_RMIN  =  0.04     # Å — min mobile carrier–nucleus distance

# DFT targets (McKee 2017)
EA_TARGET = 24.46    # kcal/mol
IP_TARGET = 179.65   # kcal/mol

PHASE    = "A"
CKPT_OUT = ROOT / "results" / "sanity" / "ag2_phaseA_preconditioned.pt"
CSV_OUT  = ROOT / "results" / "sanity" / "ag2_precondition_scan.csv"

IMPROVE_THRESH = 0.50   # minimum fractional improvement over baseline to save checkpoint


# ── Utility ───────────────────────────────────────────────────────────────────

def inv_softplus(y: float) -> float:
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def inv_softplus_vec(y_tensor: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [inv_softplus(float(v)) for v in y_tensor.reshape(-1)],
        dtype=y_tensor.dtype,
    ).reshape(y_tensor.shape)


def get_default_state(device) -> dict:
    """Return a state dict that includes both Phase A and Phase B parameters.

    gamma_ee is a Phase B parameter but we scan it here to find a physically
    reasonable starting value. Using 'AB' groups ensures it is included in the
    state dict and will be loaded by compatible_load_trainable_state even when
    Phase A evaluation keeps it frozen (requires_grad=False).
    """
    import numpy as np
    recs = build_ag2_phaseA_records()
    c = recs[0]["coords"]
    r = float(np.linalg.norm(
        torch.tensor(c[1], dtype=torch.float32)
        - torch.tensor(c[0], dtype=torch.float32)
    ))
    m, _ = build_ag2(r, 0, device)
    make_sanity_groups(m, "AB")   # include gamma_ee in state dict
    return trainable_state_dict(m)


def make_candidate_state(
    default_state: dict,
    ws_inj: float,
    ws_mob: float,
    gne_mult: float,
    gee_mult: float,
    wa_mult: float,
) -> dict:
    state = {k: v.clone() for k, v in default_state.items()}

    if "coulomb.raw_ws_injected" in state:
        state["coulomb.raw_ws_injected"] = torch.tensor(
            inv_softplus(ws_inj), dtype=state["coulomb.raw_ws_injected"].dtype
        )
    if "coulomb.raw_ws_mobile" in state:
        state["coulomb.raw_ws_mobile"] = torch.tensor(
            inv_softplus(ws_mob), dtype=state["coulomb.raw_ws_mobile"].dtype
        )

    if "coulomb.raw_gamma_ne" in state:
        raw = state["coulomb.raw_gamma_ne"]
        phys = F.softplus(raw.float()).item()
        state["coulomb.raw_gamma_ne"] = torch.tensor(
            inv_softplus(phys * gne_mult), dtype=raw.dtype
        )
    if "coulomb.raw_gamma_ee" in state:
        raw = state["coulomb.raw_gamma_ee"]
        phys = F.softplus(raw.float()).item()
        state["coulomb.raw_gamma_ee"] = torch.tensor(
            inv_softplus(phys * gee_mult), dtype=raw.dtype
        )

    if "coulomb.raw_wall_A" in state:
        raw = state["coulomb.raw_wall_A"]
        phys = F.softplus(raw.float())
        state["coulomb.raw_wall_A"] = inv_softplus_vec(phys * wa_mult).to(raw.dtype)

    return state


def score(ea: float, ip: float) -> float:
    """Lower is better. In-window candidates get score < 1e5."""
    if not (math.isfinite(ea) and math.isfinite(ip)):
        return 3e6
    ea_pen = max(0.0, EA_LO - ea) + max(0.0, ea - EA_HI)
    ip_pen = max(0.0, IP_LO - ip) + max(0.0, ip - IP_HI)
    if ea_pen == 0.0 and ip_pen == 0.0:
        return abs(ea - EA_TARGET) + 0.2 * abs(ip - IP_TARGET)
    return 1e6 + ea_pen + ip_pen


def hard_rejected(ea: float, ip: float, q_asym: float, min_rne: float) -> str | None:
    """Return a rejection reason string, or None if the candidate is acceptable."""
    if not (math.isfinite(ea) and math.isfinite(ip)):
        return "nonfinite EA/IP"
    if ea < HARD_EA_LO:
        return f"EA={ea:.0f}<{HARD_EA_LO}"
    if ip > HARD_IP_HI:
        return f"IP={ip:.0f}>{HARD_IP_HI}"
    if math.isfinite(q_asym) and q_asym > HARD_QASYM:
        return f"|ΔQ|={q_asym:.3f}>{HARD_QASYM}"
    if math.isfinite(min_rne) and min_rne < HARD_RMIN:
        return f"min_rNe={min_rne:.4f}<{HARD_RMIN}"
    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relax-quick", type=int, default=5,
                        help="Relax steps for the grid scan (fast)")
    parser.add_argument("--relax-full",  type=int, default=60,
                        help="Relax steps for final re-evaluation of top candidates")
    parser.add_argument("--top",         type=int, default=20,
                        help="Number of top candidates to re-evaluate with full relaxation")
    parser.add_argument("--device",      default="auto")
    args = parser.parse_args()

    device = default_device(args.device)
    records = build_ag2_phaseA_records()

    default_state = get_default_state(device)

    # Print default physical values for reference
    gne_def = float(F.softplus(default_state["coulomb.raw_gamma_ne"].float()))
    gee_def = float(F.softplus(default_state["coulomb.raw_gamma_ee"].float()))
    wa_def  = float(F.softplus(default_state["coulomb.raw_wall_A"].float()).mean())
    print(f"Default gamma_ne  = {gne_def:.4f} Å³")
    print(f"Default gamma_ee  = {gee_def:.4f} Å³")
    print(f"Default wall_A    = {wa_def:.1f} (mean)")
    print(f"Default ws_inj    = {float(F.softplus(default_state['coulomb.raw_ws_injected'].float())):.4f}")
    print(f"Default ws_mob    = {float(F.softplus(default_state['coulomb.raw_ws_mobile'].float())):.4f}")

    # Baseline: fresh model (no modifications)
    print(f"\nEvaluating fresh model (baseline)...")
    phys_base = evaluate_ag2_physics(
        default_state, PHASE, device, records,
        relax_steps=args.relax_quick, lr_relax=5e-3,
    )
    ea_base     = phys_base["EA"]
    ip_base     = phys_base["IP"]
    score_base  = score(ea_base, ip_base)
    print(f"  EA = {ea_base:+.1f}  IP = {ip_base:+.1f} kcal/mol")
    print(f"  baseline score = {score_base:.4g}")
    print(f"  targets: EA = {EA_TARGET:+.2f}  IP = {IP_TARGET:+.2f}")
    print(f"  hard-rejection threshold: 50% improvement over {score_base:.4g} required to save\n")

    # Build grid
    grid = list(itertools.product(
        WS_INJECTED_VALUES,
        WS_MOBILE_VALUES,
        GAMMA_NE_MULTS,
        GAMMA_EE_MULTS,
        WALL_A_MULTS,
    ))
    n_total = len(grid)
    print(f"Scanning {n_total} combinations ({args.relax_quick} relax steps each)...")
    print(f"  ws_inj   = {WS_INJECTED_VALUES}")
    print(f"  ws_mob   = {WS_MOBILE_VALUES}")
    print(f"  gne_mult = {GAMMA_NE_MULTS}")
    print(f"  gee_mult = {GAMMA_EE_MULTS}")
    print(f"  wa_mult  = {WALL_A_MULTS}")
    print()

    results        = []
    t0             = time.time()
    n_in_window    = 0
    n_hard_rej     = 0

    for i, (ws_inj, ws_mob, gne_m, gee_m, wa_m) in enumerate(grid):
        state = make_candidate_state(default_state, ws_inj, ws_mob, gne_m, gee_m, wa_m)
        try:
            phys    = evaluate_ag2_physics(state, PHASE, device, records,
                                           relax_steps=args.relax_quick, lr_relax=5e-3)
            ea      = phys["EA"]
            ip      = phys["IP"]
            q_asym  = phys.get("Q_eff_asym_anion", float("nan"))
            min_rne = phys.get("min_r_Ne_mobile_anion", float("nan"))
            rej     = hard_rejected(ea, ip, q_asym, min_rne)
            if rej is not None:
                n_hard_rej += 1
                sc = 2e6
            else:
                sc = score(ea, ip)
                if sc < 1e5:
                    n_in_window += 1
        except Exception as exc:
            ea = ip = q_asym = min_rne = float("nan")
            sc  = 2e6
            rej = f"exception: {exc}"
            n_hard_rej += 1

        results.append({
            "ws_inj": ws_inj, "ws_mob": ws_mob,
            "gne_mult": gne_m, "gee_mult": gee_m, "wa_mult": wa_m,
            "EA": ea, "IP": ip, "score": sc,
            "Q_eff_asym": q_asym, "min_rne": min_rne,
            "rejected": rej,
            "state": state,
        })

        if (i + 1) % 50 == 0 or (i + 1) == n_total:
            elapsed = time.time() - t0
            eta     = elapsed / (i + 1) * (n_total - i - 1)
            print(f"  [{i+1:4d}/{n_total}]  in-window: {n_in_window:3d}  "
                  f"hard-rejected: {n_hard_rej:4d}  "
                  f"elapsed: {elapsed:.0f}s  ETA: {eta:.0f}s")

    print(f"\nScan complete in {time.time()-t0:.1f}s.")
    print(f"  {n_in_window}/{n_total} in acceptance window")
    print(f"  {n_hard_rej}/{n_total} hard-rejected (excluded from ranking)")

    # Sort by score (hard-rejected have score=2e6, float to bottom automatically)
    results.sort(key=lambda r: r["score"])

    # Valid (non-hard-rejected) candidates only
    valid = [r for r in results if r["rejected"] is None]

    # Save top 50 valid candidates to CSV
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = ["rank", "ws_inj", "ws_mob", "gne_mult", "gee_mult", "wa_mult",
                  "EA", "IP", "score", "Q_eff_asym", "min_rne", "in_window"]
    with open(CSV_OUT, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for rank, r in enumerate(valid[:50]):
            writer.writerow({
                "rank":      rank + 1,
                "ws_inj":   r["ws_inj"],  "ws_mob":   r["ws_mob"],
                "gne_mult": r["gne_mult"],"gee_mult": r["gee_mult"], "wa_mult": r["wa_mult"],
                "EA":       f"{r['EA']:+.2f}",  "IP": f"{r['IP']:+.2f}",
                "score":    f"{r['score']:.4g}",
                "Q_eff_asym": f"{r['Q_eff_asym']:.3f}",
                "min_rne":    f"{r['min_rne']:.4f}",
                "in_window":  1 if r["score"] < 1e5 else 0,
            })
    print(f"\nTop {min(50, len(valid))} valid candidates saved → {CSV_OUT}")

    # Print top N table
    n_print = min(args.top, len(valid))
    if n_print == 0:
        print("\nNo valid candidates passed hard-rejection. Grid was too narrow.")
        print("Consider widening GAMMA_EE_MULTS or WALL_A_MULTS and re-running.")
        return

    print(f"\n{'#':>4}  {'ws_inj':>7}  {'ws_mob':>7}  {'gne_m':>6}  "
          f"{'gee_m':>6}  {'wa_m':>6}  {'EA':>10}  {'IP':>10}  "
          f"{'|ΔQ|':>6}  {'minRne':>7}  {'score':>12}")
    print("  " + "-" * 90)
    for rank, r in enumerate(valid[:n_print]):
        flag = "✓" if r["score"] < 1e5 else " "
        print(f"{flag}{rank+1:3d}  {r['ws_inj']:7.3f}  {r['ws_mob']:7.3f}  "
              f"{r['gne_mult']:6.2f}  {r['gee_mult']:6.2f}  {r['wa_mult']:6.2f}  "
              f"{r['EA']:+10.2f}  {r['IP']:+10.2f}  "
              f"{r['Q_eff_asym']:6.3f}  {r['min_rne']:7.4f}  {r['score']:12.4g}")

    # Re-evaluate top N with full relaxation + breakdown diagnostics
    n_full = min(args.top, len(valid))
    print(f"\nRe-evaluating top {n_full} with {args.relax_full} relax steps + anion breakdown...")
    hdr = (f"  {'#':>4}  {'EA':>10}  {'IP':>10}  "
           f"{'E_Ne_an':>10}  {'E_ee_an':>10}  "
           f"{'E_w_inj':>9}  {'E_w_mob':>9}  {'E_w_d':>9}  {'score':>10}")
    print(hdr)
    print("  " + "-" * len(hdr))

    best_score = float("inf")
    best_state = None
    best_meta  = None

    for rank, r in enumerate(valid[:n_full]):
        try:
            phys_f  = evaluate_ag2_physics(
                r["state"], PHASE, device, records,
                relax_steps=args.relax_full, lr_relax=5e-3,
            )
            ea_f    = phys_f["EA"]
            ip_f    = phys_f["IP"]
            q_f     = phys_f.get("Q_eff_asym_anion",      float("nan"))
            rne_f   = phys_f.get("min_r_Ne_mobile_anion", float("nan"))
            rej_f   = hard_rejected(ea_f, ip_f, q_f, rne_f)
            sc_f    = 2e6 if rej_f else score(ea_f, ip_f)
            bd_an   = phys_f["breakdowns"].get(-1, {})
            E_Ne    = bd_an.get("E_Ne",            float("nan"))
            E_ee    = bd_an.get("E_ee",            float("nan"))
            E_wi    = bd_an.get("E_wall_injected", float("nan"))
            E_wm    = bd_an.get("E_wall_mobile",   float("nan"))
            E_wd    = bd_an.get("E_wall_d",        float("nan"))
        except Exception as exc:
            ea_f = ip_f = float("nan")
            sc_f = 2e6
            E_Ne = E_ee = E_wi = E_wm = E_wd = float("nan")
            rej_f = f"exception: {exc}"

        flag    = "✓" if sc_f < 1e5 else " "
        rej_str = f"  [{rej_f}]" if rej_f else ""
        print(f"  {flag}{rank+1:3d}  {ea_f:+10.2f}  {ip_f:+10.2f}  "
              f"{E_Ne:+10.1f}  {E_ee:+10.1f}  "
              f"{E_wi:+9.1f}  {E_wm:+9.1f}  {E_wd:+9.1f}  "
              f"{sc_f:10.4g}{rej_str}")

        if sc_f < best_score:
            best_score = sc_f
            best_state = r["state"]
            best_meta  = {k: v for k, v in r.items() if k != "state"}
            best_meta.update({
                "EA_full": ea_f, "IP_full": ip_f, "score_full": sc_f,
                "E_Ne_anion":            E_Ne,
                "E_ee_anion":            E_ee,
                "E_wall_injected_anion": E_wi,
                "E_wall_mobile_anion":   E_wm,
                "E_wall_d_anion":        E_wd,
            })

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Baseline score = {score_base:.4g}  (EA={ea_base:+.1f}, IP={ip_base:+.1f})")
    print(f"Best score     = {best_score:.4g}")

    if best_state is None:
        print("No candidate survived full re-evaluation. Nothing saved.")
        return

    improvement = (score_base - best_score) / (score_base + 1e-12)
    print(f"Improvement    = {100*improvement:.1f}%  (threshold = 50%)")

    print(f"\nBest candidate parameters:")
    for k, v in best_meta.items():
        print(f"  {k}: {v}")

    if improvement < IMPROVE_THRESH:
        print(f"\nImprovement {100*improvement:.1f}% < {100*IMPROVE_THRESH:.0f}% — checkpoint NOT saved.")
        print("The grid does not contain a substantially better starting point.")
        print("Consider widening GAMMA_EE_MULTS (e.g. up to 64×) or adding smaller WALL_A_MULTS.")
        return

    # Save
    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "phase":             PHASE,
        "epoch":             -1,
        "trainable_state":   best_state,
        "elements":          ["Ag"],
        "precondition_meta": best_meta,
    }, CKPT_OUT)
    print(f"\nCheckpoint saved → {CKPT_OUT}")
    print(f"\nNext step:")
    print(f"  python training/train_ag2_sanity.py \\")
    print(f"    --dataset-source extracted_si \\")
    print(f"    --phase A --epochs 200 \\")
    print(f"    --checkpoint results/sanity/ag2_phaseA_preconditioned.pt")


if __name__ == "__main__":
    main()
