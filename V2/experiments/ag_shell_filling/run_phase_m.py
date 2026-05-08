"""Phase M — Residual-composition model: C4+(frozen) + boundary + Ne=8 magic.

Architecture
------------
    EA_total(N) = EA_AURORA(N)
                + EA_C4plus_shift(N)      [frozen Phase J, Ag2-6 only]
                + EA_boundary(N)          [+35.71 for N>6, else 0]
                + ΔEA_magic(N)            [Ne=8 Gaussian, fitted]

    IP_total(N) = IP_AURORA(N)
                + IP_C4plus_shift(N)      [frozen Phase J, Ag2-6 only]
                + ΔIP_magic(N)            [Ne=8 Gaussian, same A8/sigma8]

Note: boundary correction is EA/anion-specific only.
      IP for Ag7-10 is reported but not targeted by boundary.

Layers
------
  1. C4+ (frozen): fixes Ag2-6 even/odd Ne oscillation  →  EA MAE ≈ 1.85
  2. Boundary:     fixes AURORA N>6 extrapolation error  →  flat +35.71 EA
  3. MagicNe8:     fixes Ag7/Ag8 asymmetry via Ne=8 shell

Fitting
-------
    Fit A8 and sigma8 to minimize MAE_EA over Ag2-10 residuals
    after layers 1+2 (dominated by Ag7-10 Δ = [+2.95, -13.57, +5.82, +4.80]).

Produces
--------
    results/phase_m_checkpoint.pt
    results/phase_m_metrics.json
    docs/PHASE_M_RESIDUAL_COMPOSITION.md

Usage
-----
    cd V2
    python experiments/ag_shell_filling/run_phase_m.py [--n-epochs N] [--lr LR]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

ROOT       = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS    = SCRIPT_DIR / "results"
DOCS       = ROOT / "docs"
RESULTS.mkdir(exist_ok=True)

for p in (str(SCRIPT_DIR), str(ROOT / "src"), str(ROOT / "training"), str(ROOT / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aurora_magic_ne8 import MagicNe8

# ─────────────────────────────────────────────────────────────────────────────
# Frozen baselines
# ─────────────────────────────────────────────────────────────────────────────

# Pure AURORA (Phase A-MC, no corrections)
EA_AURORA = {
    2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83,
    7: 12.26, 8: 13.50, 9: 14.69, 10: 13.53,
}
IP_AURORA = {
    2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67,
    7: 188.76, 8: 126.85, 9: 154.92, 10: 114.61,
}

# Phase J C4+ per-cluster predictions (from results/phase_j_metrics.json J3_c4plus)
# These are the TOTAL EA/IP predictions from the best Phase J model.
EA_C4_PRED = {2: 24.470, 3: 46.089, 4: 39.650, 5: 50.512, 6: 31.791}
IP_C4_PRED = {2: 179.652, 3: 163.380, 4: 166.045, 5: 138.010, 6: 152.526}

# C4+ additive shifts over AURORA (precomputed for the output table)
EA_C4_SHIFT = {n: EA_C4_PRED[n] - EA_AURORA[n] for n in EA_C4_PRED}
IP_C4_SHIFT = {n: IP_C4_PRED[n] - IP_AURORA[n] for n in IP_C4_PRED}

# Layer 2 — boundary: empirical AURORA N>6 extrapolation correction (EA only)
BOUNDARY_DELTA_EA = 35.71  # kcal/mol; mean of Ag7-10 EA residuals over AURORA

ALL_N   = list(range(2, 11))
TRAIN_N = [2, 3, 4, 5, 6]
XFER_N  = [7, 8, 9, 10]

def _sep(w=80): print("─" * w)
def _hdr(s):    print("\n" + "=" * 80 + f"\n  {s}\n" + "=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# Reference loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_refs() -> Dict[int, Dict]:
    try:
        from ag_clusters_dft import ea_kcal, ip_kcal
        return {n: {"EA": ea_kcal(n), "IP": ip_kcal(n)} for n in ALL_N}
    except Exception as e:
        raise RuntimeError(f"Cannot load DFT references: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Layer-by-layer baseline
# ─────────────────────────────────────────────────────────────────────────────

def baseline_after_layers12(n: int) -> Tuple[float, float]:
    """EA and IP after AURORA + C4+ (Ag2-6) + boundary (N>6 EA only)."""
    c4_ea = EA_C4_SHIFT.get(n, 0.0)
    c4_ip = IP_C4_SHIFT.get(n, 0.0)
    bnd   = BOUNDARY_DELTA_EA if n > 6 else 0.0
    ea = EA_AURORA[n] + c4_ea + bnd
    ip = IP_AURORA[n] + c4_ip
    return ea, ip


# ─────────────────────────────────────────────────────────────────────────────
# Fitting
# ─────────────────────────────────────────────────────────────────────────────

def fit(
    n_epochs: int = 5000,
    lr: float = 2e-2,
    lambda_reg: float = 1e-3,
    seed: int = 42,
) -> Tuple[MagicNe8, Dict]:
    """Fit MagicNe8 (A8, sigma8) to EA residuals after C4+ + boundary."""
    torch.manual_seed(seed)
    refs = _load_refs()

    # Residuals after layers 1+2
    ea_resid = {}
    ip_resid = {}
    for n in ALL_N:
        ea_base, ip_base = baseline_after_layers12(n)
        ea_resid[n] = refs[n]["EA"] - ea_base
        ip_resid[n] = refs[n]["IP"] - ip_base

    _hdr("Phase M: MagicNe8 fit to residuals after C4+ + boundary")
    print("  Residuals after AURORA + C4+(Ag2-6 frozen) + boundary(N>6 EA):")
    print(f"  {'N':>4}  {'EA_base':>9}  {'IP_base':>9}  "
          f"{'EA_resid':>9}  {'IP_resid':>9}  {'Ne_n':>5}  {'Ne_a':>5}  {'Ne_c':>5}")
    _sep()
    for n in ALL_N:
        ea_b, ip_b = baseline_after_layers12(n)
        marker = "***" if n > 6 else "   "
        print(f"  {n:>4}  {ea_b:>9.2f}  {ip_b:>9.2f}  "
              f"{ea_resid[n]:>+9.2f}  {ip_resid[n]:>+9.2f}  "
              f"{n:>5}  {n+1:>5}  {n-1:>5}  {marker}")

    # Initialise MagicNe8
    magic = MagicNe8(A8_init=15.0, sigma8_init=1.0)
    params = list(magic.parameters())
    opt = optim.Adam(params, lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in magic.state_dict().items()}

    print(f"\n  Fitting 2 parameters for {n_epochs} epochs "
          f"(primary targets: Ag7-10 EA residuals = [+2.95, -13.57, +5.82, +4.80]) ...")

    for epoch in range(n_epochs + 1):
        opt.zero_grad()

        ea_terms = []
        for n in ALL_N:
            dea = magic.delta_ea(n)
            target = torch.tensor(ea_resid[n])
            ea_terms.append(torch.abs(dea - target))

        mae_ea = torch.stack(ea_terms).mean()
        l_reg  = lambda_reg * magic.A8 ** 2

        loss = mae_ea + l_reg
        loss.backward()
        opt.step()
        sched.step()

        # Prevent very large sigma from destroying the magic-number localisation
        with torch.no_grad():
            magic.log_sigma8.clamp_(max=math.log(3.0))

        if float(loss.detach()) < best_loss:
            best_loss  = float(loss.detach())
            best_state = {k: v.clone() for k, v in magic.state_dict().items()}

        if epoch % 1000 == 0:
            print(f"  epoch {epoch:5d}  loss={float(loss.detach()):.4f}  "
                  f"MAE_EA={float(mae_ea.detach()):.3f}  "
                  f"A8={float(magic.A8.detach()):.3f}  "
                  f"sigma8={float(magic.sigma8.detach()):.3f}")

    magic.load_state_dict(best_state)
    print(f"\n  Best loss: {best_loss:.4f}")
    print(magic.param_summary())

    # ── Evaluate full model ──
    with torch.no_grad():
        ea_pred, ip_pred = {}, {}
        for n in ALL_N:
            ea_base, ip_base = baseline_after_layers12(n)
            ea_pred[n] = ea_base + float(magic.delta_ea(n))
            ip_pred[n] = ip_base + float(magic.delta_ip(n))

    # MAE by domain
    mae_ea_tr = sum(abs(ea_pred[n] - refs[n]["EA"]) for n in TRAIN_N) / len(TRAIN_N)
    mae_ip_tr = sum(abs(ip_pred[n] - refs[n]["IP"]) for n in TRAIN_N) / len(TRAIN_N)
    mae_ea_xf = sum(abs(ea_pred[n] - refs[n]["EA"]) for n in XFER_N)  / len(XFER_N)
    mae_ip_xf = sum(abs(ip_pred[n] - refs[n]["IP"]) for n in XFER_N)  / len(XFER_N)

    print(f"  EA MAE (Ag2-6):  {mae_ea_tr:.3f} kcal/mol   (Phase J baseline: 1.85)")
    print(f"  IP MAE (Ag2-6):  {mae_ip_tr:.3f} kcal/mol   (Phase J baseline: 4.04)")
    print(f"  EA MAE (Ag7-10): {mae_ea_xf:.3f} kcal/mol   (Phase K baseline: 6.79)")
    print(f"  IP MAE (Ag7-10): {mae_ip_xf:.3f} kcal/mol   (not targeted by boundary)")

    # ── Ne=8 scan ──
    print(f"\n  Ne=8 MagicNe8 correction scan:")
    print(magic.ne_scan(list(range(1, 13))))

    # ── Full decomposition table ──
    _hdr("Phase M — Full decomposition table")
    hdr_ea = (f"  {'N':>4}  {'EA_ref':>8}  {'EA_AURORA':>10}  {'C4+_EA':>8}  "
              f"{'Bnd_EA':>8}  {'Mag_EA':>8}  {'EA_pred':>8}  {'EA_err':>8}")
    hdr_ip = (f"        {'IP_ref':>8}  {'IP_AURORA':>10}  {'C4+_IP':>8}  "
              f"{'Bnd_IP':>8}  {'Mag_IP':>8}  {'IP_pred':>8}  {'IP_err':>8}")
    print(hdr_ea)
    print(hdr_ip)
    _sep()

    with torch.no_grad():
        per_cluster = {}
        for n in ALL_N:
            c4_ea  = EA_C4_SHIFT.get(n, 0.0)
            c4_ip  = IP_C4_SHIFT.get(n, 0.0)
            bnd_ea = BOUNDARY_DELTA_EA if n > 6 else 0.0
            bnd_ip = 0.0
            mag_ea = float(magic.delta_ea(n))
            mag_ip = float(magic.delta_ip(n))
            ea_r   = refs[n]["EA"]
            ip_r   = refs[n]["IP"]
            ea_p   = EA_AURORA[n] + c4_ea + bnd_ea + mag_ea
            ip_p   = IP_AURORA[n] + c4_ip + bnd_ip + mag_ip

            # Magic state energies
            e_mag_n = float(magic.energy(n,  0))
            e_mag_a = float(magic.energy(n, -1))
            e_mag_c = float(magic.energy(n, +1))
            ne_n, ne_a, ne_c = n, n + 1, n - 1
            magic_in_ne8 = (
                ("neutral" if ne_n == 8 else "") +
                (" anion"  if ne_a == 8 else "") +
                (" cation" if ne_c == 8 else "") or "—"
            ).strip()

            marker = "***" if n > 6 else "   "
            print(f"  {n:>4}  {ea_r:>8.2f}  {EA_AURORA[n]:>10.2f}  {c4_ea:>+8.2f}  "
                  f"{bnd_ea:>+8.2f}  {mag_ea:>+8.3f}  {ea_p:>8.2f}  {ea_p-ea_r:>+8.2f}  {marker}")
            print(f"        {ip_r:>8.2f}  {IP_AURORA[n]:>10.2f}  {c4_ip:>+8.2f}  "
                  f"{bnd_ip:>+8.2f}  {mag_ip:>+8.3f}  {ip_p:>8.2f}  {ip_p-ip_r:>+8.2f}")

            per_cluster[str(n)] = {
                "EA_ref": ea_r,  "IP_ref": ip_r,
                "EA_AURORA": EA_AURORA[n], "IP_AURORA": IP_AURORA[n],
                "EA_C4plus_shift": c4_ea,  "IP_C4plus_shift": c4_ip,
                "EA_boundary_shift": bnd_ea, "IP_boundary_shift": bnd_ip,
                "EA_magic_shift": mag_ea,  "IP_magic_shift": mag_ip,
                "EA_total": ea_p, "IP_total": ip_p,
                "EA_error": ea_p - ea_r, "IP_error": ip_p - ip_r,
                "E_magic_neutral": e_mag_n,
                "E_magic_anion":   e_mag_a,
                "E_magic_cation":  e_mag_c,
                "Ne_neutral": ne_n, "Ne_anion": ne_a, "Ne_cation": ne_c,
                "Ne8_appears_in": magic_in_ne8,
            }

    # ── Ne=8 column ──
    _sep()
    print(f"\n  Ne=8 magic-number state energies:")
    print(f"  {'N':>4}  {'Ne_n':>5}  {'Ne_a':>5}  {'Ne_c':>5}  "
          f"{'E_mag(0)':>10}  {'E_mag(-1)':>10}  {'E_mag(+1)':>10}  "
          f"{'ΔEA_mag':>9}  {'ΔIP_mag':>9}  {'Ne=8 in'}  ")
    _sep()
    for n in ALL_N:
        d = per_cluster[str(n)]
        print(f"  {n:>4}  {n:>5}  {n+1:>5}  {n-1:>5}  "
              f"{d['E_magic_neutral']:>+10.3f}  {d['E_magic_anion']:>+10.3f}  "
              f"{d['E_magic_cation']:>+10.3f}  {d['EA_magic_shift']:>+9.3f}  "
              f"{d['IP_magic_shift']:>+9.3f}  {d['Ne8_appears_in']}")

    # ── Build metrics dict ──
    metrics = {
        "architecture": {
            "Layer1_C4plus": "frozen Phase J (Ag2-6)",
            "Layer2_boundary": f"+{BOUNDARY_DELTA_EA} kcal/mol EA for N>6",
            "Layer3_magic": "MagicNe8 Ne=8 Gaussian (fitted)",
        },
        "fit": {
            "EA_MAE_train": mae_ea_tr,
            "IP_MAE_train": mae_ip_tr,
            "EA_MAE_xfer":  mae_ea_xf,
            "IP_MAE_xfer":  mae_ip_xf,
            "n_epochs": n_epochs,
        },
        "phase_comparison": {
            "Baseline_AURORA":  {"EA_MAE_tr": 13.46, "EA_MAE_xf": 35.71},
            "Phase_J_C4plus":   {"EA_MAE_tr": 1.85,  "EA_MAE_xf": 35.71},
            "Phase_K_threshold":{"EA_MAE_tr": 1.84,  "EA_MAE_xf":  6.79},
            "Phase_M_this":     {"EA_MAE_tr": mae_ea_tr, "EA_MAE_xf": mae_ea_xf},
        },
        "magic_params": {
            "A8":     float(magic.A8.detach()),
            "sigma8": float(magic.sigma8.detach()),
        },
        "per_cluster": per_cluster,
    }

    # ── Save checkpoint ──
    ckpt_path = RESULTS / "phase_m_checkpoint.pt"
    torch.save({"magic_state": magic.state_dict()}, ckpt_path)
    print(f"\n  Checkpoint: {ckpt_path}")

    # ── Save metrics JSON ──
    json_path = RESULTS / "phase_m_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics:    {json_path}")

    return magic, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Documentation writer
# ─────────────────────────────────────────────────────────────────────────────

def write_doc(metrics: Dict) -> None:
    mp   = metrics["magic_params"]
    fit  = metrics["fit"]
    comp = metrics["phase_comparison"]
    pc   = metrics["per_cluster"]

    lines = [
        "# Phase M — Residual-Composition Model for Ag₂–Ag₁₀",
        "",
        "> **This is a calibrated residual model, not yet a general force field.**",
        "> Each correction layer targets a specific, identified failure mode.",
        "> The layers are kept separate so each can be validated and replaced independently.",
        "",
        "## Architecture",
        "",
        "```",
        "EA_total(N) = EA_AURORA(N)",
        "           + EA_C4plus_shift(N)    ← Layer 1: frozen Phase J (Ag2-6 only)",
        "           + EA_boundary(N)        ← Layer 2: +35.71 for N>6, else 0",
        "           + ΔEA_magic(N)          ← Layer 3: Ne=8 Gaussian (fitted)",
        "",
        "IP_total(N) = IP_AURORA(N)",
        "           + IP_C4plus_shift(N)    ← Layer 1: frozen Phase J (Ag2-6 only)",
        "           + ΔIP_magic(N)          ← Layer 3: same A8/sigma8",
        "```",
        "",
        "Boundary correction is EA/anion-specific only.  IP for Ag7-10 is reported",
        "but NOT corrected by the boundary term (IP residuals are irregular and not",
        "explained by this model class).",
        "",
        "## What each layer corrects",
        "",
        "### Layer 1 — Frozen C4+ (Phase J)",
        "",
        "Corrects the **even/odd Ne parity oscillation** in Ag₂–Ag₆:",
        "- Ag₃, Ag₅ (odd Ne neutral) → anomalously high EA due to Pauli spin-pairing.",
        "- Ag₂, Ag₄, Ag₆ (even Ne neutral) → lower EA.",
        "- Residual range after AURORA: 56 kcal/mol swing from Ag₂ (−27.6) to Ag₃ (+28.9).",
        "- C4+ (11-feature linear TB shell model) reduces this to EA MAE ≈ 1.85 kcal/mol.",
        "- **Frozen**: do not retrain while adding transfer corrections.",
        "",
        "### Layer 2 — Boundary correction for N > 6",
        "",
        "Corrects the **AURORA training-domain extrapolation failure** for large clusters:",
        f"- AURORA was trained on Ag₂–Ag₆; its C4+ features extrapolate with the wrong",
        f"  baseline at N = 7–10, producing a systematic under-prediction of EA.",
        f"- Mean residual over Ag₇–Ag₁₀: **+{BOUNDARY_DELTA_EA:.2f} kcal/mol** (EA only).",
        f"- This is an **empirical, not physical** correction.",
        f"- Phase L showed that no smooth mu(Rg) = mu₀ + mu₁/Rg function can replace",
        f"  this threshold: any function providing +35 at Ag₇ (Rg ≈ 2.3 Å) must provide",
        f"  ≥ +35 at Ag₂ (Rg ≈ 1.27 Å), catastrophically over-correcting the training domain.",
        "",
        "### Layer 3 — Ne=8 MagicNe8 correction",
        "",
        "Corrects the **Ag₇/Ag₈ EA asymmetry** via the M=8 jellium closed-shell effect:",
        "- After the flat +35.71 boundary correction, Ag₇–Ag₁₀ EA residuals are:",
        "  Ag₇=+2.95, Ag₈=−13.57, Ag₉=+5.82, Ag₁₀=+4.80 kcal/mol.",
        "- The asymmetry Ag₇ (high) vs Ag₈ (low) is correctly explained by Ne=8:",
        "  - Ag₇ anion Ne=8 (magic) → ΔEA_magic > 0 (raises EA).",
        "  - Ag₈ neutral Ne=8 (magic) → ΔEA_magic < 0 (lowers EA).",
        "- The symmetric Gaussian gives equal and opposite corrections for Ag₇ and Ag₈",
        "  (best-case MAE floor for Ag₇/Ag₈ ≈ 5 kcal/mol from the 16.5 kcal/mol split).",
        "",
        "## Fitted parameters",
        "",
        f"| Parameter | Value | Meaning |",
        f"|-----------|-------|---------|",
        f"| A8        | {mp['A8']:.3f} kcal/mol | Ne=8 stabilisation amplitude |",
        f"| sigma8    | {mp['sigma8']:.3f} e     | Ne=8 shell width (electrons) |",
        "",
        "## Performance summary",
        "",
        "| Model | EA MAE Ag2-6 | EA MAE Ag7-10 |",
        "|-------|-------------|--------------|",
        f"| AURORA baseline      | 13.46  | 35.71  |",
        f"| Phase J C4+          | 1.85   | 35.71  |",
        f"| Phase K threshold    | 1.84   | 6.79   |",
        f"| Phase M (this)       | {fit['EA_MAE_train']:.2f}   | {fit['EA_MAE_xfer']:.2f}   |",
        "",
        "## Per-cluster results",
        "",
        "| N | EA_ref | EA_total | EA_err | IP_ref | IP_total | IP_err | Ne=8 in |",
        "|---|--------|----------|--------|--------|----------|--------|---------|",
    ]

    for n in ALL_N:
        d = pc[str(n)]
        lines.append(
            f"| {n} | {d['EA_ref']:.2f} | {d['EA_total']:.2f} | "
            f"{d['EA_error']:+.2f} | {d['IP_ref']:.2f} | {d['IP_total']:.2f} | "
            f"{d['IP_error']:+.2f} | {d['Ne8_appears_in']} |"
        )

    lines += [
        "",
        "## Known limitations",
        "",
        "1. **Ag₃ EA underpredicted by ~9 kcal/mol** (same as Phase J): the Ne=8 Gaussian",
        "   has negligible effect at Ne=3/4 and cannot fix the residual Phase J C4+ error.",
        "",
        "2. **IP for Ag₇–Ag₁₀ not corrected by boundary**: the IP residuals are highly",
        "   irregular (Ag₇: −52.7, Ag₈: +22.8, Ag₉: −33.1, Ag₁₀: +13.7 kcal/mol) and",
        "   do not follow any systematic size trend from this model class.",
        "",
        "3. **Boundary correction is an empirical threshold**: replacing it with a physical",
        "   model requires either DFT training data at N=7–10 or a fundamentally different",
        "   AURORA backbone that does not have this training-domain step function.",
        "",
        "4. **MagicNe8 floor at ~5 kcal/mol MAE for Ag7-10 EA**: the symmetric M=8",
        "   Gaussian gives ΔEA(Ag7) = +Δ and ΔEA(Ag8) = −Δ. The residuals after",
        "   boundary are +2.95 and −13.57, requiring Δ ≈ 8.26 from the compromise.",
        "   This leaves ≈5 kcal/mol irreducible error per cluster.",
        "",
        "## Honest label",
        "",
        "Phase M is a **Phase K + Ne=8 magic refinement**, not a new physical architecture.",
        "The three layers address three distinct failure modes of the AURORA baseline,",
        "each with a different physical character. The model should be described as:",
        "",
        "> A calibrated residual model for Ag₂–Ag₁₀ EA prediction that combines",
        "> an empirical parity correction (C4+), an empirical training-boundary offset,",
        "> and a physically motivated Ne=8 magic-number correction.",
        "",
    ]

    doc_path = DOCS / "PHASE_M_RESIDUAL_COMPOSITION.md"
    doc_path.write_text("\n".join(lines))
    print(f"  Documentation: {doc_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase M residual-composition fit")
    parser.add_argument("--n-epochs",   type=int,   default=5000)
    parser.add_argument("--lr",         type=float, default=2e-2)
    parser.add_argument("--lambda-reg", type=float, default=1e-3)
    args = parser.parse_args()

    magic, metrics = fit(
        n_epochs=args.n_epochs,
        lr=args.lr,
        lambda_reg=args.lambda_reg,
    )
    write_doc(metrics)


if __name__ == "__main__":
    main()
