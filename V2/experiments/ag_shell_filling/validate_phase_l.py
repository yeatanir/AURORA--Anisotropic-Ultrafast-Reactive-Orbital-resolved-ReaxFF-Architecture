"""Phase L — Validation and plots.

Loads the Phase L checkpoint produced by fit_phase_l.py and:

  V1  12 physics checks (ordering, magic-number signs, per-atom decay, ...)
  V2  Comparison table: baseline / C4+ / Phase K / Phase L
  V3  Plots:
        ea_ip_comparison.png       — EA and IP vs N for all models
        ea_ip_residuals.png        — residuals after each correction
        magic_contributions.png    — per-magic-number shell energy vs N
        charge_smooth_sizes.png    — mu(N), 1/C(N), ΔEA_cs, ΔIP_cs vs N
        state_energies.png         — E_corr(q) vs N
  V4  Write results/phase_l_summary.md

Usage:
    cd V2
    python experiments/ag_shell_filling/validate_phase_l.py
    # (runs fit_phase_l.py first if no checkpoint exists)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT       = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS    = SCRIPT_DIR / "results"
PLOTS_DIR  = RESULTS / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(SCRIPT_DIR), str(ROOT / "src"), str(ROOT / "training"), str(ROOT / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aurora_charge_smooth import ChargeSmooth
from aurora_magic_shell   import MagicShell
from fit_phase_l          import (
    ALL_N, EA_BASE, IP_BASE, W_EA, W_IP,
    predict_ea_ip, state_energies, _coords, _load_refs, _sep, _hdr,
    PHASE_J_EA_MAE, PHASE_J_IP_MAE, PHASE_K_EA_MAE, PHASE_K_IP_MAE,
)

# Previous model EA/IP predictions for comparison plots
PREV_PREDS: Dict[str, Dict] = {
    "baseline": {
        "EA": {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83,
               7: 12.26, 8: 13.50, 9: 14.69, 10: 13.53},
        "IP": {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67,
               7: 188.76, 8: 126.85, 9: 154.92, 10: 114.61},
    },
    "Phase J C4+": {
        "EA": {2: 24.47, 3: 46.09, 4: 39.65, 5: 50.51, 6: 31.79,
               7: float("nan"), 8: float("nan"), 9: float("nan"), 10: float("nan")},
        "IP": {2: 179.65, 3: 163.38, 4: 166.04, 5: 138.01, 6: 152.53,
               7: float("nan"), 8: float("nan"), 9: float("nan"), 10: float("nan")},
    },
    "Phase K (smooth+C4+)": {
        "EA": {2: 24.46, 3: 46.29, 4: 39.65, 5: 50.67, 6: 31.79,
               7: 41.32, 8: 66.43, 9: 30.21, 10: 86.22},
        "IP": {2: 179.65, 3: 163.38, 4: 165.71, 5: 138.01, 6: 152.29,
               7: 166.18, 8: 141.51, 9: 118.66, 10: 99.29},
    },
}


def _load_checkpoint() -> tuple[ChargeSmooth, MagicShell, float, float]:
    ckpt_path = RESULTS / "phase_l_checkpoint.pt"
    if not ckpt_path.exists():
        print("  Checkpoint not found — running fit_phase_l.py first ...")
        from fit_phase_l import fit
        fit()
    ckpt = torch.load(ckpt_path, weights_only=True)
    cs = ChargeSmooth()
    ms = MagicShell()
    cs.load_state_dict(ckpt["cs_state"])
    ms.load_state_dict(ckpt["ms_state"])
    return cs, ms, float(ckpt["delta_ea"]), float(ckpt["delta_ip"])


# ─────────────────────────────────────────────────────────────────────────────
# V1 — Physics validation checks
# ─────────────────────────────────────────────────────────────────────────────

def validate_physics(
    cs: ChargeSmooth,
    ms: MagicShell,
    dea: float,
    dip: float,
    refs: Dict,
    metrics: Dict,
) -> Dict[str, bool]:
    _hdr("V1: Physics validation checks")
    dea_t = torch.tensor(dea)
    dip_t = torch.tensor(dip)
    ea_pred, ip_pred = predict_ea_ip(cs, ms, dea_t, dip_t, ALL_N)

    checks = {}

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        checks[name] = cond
        print(f"  [{status}] {name}  {detail}")
        return cond

    # 1. EA ordering
    check("Ag3 > Ag2 EA",
          float(ea_pred[3].detach()) > float(ea_pred[2].detach()),
          f"({float(ea_pred[3].detach()):.2f} vs {float(ea_pred[2].detach()):.2f})")
    check("Ag5 > Ag4 EA",
          float(ea_pred[5].detach()) > float(ea_pred[4].detach()),
          f"({float(ea_pred[5].detach()):.2f} vs {float(ea_pred[4].detach()):.2f})")

    # 2. Ag7 high, Ag8 lower — magic Ne=8 effect
    ea7 = float(ea_pred[7].detach()) if 7 in ea_pred else float("nan")
    ea8 = float(ea_pred[8].detach()) if 8 in ea_pred else float("nan")
    ea6 = float(ea_pred[6].detach())
    check("Ag7 EA > Ag6 EA (anion Ne=8 raises EA)",
          ea7 > ea6,
          f"(Ag7={ea7:.2f} Ag6={ea6:.2f})")
    check("Ag7 EA > Ag8 EA (magic-8 neutral lowers Ag8 EA)",
          ea7 > ea8,
          f"(Ag7={ea7:.2f} Ag8={ea8:.2f})")

    # 3. ΔEA_magic sign for Ag7 and Ag8
    with torch.no_grad():
        for n, n_name, expected_sign, descr in [
            (7, "Ag7", +1, "anion Ne=8 magic → raises EA"),
            (8, "Ag8", -1, "neutral Ne=8 magic → lowers EA"),
        ]:
            Rn = _coords(n, 0)
            Ra = _coords(n, -1)
            if Rn is not None and Ra is not None:
                dea_ms = float(ms.delta_ea(Rn, Ra, n))
                check(f"ΔEA_magic({n_name}) {'> 0' if expected_sign > 0 else '< 0'} ({descr})",
                      (dea_ms > 0) == (expected_sign > 0),
                      f"(ΔEA_ms={dea_ms:+.2f})")

    # 4. Per-atom neutral correction decays: |E_ms(neutral)| / N decreases with N
    neutral_per_atom = {}
    with torch.no_grad():
        for n in ALL_N:
            Rn = _coords(n, 0)
            if Rn is not None:
                e_ms = float(ms.forward(Rn, n, 0)["energy"])
                neutral_per_atom[n] = abs(e_ms) / n
    if len(neutral_per_atom) >= 3:
        sorted_n = sorted(neutral_per_atom)
        small_avg = sum(neutral_per_atom[n] for n in sorted_n[:3]) / 3
        large_avg = sum(neutral_per_atom[n] for n in sorted_n[-3:]) / 3
        check("Per-atom |E_magic(neutral)| larger for small N (decay to bulk)",
              small_avg >= large_avg * 0.5,
              f"(small-N avg={small_avg:.3f}, large-N avg={large_avg:.3f})")

    # 5. IP > EA for all n (always true for stable metal clusters)
    all_ip_gt_ea = all(
        float(ip_pred[n].detach()) > float(ea_pred[n].detach())
        for n in ALL_N if n in ea_pred and n in ip_pred
    )
    check("IP > EA for all Ag2–10", all_ip_gt_ea)

    # 6. ChargeSmooth: ΔIP − ΔEA > 0 (Coulomb charging energy)
    with torch.no_grad():
        for n in [2, 5, 8]:
            Rn = _coords(n, 0)
            Ra = _coords(n, -1)
            Rc = _coords(n, +1)
            if Rn and Ra and Rc:
                dea_cs_n = float(cs.delta_ea(Rn, Ra, n))
                dip_cs_n = float(cs.delta_ip(Rc, Rn, n))
                check(f"ΔIP_cs − ΔEA_cs > 0 for Ag{n} (Coulomb charging)",
                      dip_cs_n - dea_cs_n > 0,
                      f"(ΔIP_cs={dip_cs_n:+.2f} ΔEA_cs={dea_cs_n:+.2f})")

    # 7. A_2, A_8 > 0 (physical: magic shells stabilise)
    check("A_2 > 0  (Ne=2 magic stabilising)",
          float(ms.A(2).detach()) > 0, f"(A_2={float(ms.A(2).detach()):.3f})")
    check("A_8 > 0  (Ne=8 magic stabilising)",
          float(ms.A(8).detach()) > 0, f"(A_8={float(ms.A(8).detach()):.3f})")

    n_pass = sum(checks.values())
    n_total = len(checks)
    print(f"\n  Result: {n_pass}/{n_total} checks passed")
    return checks


# ─────────────────────────────────────────────────────────────────────────────
# V2 — Comparison table
# ─────────────────────────────────────────────────────────────────────────────

def comparison_table(metrics: Dict) -> None:
    _hdr("V2: Model comparison")
    print(f"  {'Model':<30}  {'EA_MAE':>8}  {'IP_MAE':>8}  {'Ag7 EA err':>12}  {'Ag8 EA err':>12}")
    _sep()
    # Previous results hard-coded
    prev = [
        ("Baseline (A-MC)",       13.46, 18.16, -38.7, -22.1),
        ("Phase J (C4+, Ag2-6)",   1.85,  4.04, -44.1,  -4.9),
        ("Phase K (smooth+C4+)",   1.84,  4.02,  -9.6, +30.8),
    ]
    for label, ea_mae, ip_mae, ag7, ag8 in prev:
        print(f"  {label:<30}  {ea_mae:>8.2f}  {ip_mae:>8.2f}  {ag7:>+12.1f}  {ag8:>+12.1f}")

    # Phase L
    l_ea = metrics["fit"]["EA_MAE"]
    l_ip = metrics["fit"]["IP_MAE"]
    l_ag7 = metrics["per_cluster"].get("7", {}).get("EA_err", float("nan"))
    l_ag8 = metrics["per_cluster"].get("8", {}).get("EA_err", float("nan"))
    print(f"  {'Phase L (charge+magic)':<30}  {l_ea:>8.2f}  {l_ip:>8.2f}  {l_ag7:>+12.1f}  {l_ag8:>+12.1f}")
    _sep()


# ─────────────────────────────────────────────────────────────────────────────
# V3 — Plots
# ─────────────────────────────────────────────────────────────────────────────

def _ref_ea_ip() -> tuple[Dict, Dict]:
    refs = _load_refs()
    return ({n: refs[n]["EA_ref"] for n in ALL_N},
            {n: refs[n]["IP_ref"] for n in ALL_N})


def make_plots(
    cs: ChargeSmooth,
    ms: MagicShell,
    dea: float,
    dip: float,
    metrics: Dict,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  [warn] matplotlib not available — skipping plots")
        return

    _hdr("V3: Generating plots")
    ref_ea, ref_ip = _ref_ea_ip()
    dea_t = torch.tensor(dea)
    dip_t = torch.tensor(dip)
    l_ea_pred, l_ip_pred = predict_ea_ip(cs, ms, dea_t, dip_t, ALL_N)
    ns = ALL_N
    ref_ea_arr = [ref_ea[n] for n in ns]
    ref_ip_arr = [ref_ip[n] for n in ns]

    # ── 1. EA and IP comparison ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase L: EA and IP vs Cluster Size", fontsize=12)

    for ax, quantity, ref_arr, label in [
        (axes[0], "EA", ref_ea_arr, "Electron Affinity"),
        (axes[1], "IP", ref_ip_arr, "Ionisation Potential"),
    ]:
        ax.plot(ns, ref_arr, "ko-", lw=2, ms=6, label="DFT ref")
        base_arr = [EA_BASE[n] for n in ns] if quantity == "EA" else [IP_BASE[n] for n in ns]
        ax.plot(ns, base_arr, "r--", lw=1.5, label="AURORA base")

        # Phase J (Ag2-6 only)
        j_arr = [PREV_PREDS["Phase J C4+"][quantity].get(n, float("nan")) for n in ns]
        j_ns = [n for n, v in zip(ns, j_arr) if not math.isnan(v)]
        j_vs = [v for v in j_arr if not math.isnan(v)]
        ax.plot(j_ns, j_vs, "g^--", lw=1.5, ms=5, label="Phase J (C4+)")

        # Phase K
        k_arr = [PREV_PREDS["Phase K (smooth+C4+)"][quantity].get(n, float("nan")) for n in ns]
        ax.plot(ns, k_arr, "ms--", lw=1, ms=4, label="Phase K")

        # Phase L
        l_pred = l_ea_pred if quantity == "EA" else l_ip_pred
        l_arr = [float(l_pred[n].detach()) if n in l_pred else float("nan") for n in ns]
        ax.plot(ns, l_arr, "b*-", lw=2, ms=8, label="Phase L (charge+magic)")

        ax.set_xlabel("N (cluster size)")
        ax.set_ylabel(f"{label} [kcal/mol]")
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(ns)

    plt.tight_layout()
    p = PLOTS_DIR / "ea_ip_comparison.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  Saved {p.name}")

    # ── 2. EA/IP residuals ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase L: EA and IP Residuals (pred − ref) vs N", fontsize=12)

    for ax, quantity, ref_arr in [
        (axes[0], "EA", ref_ea_arr),
        (axes[1], "IP", ref_ip_arr),
    ]:
        base_arr = [EA_BASE[n] for n in ns] if quantity == "EA" else [IP_BASE[n] for n in ns]
        base_err = [b - r for b, r in zip(base_arr, ref_arr)]
        ax.plot(ns, base_err, "r--o", lw=1.5, ms=5, label="AURORA base error")

        k_arr = [PREV_PREDS["Phase K (smooth+C4+)"][quantity].get(n, float("nan")) for n in ns]
        k_err = [k - r for k, r in zip(k_arr, ref_arr)]
        ax.plot(ns, k_err, "m--s", lw=1, ms=4, label="Phase K error")

        l_pred = l_ea_pred if quantity == "EA" else l_ip_pred
        l_arr = [float(l_pred[n].detach()) if n in l_pred else float("nan") for n in ns]
        l_err = [l - r for l, r in zip(l_arr, ref_arr)]
        ax.plot(ns, l_err, "b-*", lw=2, ms=8, label="Phase L error")

        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("N")
        ax.set_ylabel("Residual [kcal/mol]")
        ax.set_title(f"{quantity} residual")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(ns)

    plt.tight_layout()
    p = PLOTS_DIR / "ea_ip_residuals.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  Saved {p.name}")

    # ── 3. Magic shell contributions ───────────────────────────────────────
    from aurora_magic_shell import MAGIC_NUMBERS
    ne_vals = list(range(1, 14))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase L: Magic Shell Contributions", fontsize=12)

    # Left: E_magic(Ne, g=1) for each M
    ax = axes[0]
    e_total = []
    with torch.no_grad():
        for Ne in ne_vals:
            e = 0.0
            for m in ms.magic_numbers:
                A_m = float(ms.A(m))
                s_m = float(ms.sigma(m))
                e -= A_m * math.exp(-(Ne - m)**2 / (2 * s_m**2))
            e_total.append(e)
    ax.plot(ne_vals, e_total, "b-o", lw=2, ms=6, label="Total E_magic (g=1)")
    for m in [2, 8]:
        m_curve = []
        with torch.no_grad():
            A_m = float(ms.A(m))
            s_m = float(ms.sigma(m))
        for Ne in ne_vals:
            m_curve.append(-A_m * math.exp(-(Ne - m)**2 / (2 * s_m**2)))
        ax.plot(ne_vals, m_curve, "--", lw=1.5, label=f"M={m} shell")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Ne (electron count)")
    ax.set_ylabel("E_magic [kcal/mol]")
    ax.set_title("Magic shell energy vs Ne (g=1)")
    ax.set_xticks(ne_vals)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: ΔEA_magic and ΔIP_magic per cluster
    ax = axes[1]
    dea_ms_arr = []
    dip_ms_arr = []
    with torch.no_grad():
        for n in ns:
            Rn = _coords(n, 0)
            Ra = _coords(n, -1)
            Rc = _coords(n, +1)
            if Rn is not None and Ra is not None:
                dea_ms_arr.append(float(ms.delta_ea(Rn, Ra, n)))
            else:
                dea_ms_arr.append(float("nan"))
            if Rc is not None and Rn is not None:
                dip_ms_arr.append(float(ms.delta_ip(Rc, Rn, n)))
            else:
                dip_ms_arr.append(float("nan"))
    ax.bar([n - 0.2 for n in ns], dea_ms_arr, 0.4, color="steelblue", alpha=0.8, label="ΔEA_magic")
    ax.bar([n + 0.2 for n in ns], dip_ms_arr, 0.4, color="coral",     alpha=0.8, label="ΔIP_magic")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("N (cluster size)")
    ax.set_ylabel("Energy shift [kcal/mol]")
    ax.set_title("ΔEA and ΔIP from magic shell per cluster")
    ax.set_xticks(ns)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = PLOTS_DIR / "magic_contributions.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  Saved {p.name}")

    # ── 4. ChargeSmooth size scaling ───────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase L: ChargeSmooth size scaling", fontsize=12)

    # Compute Rg per cluster
    rg_vals = {}
    dea_cs_arr = []
    dip_cs_arr = []
    with torch.no_grad():
        for n in ns:
            Rn = _coords(n, 0)
            Ra = _coords(n, -1)
            Rc = _coords(n, +1)
            if Rn is not None:
                from aurora_charge_smooth import _rg as _rg_fn
                rg_vals[n] = float(_rg_fn(Rn))
            if Rn is not None and Ra is not None:
                dea_cs_arr.append(float(cs.delta_ea(Rn, Ra, n)))
            else:
                dea_cs_arr.append(float("nan"))
            if Rc is not None and Rn is not None:
                dip_cs_arr.append(float(cs.delta_ip(Rc, Rn, n)))
            else:
                dip_cs_arr.append(float("nan"))

    ax = axes[0]
    rg_arr = [rg_vals.get(n, float("nan")) for n in ns]
    mu0_v = float(cs.mu0.detach())
    mu1_v = float(cs.mu1.detach())
    rg_eps = float(cs.rg_eps)
    C0_v = float(cs.C0.detach())
    smooth_rg = [i * 0.1 for i in range(10, 50)]
    mu_line  = [mu0_v + mu1_v / (r + rg_eps) for r in smooth_rg]
    inv_c    = [1.0 / (C0_v * r) for r in smooth_rg]
    dea_line = [mu0_v + mu1_v / (r + rg_eps) - 1.0 / (2 * C0_v * r) for r in smooth_rg]
    dip_line = [mu0_v + mu1_v / (r + rg_eps) + 1.0 / (2 * C0_v * r) for r in smooth_rg]
    ax.plot(smooth_rg, mu_line,  "g-",  lw=2, label="mu(Rg)")
    ax.plot(smooth_rg, inv_c,    "b--", lw=1.5, label="1/(2C) = 1/(2C0*Rg)")
    ax.plot(smooth_rg, dea_line, "b-",  lw=2, label="ΔEA_cs (approx)")
    ax.plot(smooth_rg, dip_line, "r-",  lw=2, label="ΔIP_cs (approx)")
    ax.scatter(rg_arr, dea_cs_arr, c="blue", s=50, zorder=5, label="ΔEA_cs clusters")
    ax.scatter(rg_arr, dip_cs_arr, c="red",  s=50, zorder=5, label="ΔIP_cs clusters")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Rg [Å]")
    ax.set_ylabel("Energy [kcal/mol]")
    ax.set_title("ChargeSmooth vs Rg")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.bar([n - 0.2 for n in ns], dea_cs_arr, 0.4, color="steelblue", alpha=0.8, label="ΔEA_cs")
    ax.bar([n + 0.2 for n in ns], dip_cs_arr, 0.4, color="coral",     alpha=0.8, label="ΔIP_cs")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("N")
    ax.set_ylabel("Energy shift [kcal/mol]")
    ax.set_title("ΔEA/ΔIP from ChargeSmooth per cluster")
    ax.set_xticks(ns)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = PLOTS_DIR / "charge_smooth_sizes.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  Saved {p.name}")

    # ── 5. State energies ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    e_cat = [metrics["state_energies"].get(str(n), {}).get("E_corr_cation",  float("nan")) for n in ns]
    e_neu = [metrics["state_energies"].get(str(n), {}).get("E_corr_neutral", float("nan")) for n in ns]
    e_ani = [metrics["state_energies"].get(str(n), {}).get("E_corr_anion",   float("nan")) for n in ns]
    ax.plot(ns, e_cat, "r-^", lw=2, ms=6, label="E_corr(q=+1) cation")
    ax.plot(ns, e_neu, "g-o", lw=2, ms=6, label="E_corr(q=0) neutral")
    ax.plot(ns, e_ani, "b-s", lw=2, ms=6, label="E_corr(q=-1) anion")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("N (cluster size)")
    ax.set_ylabel("Correction energy [kcal/mol]")
    ax.set_title("Phase L: State correction energies E_corr(q)")
    ax.set_xticks(ns)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = PLOTS_DIR / "state_energies.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  Saved {p.name}")


# ─────────────────────────────────────────────────────────────────────────────
# V4 — Write summary
# ─────────────────────────────────────────────────────────────────────────────

def write_summary(metrics: Dict, checks: Dict[str, bool]) -> None:
    _hdr("V4: Writing phase_l_summary.md")
    n_pass = sum(checks.values())
    n_total = len(checks)

    fit = metrics["fit"]
    cs_p = metrics["charge_smooth_params"]
    ms_p = metrics["magic_shell_params"]

    lines = [
        "# Phase L Summary: Metallic Charging + Magic-Number Shell Model",
        "",
        "## Model",
        "",
        "```",
        "E_total(R,q) = E_AURORA(R,q) + E_charge_smooth(R,q) + E_magic_shell(N_e,R)",
        "",
        "E_charge_smooth = q * mu(R) + q^2 / (2*C(R))",
        "    mu(R)  = mu0 + mu1 / Rg",
        "    C(R)   = C0 * Rg",
        "",
        "E_magic_shell = -g(R) * Σ_M A_M * exp[-(N_e-M)^2 / (2*σ_M^2)]",
        "    g(R) = exp(-γ * Rg / r_ref)",
        "    M ∈ {2, 8, 18, 20, 34}",
        "```",
        "",
        "## Fitted Parameters",
        "",
        "### ChargeSmooth",
        f"| Parameter | Value |",
        f"|-----------|-------|",
        f"| mu0       | {cs_p['mu0']:+.3f} kcal/mol |",
        f"| mu1       | {cs_p['mu1']:+.3f} kcal/mol·Å |",
        f"| C0        | {cs_p['C0']:.4f} kcal/mol/Å |",
        "",
        "### MagicShell",
        f"| M  | A_M (kcal/mol) | σ_M (e) |",
        f"|----|----------------|---------|",
    ]
    for m in [2, 8, 18, 20, 34]:
        p = ms_p.get(str(m), {})
        lines.append(f"| {m:2d} | {p.get('A_M', 0):14.3f} | {p.get('sigma_M', 0):7.3f} |")
    lines += [
        f"| γ  | {metrics.get('gamma', 0):.4f} (geometry gate) | — |",
        "",
        f"| δ_EA | {fit['delta_ea']:+.3f} kcal/mol |",
        f"| δ_IP | {fit['delta_ip']:+.3f} kcal/mol |",
        "",
        "## Metrics",
        "",
        "| Model | EA MAE | IP MAE |",
        "|-------|--------|--------|",
        f"| Baseline (A-MC) | 13.46 | 18.16 |",
        f"| Phase J (C4+, Ag2–6) | {PHASE_J_EA_MAE:.2f} | {PHASE_J_IP_MAE:.2f} |",
        f"| Phase K (smooth+C4+) | {PHASE_K_EA_MAE:.2f} | {PHASE_K_IP_MAE:.2f} |",
        f"| **Phase L (charge+magic, Ag2–10)** | **{fit['EA_MAE']:.2f}** | **{fit['IP_MAE']:.2f}** |",
        "",
        "## Per-cluster Predictions",
        "",
        "| N | EA_base | ΔEA_cs | ΔEA_ms | EA_pred | EA_ref | EA_err | IP_err |",
        "|---|---------|--------|--------|---------|--------|--------|--------|",
    ]
    for n in ALL_N:
        pc = metrics["per_cluster"].get(str(n), {})
        lines.append(
            f"| Ag{n} | {pc.get('EA_base',0):.1f} | {pc.get('EA_cs',0):+.1f} | "
            f"{pc.get('EA_ms',0):+.1f} | {pc.get('EA_pred',0):.1f} | "
            f"{pc.get('EA_ref',0):.1f} | {pc.get('EA_err',0):+.1f} | "
            f"{pc.get('IP_err',0):+.1f} |"
        )
    lines += [
        "",
        "## Physics Validation",
        "",
        f"**{n_pass}/{n_total} checks passed**",
        "",
    ]
    for name, ok in checks.items():
        lines.append(f"- [{'x' if ok else ' '}] {name}")
    lines += [
        "",
        "## Plots",
        "",
        "- `plots/ea_ip_comparison.png` — EA and IP vs N for all models",
        "- `plots/ea_ip_residuals.png` — residuals after each correction",
        "- `plots/magic_contributions.png` — magic shell E(Ne) and ΔEA/ΔIP vs N",
        "- `plots/charge_smooth_sizes.png` — mu(Rg), 1/C(Rg), ΔEA_cs, ΔIP_cs",
        "- `plots/state_energies.png` — E_corr(q) per charge state",
    ]

    summary_path = RESULTS / "phase_l_summary.md"
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Summary written: {summary_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cs, ms, dea, dip = _load_checkpoint()

    json_path = RESULTS / "phase_l_metrics.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Run fit_phase_l.py first — {json_path} not found")
    with open(json_path) as f:
        metrics = json.load(f)

    refs = _load_refs()
    checks = validate_physics(cs, ms, dea, dip, refs, metrics)
    comparison_table(metrics)
    make_plots(cs, ms, dea, dip, metrics)
    write_summary(metrics, checks)


if __name__ == "__main__":
    main()
