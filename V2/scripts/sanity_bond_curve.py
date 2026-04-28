#!/usr/bin/env python3
"""Ag₂ bond-curve sanity check: AURORA-only or vs DFT.

Runs AURORA at fixed bond lengths for Ag₂ neutral/anion/cation.
If ORCA output exists under --orca-root, compares energies and EA signs.
If no ORCA output, runs AURORA-only mode (the current gate).

Usage (AURORA-only, before DFT):
    python scripts/sanity_bond_curve.py --relax-steps 80

Usage (after ORCA runs):
    python scripts/sanity_bond_curve.py --orca-root data/AMS --relax-steps 80

Outputs:
    results/sanity/bond_curve_summary.txt
    results/sanity/bond_curve.png   (if matplotlib available)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import initialize_carriers
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from ReaxFF_lite import AuroraHostLattice

# Bond lengths used when no ORCA data is available
BOND_LENGTHS_FULL   = [2.2, 2.5, 2.7, 2.9, 3.2, 3.6, 4.2]
BOND_LENGTHS_CATION = [2.4, 2.6, 2.8, 3.1, 3.6]

SYSTEMS = [
    ("neutral", 0,  BOND_LENGTHS_FULL),
    ("anion",  -1,  BOND_LENGTHS_FULL),
    ("cation", +1,  BOND_LENGTHS_CATION),
]


# ─── model builder ───────────────────────────────────────────────────────────

def build_ag2(R: torch.Tensor, charge: int):
    elements = ["Ag", "Ag"]
    injected = max(0, -charge)
    init = initialize_carriers(elements, R, mode="metal-explicit",
                               injected_electrons=injected, deterministic=True)
    at = torch.zeros(2, dtype=torch.long)
    host = AuroraHostLattice(
        1, at,
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.bool),
        element_symbols=["Ag"],
    )
    return AuroraNet(elements, init, host=host,
                     strict_neutrality=(charge == 0),
                     allow_net_charge=(charge != 0))


# ─── carrier observables ─────────────────────────────────────────────────────

def carrier_obs(model: AuroraNet, R: torch.Tensor) -> dict:
    """Return a dict of scalar observables for the current carrier state."""
    x = model.active.x.detach()
    s = model.active.s.detach()
    mob = model.active.mobile
    names = model.active_space_names() if hasattr(model, "active_space_names") else model.active.names if hasattr(model.active, "names") else []

    # min r(Ne) over mobile carriers only
    if x.numel() > 0 and mob.any():
        r_ne_mob = (R[:, None, :] - x[mob][None, :, :]).norm(dim=-1)
        min_r_mob = float(r_ne_mob.min())
    else:
        min_r_mob = float("nan")

    # s per carrier type: conduction, injected
    s_cond = s_inj = float("nan")
    if hasattr(model.active, "names"):
        for i, nm in enumerate(model.active.names):
            if "conduction" in nm and torch.isfinite(s[i]):
                s_cond = float(s[i])
            if "injected" in nm and torch.isfinite(s[i]):
                s_inj = float(s[i])

    return {"min_r_Ne_mob": min_r_mob, "s_cond": s_cond, "s_inj": s_inj}


def run_aurora(r: float, charge: int, relax_steps: int, lr: float = 5e-3):
    R = torch.zeros(2, 3); R[1, 2] = r
    model = build_ag2(R, charge)
    relax_electrons(model, R, n_inner=relax_steps, lr=lr)
    with torch.no_grad():
        E, info = model(R)
    bd = tensor_breakdown_to_float(info["breakdown"])
    Q_eff = info["Q_eff"].detach()
    obs = carrier_obs(model, R)
    obs["Q_eff_0"] = float(Q_eff[0])
    obs["Q_eff_1"] = float(Q_eff[1])
    for key in ["E_Ne", "E_wall_Ne", "E_kin_width", "E_exchange", "E_corr", "E_aniso_ne"]:
        obs[key] = bd.get(key, float("nan"))
    return float(E), obs


# ─── DFT loader (optional) ────────────────────────────────────────────────────

def load_orca_items(orca_root: Path) -> dict:
    """Returns {(charge, r_rounded): E_kcal} or empty dict if no data."""
    try:
        from orca_parsers import parse_orca_tree
        import numpy as np
        items = parse_orca_tree(orca_root)
        out = {}
        for it in items:
            ch = int(it["charge"])
            r = float(np.linalg.norm(it["R"][1] - it["R"][0]))
            out[(ch, round(r, 2))] = float(it["E_kcal"])
        return out
    except Exception:
        return {}


# ─── formatting ───────────────────────────────────────────────────────────────

OBS_COLS = ["E_Ne", "E_wall_Ne", "E_kin_width", "E_exchange", "E_corr", "E_aniso_ne"]

def obs_line(obs: dict) -> str:
    parts = [
        f"min_r_mob={obs['min_r_Ne_mob']:.3f}",
        f"s_cond={obs['s_cond']:.3f}",
        f"s_inj={obs['s_inj']:.3f}" if obs['s_inj'] == obs['s_inj'] else "s_inj=--",
        f"Q=[{obs['Q_eff_0']:+.3f},{obs['Q_eff_1']:+.3f}]",
    ]
    for k in OBS_COLS:
        v = obs.get(k, float("nan"))
        parts.append(f"{k}={v:+.0f}")
    return "  " + "  ".join(parts)


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orca-root", default=None,
                        help="Path to ORCA output tree (optional; enables DFT comparison)")
    parser.add_argument("--relax-steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--out-dir", default="results/sanity")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dft_map: dict = {}
    if args.orca_root is not None:
        dft_map = load_orca_items(ROOT / args.orca_root)
        if not dft_map:
            print(f"WARNING: no ORCA data found in {args.orca_root} — running AURORA-only")

    has_dft = bool(dft_map)
    lines = [
        "Ag₂ bond-curve sanity report",
        f"  Mode: {'AURORA + DFT comparison' if has_dft else 'AURORA-only (no DFT data)'}",
        f"  relax_steps={args.relax_steps}  lr={args.lr}",
        "=" * 80, "",
    ]

    all_results: dict = {}  # (charge, r) -> (E_aurora, obs, E_dft_or_None)

    for family, charge, bond_lengths in SYSTEMS:
        lines.append(f"── Ag₂ {family} (charge={charge:+d}) ──────────────────────────────────────")
        if has_dft:
            hdr = f"  {'R(Å)':>5}  {'E_AURORA':>12}  {'E_DFT':>12}  {'ΔE':>8}  observables"
        else:
            hdr = f"  {'R(Å)':>5}  {'E_AURORA(kcal)':>16}  {'ΔE_rel':>8}  observables"
        lines.append(hdr)

        E_list = []
        rows = []
        for r in bond_lengths:
            try:
                E_a, obs = run_aurora(r, charge, args.relax_steps, args.lr)
            except Exception as exc:
                lines.append(f"  {r:5.2f}  ERROR: {exc}")
                continue
            E_dft = dft_map.get((charge, round(r, 2)), None)
            E_list.append(E_a)
            rows.append((r, E_a, E_dft, obs))

        E_min = min(E_list) if E_list else 0.0
        for r, E_a, E_dft, obs in rows:
            dE_rel = E_a - E_min
            if has_dft and E_dft is not None:
                delta = E_a - E_dft
                main_col = f"  {r:5.2f}  {E_a:>12.2f}  {E_dft:>12.2f}  {delta:>+8.2f}"
            else:
                main_col = f"  {r:5.2f}  {E_a:>16.2f}  {dE_rel:>+8.2f}"
            lines.append(main_col)
            lines.append(obs_line(obs))
        lines.append("")
        all_results[family] = rows

    # ── EA analysis ───────────────────────────────────────────────────────────
    neutral_rows = {r: (E, obs) for r, E, _, obs in all_results.get("neutral", [])}
    anion_rows   = {r: (E, obs) for r, E, _, obs in all_results.get("anion",   [])}
    common_r = sorted(set(neutral_rows) & set(anion_rows))

    if common_r:
        lines.append("── Electron affinity  EA = E(neutral) - E(anion) ──────────────────────────")
        if has_dft:
            lines.append(f"  {'R(Å)':>5}  {'EA_AURORA':>12}  {'EA_DFT':>12}  sign")
        else:
            lines.append(f"  {'R(Å)':>5}  {'EA_AURORA(kcal)':>16}  sign_check")
        for r in common_r:
            En, _ = neutral_rows[r]
            Ea, _ = anion_rows[r]
            ea_a = En - Ea
            sign = "POSITIVE" if ea_a > 0 else "NEGATIVE"
            if has_dft:
                ea_d = dft_map.get((0, round(r, 2)), None)
                ea_dft_n = dft_map.get((-1, round(r, 2)), None)
                if ea_d is not None and ea_dft_n is not None:
                    ea_dft = ea_d - ea_dft_n
                    sign_ok = "OK" if (ea_a > 0) == (ea_dft > 0) else "WRONG SIGN"
                    lines.append(f"  {r:5.2f}  {ea_a:>12.2f}  {ea_dft:>12.2f}  {sign_ok}")
                else:
                    lines.append(f"  {r:5.2f}  {ea_a:>12.2f}  {'n/a':>12}  {sign}")
            else:
                lines.append(f"  {r:5.2f}  {ea_a:>16.2f}  {sign}")
        lines.append("")

    # ── smoothness check ─────────────────────────────────────────────────────
    lines.append("── Smoothness check (max |ΔE_rel step| should be < 50 kcal/mol) ──────────")
    for family, rows in all_results.items():
        E_arr = [E for _, E, _, _ in rows]
        E_min = min(E_arr) if E_arr else 0.0
        dE_rel = [E - E_min for E in E_arr]
        if len(dE_rel) > 1:
            max_step = max(abs(dE_rel[i+1] - dE_rel[i]) for i in range(len(dE_rel)-1))
            smooth = "OK" if max_step < 50 else "ROUGH"
            lines.append(f"  {family:8s}: max step = {max_step:.2f} kcal/mol  [{smooth}]")
    lines.append("")

    report = "\n".join(lines)
    print(report)
    out_path = out_dir / "bond_curve_summary.txt"
    out_path.write_text(report)
    print(f"Report → {out_path}")

    # ── plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, (family, charge, _) in zip(axes, SYSTEMS):
            rows = all_results.get(family, [])
            if not rows:
                continue
            r_arr = [r for r, _, _, _ in rows]
            E_arr = [E for _, E, _, _ in rows]
            E_min = min(E_arr)
            dE_rel = [E - E_min for E in E_arr]
            ax.plot(r_arr, dE_rel, "o-", color="steelblue", label="AURORA")
            if has_dft:
                dft_r = [r for r, _, ed, _ in rows if ed is not None]
                dft_e = [ed for _, _, ed, _ in rows if ed is not None]
                if dft_e:
                    emin = min(dft_e)
                    ax.plot(dft_r, [e - emin for e in dft_e], "s--",
                            color="firebrick", label="DFT")
            ax.set_xlabel("R (Å)")
            ax.set_ylabel("ΔE (kcal/mol, relative)")
            ax.set_title(f"Ag₂ {family}")
            ax.legend()
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plot_path = out_dir / "bond_curve.png"
        plt.savefig(plot_path, dpi=150)
        print(f"Plot  → {plot_path}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
