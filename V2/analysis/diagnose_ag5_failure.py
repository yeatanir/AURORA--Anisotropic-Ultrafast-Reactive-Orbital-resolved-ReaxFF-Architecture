#!/usr/bin/env python3
"""Part 2 — Ag5 catastrophe diagnosis.

Compares Ag4 / Ag5 / Ag6 in detail:
  - Full energy breakdown table for each (n, charge)
  - Per-carrier table: position, width, charge, type, ownership distribution
  - Q_eff per atom, charge-balance check
  - EA/IP vs reference
  - PNG: carrier geometry for Ag5 neutral/anion/cation

Goal: identify WHY Ag5 EA=+282 kcal/mol (ref +51) and IP=+1239 kcal/mol (ref +138).

Output:
    results/audit/ag5_carriers_{neutral,anion,cation}.csv
    results/audit/ag5_{neutral,anion,cation}.png
    results/audit/ag_breakdown_4_5_6.csv

Usage:
    python analysis/diagnose_ag5_failure.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT     = Path(__file__).resolve().parents[1]
SRC      = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device
from aurora_carrier_offset import (
    CARRIER_TYPE_D_BAND, CARRIER_TYPE_CONDUCTION,
    CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE,
)
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_ag_multi_cluster import build_agn, _load_state_into_model
from train_ag2_sanity import make_sanity_groups

_TYPE_TO_LABEL = {
    CARRIER_TYPE_D_BAND:            "d_band",
    CARRIER_TYPE_CONDUCTION:        "conduction",
    CARRIER_TYPE_INJECTED_ELECTRON: "injected_e",
    CARRIER_TYPE_INJECTED_HOLE:     "injected_h",
}
_TYPE_TO_COLOUR = {
    CARRIER_TYPE_D_BAND:            "mediumpurple",
    CARRIER_TYPE_CONDUCTION:        "mediumseagreen",
    CARRIER_TYPE_INJECTED_ELECTRON: "royalblue",
    CARRIER_TYPE_INJECTED_HOLE:     "tomato",
}

CHANNEL_KEYS = [
    "E_total", "E_host", "E_coul", "E_NN", "E_Ne", "E_ee",
    "E_wall_Ne", "E_wall_d", "E_wall_mobile", "E_wall_injected",
    "E_exchange", "E_corr", "E_signed_bonding", "E_aniso_ne",
    "E_valence_corr", "E_constraints", "E_kin_width",
    "E_carrier_offset", "E_offset_injected_electron", "E_offset_injected_hole",
]


def _relax_model(m, R, relax_steps):
    for p in m.parameters():
        p.requires_grad_(False)
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=5e-3)
    for p in m.active.parameters():
        p.requires_grad_(False)


def _draw_sphere(ax, centre, radius, colour, alpha=0.28, lw=0.4):
    u = np.linspace(0, 2 * np.pi, 18)
    v = np.linspace(0, np.pi, 10)
    x = radius * np.outer(np.cos(u), np.sin(v)) + centre[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + centre[1]
    z = radius * np.outer(np.ones_like(u), np.cos(v)) + centre[2]
    ax.plot_wireframe(x, y, z, color=colour, alpha=alpha, linewidth=lw, rcount=7, ccount=7)


def evaluate_cluster(n: int, charge: int, coords, state, device, relax_steps: int,
                     out_dir: Path) -> dict:
    """Full evaluation + optional PNG for Ag5."""
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)
    _relax_model(m, R, relax_steps)

    with torch.no_grad():
        E, info = m(R)
    bd = tensor_breakdown_to_float(info["breakdown"])

    act     = m.active
    x_np    = act.x.detach().cpu().numpy()
    s_np    = act.s.detach().cpu().numpy()
    q_np    = act.q.detach().cpu().numpy()
    mobile  = act.mobile.detach().cpu().numpy()
    spin    = act.spin.detach().cpu().numpy()
    c0_np   = act.c0.detach().cpu().numpy()
    type_id = act.carrier_type_id.detach().cpu().numpy()
    names   = act.names
    Q_eff   = info["Q_eff"].detach().cpu().numpy()
    ownership = info["ownership"].detach().cpu().numpy()
    R_np    = R.detach().cpu().numpy()
    N_atoms = R_np.shape[0]

    # Collapse check (non-core carriers only)
    r_to_nuc = np.linalg.norm(R_np[:, None, :] - x_np[None, :, :], axis=-1)  # (N, Ne)
    min_r_to_nuc = r_to_nuc.min(axis=0)   # (Ne,)
    non_core = min_r_to_nuc > 0.1
    r_min_nc = float(r_to_nuc[:, non_core].min()) if non_core.any() else float("inf")
    collapsed = r_min_nc < 0.04

    # Print diagnostics
    charge_str = {0: "neutral", -1: "anion", +1: "cation"}[charge]
    print(f"\n  Ag{n} {charge_str}:")
    print(f"    E_total          = {float(E):+.3f} kcal/mol")
    print(f"    Q_eff per atom   = {[f'{q:+.3f}' for q in Q_eff]}")
    q_asym = float(np.max(Q_eff) - np.min(Q_eff))
    print(f"    Q_eff spread     = {q_asym:.4f} {'OK' if q_asym < 0.4 else 'HIGH'}")
    print(f"    r_min (non-core) = {r_min_nc:.4f} Å  {'COLLAPSED' if collapsed else 'OK'}")

    # Top channels by absolute value
    top = sorted(bd.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
    print(f"    Top-8 energy channels:")
    for k, v in top:
        print(f"      {k:40s} = {v:+.3f}")

    # Carrier table (CSV for Ag5)
    if n == 5:
        p_norms = np.linalg.norm(act.c1.detach().cpu().numpy(), axis=-1)
        csv_path = out_dir / f"ag5_carriers_{charge_str}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            hdr = ["idx", "name", "type", "q", "x", "y", "z", "s",
                   "mobile", "spin", "c0", "p_norm", "r_min_to_nuc"]
            for k in range(N_atoms):
                hdr.append(f"owner_{k}")
            writer.writerow(hdr)
            for i in range(len(names)):
                row_i = [i, names[i], _TYPE_TO_LABEL.get(int(type_id[i]), "?"),
                         float(q_np[i]),
                         float(x_np[i, 0]), float(x_np[i, 1]), float(x_np[i, 2]),
                         float(s_np[i]), bool(mobile[i]), int(spin[i]),
                         float(c0_np[i]), float(p_norms[i]),
                         float(r_to_nuc[:, i].min())]
                for k in range(N_atoms):
                    row_i.append(float(ownership[i, k]) if i < ownership.shape[0] else 0.0)
                writer.writerow(row_i)
        print(f"    Carrier CSV → {csv_path}")

        # PNG
        fig = plt.figure(figsize=(9, 7))
        ax  = fig.add_subplot(111, projection="3d")
        for k in range(N_atoms):
            q_k = float(Q_eff[k]) if k < len(Q_eff) else 0.0
            col = "salmon" if q_k > 0.05 else ("lightblue" if q_k < -0.05 else "silver")
            _draw_sphere(ax, R_np[k], radius=0.6, colour=col, alpha=0.45, lw=0.5)
            ax.scatter(*R_np[k], s=220, c=col, zorder=5, edgecolors="k", linewidths=0.5)
            ax.text(R_np[k, 0], R_np[k, 1], R_np[k, 2] + 0.55,
                    f"Ag{k}\nQ={q_k:+.2f}", fontsize=6, ha="center")
        for i in range(N_atoms):
            for j in range(i + 1, N_atoms):
                ax.plot([R_np[i, 0], R_np[j, 0]], [R_np[i, 1], R_np[j, 1]],
                        [R_np[i, 2], R_np[j, 2]], "k-", lw=0.8, alpha=0.25)
        seen = set()
        for i in range(len(names)):
            tid = int(type_id[i])
            col = _TYPE_TO_COLOUR.get(tid, "gray")
            lbl = _TYPE_TO_LABEL.get(tid, "other")
            r_disp = max(float(s_np[i]) * 0.5, 0.05)
            _draw_sphere(ax, x_np[i], radius=r_disp, colour=col, alpha=0.22)
            ax.scatter(*x_np[i], s=60, c=col, zorder=10,
                       edgecolors="k", linewidths=0.3,
                       label=lbl if lbl not in seen else "")
            seen.add(lbl)
        ea_ref = ea_kcal(n); ip_ref = ip_kcal(n)
        ax.set_title(f"AURORA Ag5 {charge_str}\nE={float(E):+.2f}  Q_spread={q_asym:.3f}\n"
                     f"EA_ref={ea_ref:+.1f}  IP_ref={ip_ref:+.1f}", fontsize=9)
        ax.set_xlabel("x(Å)"); ax.set_ylabel("y(Å)"); ax.set_zlabel("z(Å)")
        ax.legend(fontsize=7)
        png_path = out_dir / f"ag5_{charge_str}.png"
        fig.tight_layout()
        fig.savefig(png_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"    PNG         → {png_path}")

    row = {"n": n, "charge": charge}
    for k in CHANNEL_KEYS:
        row[k] = bd.get(k, float("nan"))
    row["Q_asym"]   = q_asym
    row["collapsed"] = collapsed
    return row


def run_diagnosis(ckpt_path: Path, out_dir: Path, device, relax_steps: int = 40):
    print(f"\n── Ag5 failure diagnosis ────────────────────────────────────────────────")
    print(f"  Checkpoint: {ckpt_path}")

    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = dict(ckpt.get("trainable_state", ckpt))
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records = build_cluster_records(n_min=4, n_max=6)
    records = {(r["n"], r["charge"]): r for r in all_records if r["coords"] is not None}

    rows = []
    for n in [4, 5, 6]:
        for ch in [0, -1, +1]:
            if (n, ch) not in records:
                print(f"  Ag{n} charge={ch:+d}: no geometry")
                continue
            row = evaluate_cluster(n, ch, records[(n, ch)]["coords"],
                                   state, device, relax_steps, out_dir)
            rows.append(row)

    # EA / IP summary
    print(f"\n  ── EA/IP summary ──")
    triplets = {}
    for row in rows:
        triplets.setdefault(row["n"], {})[row["charge"]] = row["E_total"]
    for n in [4, 5, 6]:
        es = triplets.get(n, {})
        if not all(ch in es for ch in [0, -1, +1]):
            continue
        ea_pred = es[0] - es[-1];   ip_pred = es[+1] - es[0]
        ea_ref  = ea_kcal(n);       ip_ref  = ip_kcal(n)
        print(f"  Ag{n}:  EA={ea_pred:+.2f} (ref {ea_ref:+.2f}, err {ea_pred-ea_ref:+.2f})"
              f"  IP={ip_pred:+.2f} (ref {ip_ref:+.2f}, err {ip_pred-ip_ref:+.2f})")

    # Energy-channel diff table: Ag5 neutral - Ag4 neutral
    def get_row(n, ch):
        return next((r for r in rows if r["n"] == n and r["charge"] == ch), None)

    r4n = get_row(4, 0)
    r5n = get_row(5, 0)
    if r4n and r5n:
        print(f"\n  ── Channel differences: Ag5 neutral − Ag4 neutral ──")
        diffs = {k: r5n.get(k, 0.0) - r4n.get(k, 0.0) for k in CHANNEL_KEYS}
        top = sorted(diffs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
        for k, d in top:
            print(f"    {k:40s}  Ag4={r4n.get(k,0):+9.3f}  Ag5={r5n.get(k,0):+9.3f}  Δ={d:+9.3f}")

    # Write breakdown CSV
    fieldnames = ["n", "charge"] + CHANNEL_KEYS + ["Q_asym", "collapsed"]
    csv_path = out_dir / "ag_breakdown_4_5_6.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  Breakdown CSV → {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--outdir", type=Path,
                    default=ROOT / "results" / "audit")
    ap.add_argument("--relax-steps", type=int, default=40)
    ap.add_argument("--device",      type=str, default="auto")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_diagnosis(args.checkpoint, args.outdir, device, args.relax_steps)


if __name__ == "__main__":
    main()
