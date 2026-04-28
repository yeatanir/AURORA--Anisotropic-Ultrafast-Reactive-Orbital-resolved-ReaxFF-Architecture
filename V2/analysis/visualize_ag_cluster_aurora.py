#!/usr/bin/env python3
"""Part 6 — Generalized Agₙ AURORA carrier geometry visualizer.

Replaces cluster-specific visualize_ag2_aurora.py and visualize_ag3_aurora.py.
Works for any n in the dataset.

For each charge state (neutral, anion, cation), loads the checkpoint, broadcasts
per-atom parameters to n atoms, relaxes carriers, and produces:
  1. Carrier CSV
  2. XYZ file
  3. PNG (3D carrier geometry)

Usage:
    python analysis/visualize_ag_cluster_aurora.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --n 5 --charge all \\
        --outdir results/visuals/ag5

    python analysis/visualize_ag_cluster_aurora.py --n 2 --charge all
    python analysis/visualize_ag_cluster_aurora.py --n 5 --smoke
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
from matplotlib.lines import Line2D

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

_TYPE_TO_COLOUR = {
    CARRIER_TYPE_D_BAND:            "mediumpurple",
    CARRIER_TYPE_CONDUCTION:        "mediumseagreen",
    CARRIER_TYPE_INJECTED_ELECTRON: "royalblue",
    CARRIER_TYPE_INJECTED_HOLE:     "tomato",
}
_TYPE_TO_LABEL = {
    CARRIER_TYPE_D_BAND:            "d-band",
    CARRIER_TYPE_CONDUCTION:        "conduction",
    CARRIER_TYPE_INJECTED_ELECTRON: "injected e⁻",
    CARRIER_TYPE_INJECTED_HOLE:     "injected h⁺",
}
_PSEUDO_SYM = {
    CARRIER_TYPE_D_BAND: "Xe", CARRIER_TYPE_CONDUCTION: "Kr",
    CARRIER_TYPE_INJECTED_ELECTRON: "Ne", CARRIER_TYPE_INJECTED_HOLE: "F",
}


def _draw_sphere(ax, centre, radius, colour, alpha=0.28, lw=0.4):
    u = np.linspace(0, 2 * np.pi, 18)
    v = np.linspace(0, np.pi, 10)
    x = radius * np.outer(np.cos(u), np.sin(v)) + centre[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + centre[1]
    z = radius * np.outer(np.ones_like(u), np.cos(v)) + centre[2]
    ax.plot_wireframe(x, y, z, color=colour, alpha=alpha, linewidth=lw, rcount=7, ccount=7)


def evaluate_and_visualise(
    n: int, charge: int, coords, state: dict, device,
    out_dir: Path, relax_steps: int, make_png: bool = True,
) -> dict:
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)

    for p in m.parameters():
        p.requires_grad_(False)
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=5e-3)
    for p in m.active.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        E, info = m(R)
    bd = tensor_breakdown_to_float(info["breakdown"])

    act      = m.active
    x_np     = act.x.detach().cpu().numpy()
    s_np     = act.s.detach().cpu().numpy()
    q_np     = act.q.detach().cpu().numpy()
    mobile   = act.mobile.detach().cpu().numpy()
    spin     = act.spin.detach().cpu().numpy()
    c1_np    = act.c1_effective.detach().cpu().numpy()
    C2_np    = act.C2.detach().cpu().numpy()
    c0_np    = act.c0.detach().cpu().numpy()
    type_id  = act.carrier_type_id.detach().cpu().numpy()
    names    = act.names
    Q_eff    = info["Q_eff"].detach().cpu().numpy()
    ownership = info["ownership"].detach().cpu().numpy()
    E_offset  = bd.get("E_carrier_offset", 0.0)
    R_np      = R.detach().cpu().numpy()
    N_atoms   = R_np.shape[0]

    charge_str = {0: "neutral", -1: "anion", +1: "cation"}[charge]
    q_asym     = float(np.max(Q_eff) - np.min(Q_eff))
    label      = f"Ag{n} {charge_str}"

    # Diagnostics
    print(f"\n  {label}:")
    print(f"    E_total          = {float(E):+.3f} kcal/mol")
    print(f"    E_carrier_offset = {E_offset:+.6f} kcal/mol")
    print(f"    Q_eff per atom   = {[f'{q:+.3f}' for q in Q_eff]}")
    print(f"    Q_eff spread     = {q_asym:.4f} {'OK' if q_asym < 0.4 else 'HIGH'}")

    r_to_nuc = np.linalg.norm(R_np[:, None, :] - x_np[None, :, :], axis=-1)
    min_r_to_nuc = r_to_nuc.min(axis=0)
    non_core = min_r_to_nuc > 0.1
    if non_core.any():
        r_min = float(r_to_nuc[:, non_core].min())
        print(f"    r_min (non-core) = {r_min:.4f} Å  {'COLLAPSED' if r_min < 0.04 else 'OK'}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Carrier CSV
    p_norms = np.linalg.norm(c1_np, axis=-1)
    d_norms = np.sqrt((C2_np ** 2).sum(axis=(-1, -2)) / 2)
    csv_path = out_dir / f"carriers_ag{n}_{charge_str}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        hdr = ["carrier_id", "name", "carrier_type", "q", "x", "y", "z",
               "s", "mobile", "spin", "p_norm", "d_norm", "c0"]
        for k in range(N_atoms):
            hdr.append(f"owner_atom_{k}_weight")
        writer.writerow(hdr)
        for i in range(len(names)):
            type_label = _TYPE_TO_LABEL.get(int(type_id[i]), "unknown")
            row = [i, names[i], type_label, float(q_np[i]),
                   float(x_np[i, 0]), float(x_np[i, 1]), float(x_np[i, 2]),
                   float(s_np[i]), bool(mobile[i]), int(spin[i]),
                   float(p_norms[i]), float(d_norms[i]), float(c0_np[i])]
            for k in range(N_atoms):
                row.append(float(ownership[i, k]) if i < ownership.shape[0] else 0.0)
            writer.writerow(row)
    print(f"    Carrier CSV → {csv_path}")

    # XYZ
    xyz_path = out_dir / f"ag{n}_{charge_str}.xyz"
    lines = [str(N_atoms + len(names)),
             f"Ag{n} {charge_str} | E={float(E):+.3f} kcal/mol | E_offset={E_offset:+.4f}"]
    for k in range(N_atoms):
        lines.append(f"Ag  {R_np[k,0]:12.6f}  {R_np[k,1]:12.6f}  {R_np[k,2]:12.6f}")
    for i in range(len(names)):
        sym = _PSEUDO_SYM.get(int(type_id[i]), "He")
        lines.append(f"{sym}  {x_np[i,0]:12.6f}  {x_np[i,1]:12.6f}  {x_np[i,2]:12.6f}")
    xyz_path.write_text("\n".join(lines) + "\n")
    print(f"    XYZ         → {xyz_path}")

    # PNG
    if make_png:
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
                dist = np.linalg.norm(R_np[i] - R_np[j])
                if dist < 5.0:
                    ax.plot([R_np[i, 0], R_np[j, 0]],
                            [R_np[i, 1], R_np[j, 1]],
                            [R_np[i, 2], R_np[j, 2]], "k-", lw=0.8, alpha=0.22)

        legend_handles = {}
        for i in range(len(names)):
            tid = int(type_id[i])
            col = _TYPE_TO_COLOUR.get(tid, "gray")
            lbl = _TYPE_TO_LABEL.get(tid, "other")
            r_disp = max(float(s_np[i]) * 0.5, 0.05)
            _draw_sphere(ax, x_np[i], radius=r_disp, colour=col, alpha=0.22)
            sc = ax.scatter(*x_np[i], s=60, c=col, zorder=10,
                            edgecolors="k", linewidths=0.3, label=lbl)
            if lbl not in legend_handles:
                legend_handles[lbl] = sc
            pn = p_norms[i]
            if pn > 1e-3:
                scale = min(pn * 0.5, 0.4)
                pdir = c1_np[i] / pn
                ax.quiver(*x_np[i], *(pdir * scale), color=col,
                          arrow_length_ratio=0.3, linewidth=0.8, alpha=0.7)

        ea_ref = ea_kcal(n); ip_ref = ip_kcal(n)
        ax.set_title(
            f"AURORA carrier geometry — {label}\n"
            f"E_offset = {E_offset:+.4f} kcal/mol  Q spread = {q_asym:.3f}\n"
            f"EA_ref={ea_ref:+.1f}  IP_ref={ip_ref:+.1f} kcal/mol",
            fontsize=9,
        )
        ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("z (Å)")
        handles = list(legend_handles.values())
        labels  = list(legend_handles.keys())
        handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="silver",
                               markersize=10, label="Ag nucleus"))
        labels.append("Ag nucleus")
        ax.legend(handles=handles, labels=labels, loc="upper left", fontsize=8)
        png_path = out_dir / f"ag{n}_{charge_str}.png"
        fig.tight_layout()
        fig.savefig(png_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"    PNG         → {png_path}")

    return {
        "charge": charge,
        "E_total": float(E),
        "E_carrier_offset": E_offset,
        "Q_eff": Q_eff.tolist(),
        "Q_asym": q_asym,
        "csv_path": str(csv_path),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--n",           type=int, default=5,
                    help="Cluster size to visualise (default 5)")
    ap.add_argument("--charge",      default="all",
                    help="0 / -1 / +1 / all (default all)")
    ap.add_argument("--outdir",      type=Path, default=None)
    ap.add_argument("--relax-steps", type=int,  default=40)
    ap.add_argument("--device",      type=str,  default="auto")
    ap.add_argument("--smoke",       action="store_true",
                    help="Smoke test: neutral only, 5 relax steps, no PNG")
    args = ap.parse_args()

    n = args.n
    out_dir = args.outdir or (ROOT / "results" / "visuals" / f"ag{n}")

    device = default_device(args.device)
    print(f"Device:     {device}")
    print(f"Checkpoint: {args.checkpoint}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    ckpt  = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = dict(ckpt.get("trainable_state", ckpt))

    recs_list = build_cluster_records(n_min=n, n_max=n)
    recs_by_charge = {r["charge"]: r for r in recs_list if r["coords"] is not None}

    if args.smoke:
        charges      = [0]
        relax_steps  = 5
        make_png     = False
    elif args.charge == "all":
        charges      = [0, -1, +1]
        relax_steps  = args.relax_steps
        make_png     = True
    else:
        charges      = [int(args.charge)]
        relax_steps  = args.relax_steps
        make_png     = True

    print(f"\nVisualising Ag{n} AURORA carrier geometry:")
    for ch in charges:
        if ch not in recs_by_charge:
            print(f"  WARNING: Ag{n} charge={ch:+d} geometry not in dataset — skipping")
            continue
        evaluate_and_visualise(
            n           = n,
            charge      = ch,
            coords      = recs_by_charge[ch]["coords"],
            state       = state,
            device      = device,
            out_dir     = out_dir,
            relax_steps = relax_steps,
            make_png    = make_png,
        )

    print(f"\nDone. Files written to {out_dir}/")


if __name__ == "__main__":
    main()
