#!/usr/bin/env python3
"""3D visualization of Ag₃ AURORA carrier geometry — delocalization check.

For each charge state (neutral, anion, cation), loads the Phase E checkpoint,
broadcasts per-atom parameters to 3 atoms, relaxes carriers, and produces:

  1. Carrier CSV — per-carrier properties + per-atom ownership weights
  2. XYZ file   — Ag nuclei + carrier pseudoatoms
  3. PNG        — 3D carrier geometry with ownership indicators

Additional Ag3-specific diagnostics:
  - Per-atom effective charge Q_eff[0..2] — checks delocalization across 3 sites
  - Asymmetry measure max(Q_eff) - min(Q_eff) — should be < 0.3 for symmetric
  - Carrier centre-of-mass vs nucleus triangle centroid — checks for localization

Carrier colours: same as visualize_ag2_aurora.py
  d_band            → purple
  conduction        → green
  injected_electron → blue
  injected_hole     → red

Usage:
    python analysis/visualize_ag3_aurora.py \\
        --checkpoint results/ag_phaseE.pt \\
        --charge all \\
        --outdir results/visuals/ag3

    python analysis/visualize_ag3_aurora.py --smoke   # fast smoke test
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

# ─── appearance ───────────────────────────────────────────────────────────────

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
_CHARGE_LABEL = {0: "neutral (Ag₃)", -1: "anion (Ag₃⁻)", +1: "cation (Ag₃⁺)"}

# Ag3 equilibrium bond length from McKee & Samokhvalov 2017 DFT
N_CLUSTER = 3


def _draw_sphere(ax, centre, radius, colour, alpha=0.30, lw=0.4):
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 12)
    x = radius * np.outer(np.cos(u), np.sin(v)) + centre[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + centre[1]
    z = radius * np.outer(np.ones_like(u), np.cos(v)) + centre[2]
    ax.plot_wireframe(x, y, z, color=colour, alpha=alpha, linewidth=lw, rcount=8, ccount=8)


# ─── per-charge evaluation and visualisation ──────────────────────────────────

def evaluate_and_visualise_charge(
    charge: int,
    coords: list,
    state: dict,
    device,
    out_dir: Path,
    relax_steps: int,
) -> dict:
    """Build Ag3, load state, relax, evaluate, write CSV + XYZ + PNG."""
    from numpy.linalg import norm

    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)

    for p in m.parameters():
        p.requires_grad_(False)

    relax_electrons(m, R, n_inner=relax_steps, lr=5e-3)

    with torch.no_grad():
        E, info = m(R)
    bd = tensor_breakdown_to_float(info["breakdown"])

    act      = m.active
    x        = act.x.detach().cpu().numpy()
    s        = act.s.detach().cpu().numpy()
    q_car    = act.q.detach().cpu().numpy()
    mobile   = act.mobile.detach().cpu().numpy()
    spin     = act.spin.detach().cpu().numpy()
    c1       = act.c1_effective.detach().cpu().numpy()
    C2       = act.C2.detach().cpu().numpy()
    c0       = act.c0.detach().cpu().numpy()
    type_id  = act.carrier_type_id.detach().cpu().numpy()
    names    = act.names

    Q_eff     = info["Q_eff"].detach().cpu().numpy()
    ownership = info["ownership"].detach().cpu().numpy()
    E_offset  = bd.get("E_carrier_offset", 0.0)
    R_np      = R.detach().cpu().numpy()
    N_atoms   = R_np.shape[0]
    label     = _CHARGE_LABEL.get(charge, f"charge={charge:+d}")

    # ── Diagnostics ───────────────────────────────────────────────────────────
    print(f"\n  {label}")
    print(f"    E_total          = {float(E):+.3f} kcal/mol")
    print(f"    E_carrier_offset = {E_offset:+.6f} kcal/mol")
    print(f"    Q_eff per atom   = {[f'{q:.3f}' for q in Q_eff]}")

    q_asym = float(np.max(Q_eff) - np.min(Q_eff))
    print(f"    Q_eff spread (max-min) = {q_asym:.4f} "
          f"({'OK' if q_asym < 0.3 else 'HIGH — localization!'})")

    # Compare carrier COM to nuclear centroid
    if x.shape[0] > 0:
        car_com = x.mean(axis=0)
        nuc_cen = R_np.mean(axis=0)
        com_disp = float(np.linalg.norm(car_com - nuc_cen))
        print(f"    Carrier COM vs nuclear centroid = {com_disp:.3f} Å "
              f"({'OK' if com_disp < 1.0 else 'LARGE — off-centre'})")

    if charge == -1:
        inj_e = [i for i, n in enumerate(names) if n.startswith("injected_electron")]
        if inj_e:
            r_nuc = np.linalg.norm(R_np[0] - x[inj_e[0]])
            print(f"    injected electron r_nucleus[0] = {r_nuc:.3f} Å "
                  f"({'collapsed!' if r_nuc < 0.04 else 'OK'})")

    # ── Carrier CSV ───────────────────────────────────────────────────────────
    charge_str = {0: "neutral", -1: "anion", +1: "cation"}[charge]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path  = out_dir / f"carriers_ag3_{charge_str}.csv"
    p_norms   = np.linalg.norm(c1, axis=-1)
    d_norms   = np.sqrt((C2 ** 2).sum(axis=(-1, -2)) / 2)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["carrier_id", "name", "carrier_type", "q", "x", "y", "z",
                  "s", "mobile", "spin", "p_norm", "d_norm", "c0"]
        for k in range(N_atoms):
            header.append(f"owner_atom_{k}_weight")
        writer.writerow(header)
        for i in range(len(names)):
            type_label = _TYPE_TO_LABEL.get(int(type_id[i]), "unknown")
            row = [i, names[i], type_label, float(q_car[i]),
                   float(x[i, 0]), float(x[i, 1]), float(x[i, 2]),
                   float(s[i]), bool(mobile[i]), int(spin[i]),
                   float(p_norms[i]), float(d_norms[i]), float(c0[i])]
            for k in range(N_atoms):
                row.append(float(ownership[i, k]) if i < ownership.shape[0] else 0.0)
            writer.writerow(row)
    print(f"    Carrier CSV → {csv_path}")

    # ── XYZ ──────────────────────────────────────────────────────────────────
    xyz_path = out_dir / f"ag3_{charge_str}.xyz"
    pseudo = {CARRIER_TYPE_D_BAND: "Xe", CARRIER_TYPE_CONDUCTION: "Kr",
              CARRIER_TYPE_INJECTED_ELECTRON: "Ne", CARRIER_TYPE_INJECTED_HOLE: "F"}
    lines = [str(N_atoms + len(names)),
             f"Ag3 {label} | E={float(E):+.3f} kcal/mol | E_offset={E_offset:+.4f}"]
    for k in range(N_atoms):
        lines.append(f"Ag  {R_np[k,0]:12.6f}  {R_np[k,1]:12.6f}  {R_np[k,2]:12.6f}")
    for i in range(len(names)):
        sym = pseudo.get(int(type_id[i]), "He")
        lines.append(f"{sym}  {x[i,0]:12.6f}  {x[i,1]:12.6f}  {x[i,2]:12.6f}")
    xyz_path.write_text("\n".join(lines) + "\n")
    print(f"    XYZ         → {xyz_path}")

    # ── 3D PNG ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9, 7))
    ax  = fig.add_subplot(111, projection="3d")

    # Nuclei — sized by effective charge magnitude
    for k in range(N_atoms):
        q_k = float(Q_eff[k]) if k < len(Q_eff) else 0.0
        colour_k = "salmon" if q_k > 0.05 else ("lightblue" if q_k < -0.05 else "silver")
        _draw_sphere(ax, R_np[k], radius=0.7, colour=colour_k, alpha=0.5, lw=0.6)
        ax.scatter(*R_np[k], s=250, c=colour_k, zorder=5,
                   edgecolors="black", linewidths=0.5)
        ax.text(R_np[k, 0], R_np[k, 1], R_np[k, 2] + 0.5,
                f"Ag{k}\nQ={q_k:+.2f}", fontsize=7, ha="center")

    # Bond triangle
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        ax.plot([R_np[i, 0], R_np[j, 0]], [R_np[i, 1], R_np[j, 1]],
                [R_np[i, 2], R_np[j, 2]], "k-", lw=1.2, alpha=0.35)

    # Carriers
    legend_handles = {}
    for i in range(len(names)):
        tid = int(type_id[i])
        col = _TYPE_TO_COLOUR.get(tid, "gray")
        lbl = _TYPE_TO_LABEL.get(tid, "other")
        r_disp = max(float(s[i]) * 0.5, 0.05)
        _draw_sphere(ax, x[i], radius=r_disp, colour=col, alpha=0.25)
        sc = ax.scatter(*x[i], s=70, c=col, zorder=10,
                        edgecolors="black", linewidths=0.3, label=lbl)
        if lbl not in legend_handles:
            legend_handles[lbl] = sc
        pn = p_norms[i]
        if pn > 1e-3:
            scale = min(pn * 0.5, 0.4)
            pdir = c1[i] / pn
            ax.quiver(*x[i], *(pdir * scale), color=col,
                      arrow_length_ratio=0.3, linewidth=0.8, alpha=0.7)

    ax.set_title(
        f"AURORA carrier geometry — {label}\n"
        f"E_offset = {E_offset:+.4f} kcal/mol  "
        f"Q spread = {q_asym:.3f}\n"
        r"[visual proxy for carrier shape — not exact decomposition]",
        fontsize=9,
    )
    ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("z (Å)")
    from matplotlib.lines import Line2D
    for lbl, sc in legend_handles.items():
        pass   # already collected
    handles = list(legend_handles.values())
    labels  = list(legend_handles.keys())
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="silver",
                           markersize=10, label="Ag nucleus"))
    labels.append("Ag nucleus")
    ax.legend(handles=handles, labels=labels, loc="upper left", fontsize=8)

    png_path = out_dir / f"ag3_{charge_str}.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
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


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "ag_phaseE.pt")
    ap.add_argument("--charge",      default="all",
                    help="0 / -1 / +1 / all (default)")
    ap.add_argument("--outdir",      type=Path,
                    default=ROOT / "results" / "visuals" / "ag3")
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--device",      type=str,   default="auto")
    ap.add_argument("--smoke",       action="store_true",
                    help="Smoke test: neutral only, 5 relax steps, no PNG")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device:     {device}")
    print(f"Checkpoint: {args.checkpoint}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    ckpt  = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = dict(ckpt.get("trainable_state", ckpt))

    # Get Ag3 geometries from dataset
    recs_list = build_cluster_records(n_min=N_CLUSTER, n_max=N_CLUSTER)
    recs_by_charge = {r["charge"]: r for r in recs_list if r["coords"] is not None}

    if args.smoke:
        charges = [0]
        relax_steps = 5
    elif args.charge == "all":
        charges = [0, -1, +1]
        relax_steps = args.relax_steps
    else:
        charges = [int(args.charge)]
        relax_steps = args.relax_steps

    print(f"\nVisualising Ag₃ AURORA carrier geometry:")
    for ch in charges:
        if ch not in recs_by_charge:
            print(f"  WARNING: Ag3 charge={ch:+d} geometry not in dataset — skipping")
            continue
        evaluate_and_visualise_charge(
            charge      = ch,
            coords      = recs_by_charge[ch]["coords"],
            state       = state,
            device      = device,
            out_dir     = args.outdir,
            relax_steps = relax_steps,
        )

    print(f"\nDone. Files written to {args.outdir}/")


if __name__ == "__main__":
    main()
