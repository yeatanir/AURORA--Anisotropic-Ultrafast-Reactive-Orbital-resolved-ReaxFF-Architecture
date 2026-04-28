#!/usr/bin/env python3
"""3D visualization of Ag₂ AURORA carrier geometry.

For each charge state (neutral, anion, cation), builds the model from the
extracted SI geometry, loads a checkpoint, relaxes carriers, and produces:

  1. XYZ file — Ag nuclei + carrier centres as pseudoatoms
  2. Carrier CSV — per-carrier properties (type, position, width, spin, ...)
  3. PNG — 3D plot with nuclei and carriers; carrier shape shown as sphere
     with p-vector arrow overlay.  Labelled as a visual proxy for the
     anisotropic carrier density, not an exact decomposition.

Carrier colours:
  d_band            → purple  (compact, immobile, at nucleus)
  conduction        → green   (delocalized, mobile)
  injected_electron → blue    (mobile, adds to anion)
  injected_hole     → red     (mobile, adds to cation)

Usage:
    python analysis/visualize_ag2_aurora.py \
        --checkpoint results/sanity/ag2_phaseD_offset.pt \
        --charge all \
        --outdir results/visuals/ag2

    python analysis/visualize_ag2_aurora.py --smoke   # fast smoke test
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # headless — no display required
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)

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
from aurora_parameter_groups import compatible_load_trainable_state
from datasets.ag_dataset_loader import build_ag2_phaseA_records
from train_ag2_sanity import build_ag2, make_sanity_groups

# ─── carrier appearance ───────────────────────────────────────────────────────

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

_CHARGE_LABEL = {0: "neutral (Ag₂)", -1: "anion (Ag₂⁻)", +1: "cation (Ag₂⁺)"}


# ─── helper: draw sphere wireframe ───────────────────────────────────────────

def _draw_sphere(ax, centre, radius, colour, alpha=0.35, lw=0.4):
    """Draw a low-resolution wireframe sphere at centre with given radius."""
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 12)
    x = radius * np.outer(np.cos(u), np.sin(v)) + centre[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + centre[1]
    z = radius * np.outer(np.ones_like(u), np.cos(v)) + centre[2]
    ax.plot_wireframe(x, y, z, color=colour, alpha=alpha, linewidth=lw, rcount=8, ccount=8)


# ─── per-charge-state evaluation and visualisation ───────────────────────────

def evaluate_and_visualise_charge(
    charge: int,
    records: list,
    state: dict,
    device,
    out_dir: Path,
    relax_steps: int,
    lr_relax: float,
) -> dict:
    """Build, relax, evaluate one charge state. Write XYZ, CSV, PNG."""
    import numpy as np
    from numpy.linalg import norm

    # Get DFT bond length for this charge state
    rec = next(r for r in records if r["charge"] == charge)
    coords = rec["coords"]
    r_bond = float(np.linalg.norm(np.array(coords[1]) - np.array(coords[0])))

    m, R = build_ag2(r_bond, charge, device)
    make_sanity_groups(m, "A")
    compatible_load_trainable_state(m, state, old_elements=["Ag"])
    relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)

    with torch.no_grad():
        E, info = m(R)
    bd = tensor_breakdown_to_float(info["breakdown"])

    # Carrier data
    act = m.active
    x      = act.x.detach().cpu().numpy()       # [Ne, 3] — carrier positions
    s      = act.s.detach().cpu().numpy()        # [Ne]    — widths
    q      = act.q.detach().cpu().numpy()        # [Ne]    — charges
    mobile = act.mobile.detach().cpu().numpy()   # [Ne]    — bool
    spin   = act.spin.detach().cpu().numpy()     # [Ne]    — ±1
    c1     = act.c1_effective.detach().cpu().numpy()  # [Ne, 3]
    C2     = act.C2.detach().cpu().numpy()       # [Ne, 3, 3]
    c0     = act.c0.detach().cpu().numpy()       # [Ne]
    type_id = act.carrier_type_id.detach().cpu().numpy()  # [Ne]
    names  = act.names

    # Ownership weights
    w = info["ownership"].detach().cpu().numpy()  # [Ne, N_atoms]
    N_atoms = R.shape[0]

    # ── Diagnostics ───────────────────────────────────────────────────────────
    Q_eff = info["Q_eff"].detach().cpu().numpy()
    E_offset = bd.get("E_carrier_offset", 0.0)
    label = _CHARGE_LABEL.get(charge, f"charge={charge:+d}")

    print(f"\n  {label}")
    print(f"    E_total          = {float(E):+.3f} kcal/mol")
    print(f"    E_carrier_offset = {E_offset:+.6f} kcal/mol")
    if charge == 0 and abs(E_offset) > 1e-9:
        print("    WARNING: neutral offset should be zero!")
    print(f"    Q_eff = {Q_eff}")
    if charge == -1:
        q_asym = abs(Q_eff[0] - Q_eff[1]) if len(Q_eff) >= 2 else 0.0
        print(f"    Q_eff asymmetry |Q0-Q1| = {q_asym:.4f} "
              f"({'OK' if q_asym < 0.3 else 'HIGH — check carrier delocalization'})")
        inj_e_idx = [i for i, n in enumerate(names) if n.startswith("injected_electron")]
        if inj_e_idx:
            r_nuc = np.linalg.norm(R.detach().cpu().numpy()[0] - x[inj_e_idx[0]])
            print(f"    injected electron r_nucleus[0] = {r_nuc:.3f} Å "
                  f"({'collapsed!' if r_nuc < 0.04 else 'OK'})")
    if charge == +1:
        inj_h_idx = [i for i, n in enumerate(names) if n.startswith("injected_hole")]
        if inj_h_idx:
            r_nuc = np.linalg.norm(R.detach().cpu().numpy()[0] - x[inj_h_idx[0]])
            print(f"    injected hole r_nucleus[0] = {r_nuc:.3f} Å")

    # ── Carrier CSV ───────────────────────────────────────────────────────────
    charge_str = {0: "neutral", -1: "anion", +1: "cation"}[charge]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"carriers_ag2_{charge_str}.csv"
    p_norms  = np.linalg.norm(c1, axis=-1)
    d_norms  = np.sqrt((C2 ** 2).sum(axis=(-1, -2)) / 2)  # Frobenius norm / sqrt(2)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["carrier_id", "name", "carrier_type", "q", "x", "y", "z",
                  "s", "mobile", "spin",
                  "p_norm", "d_norm",
                  "c0"]
        # Dynamic ownership columns
        for k in range(N_atoms):
            header.append(f"owner_atom_{k}_weight")
        writer.writerow(header)
        for i in range(len(names)):
            type_label = _TYPE_TO_LABEL.get(int(type_id[i]), "unknown")
            row = [i, names[i], type_label, float(q[i]),
                   float(x[i, 0]), float(x[i, 1]), float(x[i, 2]),
                   float(s[i]), bool(mobile[i]), int(spin[i]),
                   float(p_norms[i]), float(d_norms[i]),
                   float(c0[i])]
            for k in range(N_atoms):
                row.append(float(w[i, k]) if i < w.shape[0] and k < w.shape[1] else 0.0)
            writer.writerow(row)
    print(f"    Carrier CSV → {csv_path}")

    # ── XYZ file ──────────────────────────────────────────────────────────────
    xyz_path = out_dir / f"ag2_{charge_str}.xyz"
    R_np = R.detach().cpu().numpy()
    lines = []
    n_atoms = N_atoms + len(names)
    lines.append(str(n_atoms))
    lines.append(f"Ag2 {label} | E={float(E):+.3f} kcal/mol | E_offset={E_offset:+.4f}")
    for k in range(N_atoms):
        lines.append(f"Ag  {R_np[k,0]:12.6f}  {R_np[k,1]:12.6f}  {R_np[k,2]:12.6f}")
    # Carriers as pseudoatoms: injected_electron→Ne, hole→F, d_band→Xe, conduction→Kr
    pseudo = {CARRIER_TYPE_D_BAND: "Xe", CARRIER_TYPE_CONDUCTION: "Kr",
              CARRIER_TYPE_INJECTED_ELECTRON: "Ne", CARRIER_TYPE_INJECTED_HOLE: "F"}
    for i in range(len(names)):
        sym = pseudo.get(int(type_id[i]), "He")
        lines.append(f"{sym}  {x[i,0]:12.6f}  {x[i,1]:12.6f}  {x[i,2]:12.6f}")
    xyz_path.write_text("\n".join(lines) + "\n")
    print(f"    XYZ         → {xyz_path}")

    # ── 3D PNG plot ───────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(8, 7))
    ax  = fig.add_subplot(111, projection="3d")

    # Nuclei — large gray spheres
    for k in range(N_atoms):
        _draw_sphere(ax, R_np[k], radius=0.8, colour="silver", alpha=0.5, lw=0.6)
        ax.scatter(*R_np[k], s=300, c="gray", zorder=5, edgecolors="black", linewidths=0.5)
        ax.text(R_np[k,0], R_np[k,1], R_np[k,2]+0.6, f"Ag{k}", fontsize=7, ha="center")

    # Bond line
    if N_atoms == 2:
        ax.plot([R_np[0,0], R_np[1,0]], [R_np[0,1], R_np[1,1]],
                [R_np[0,2], R_np[1,2]], "k-", lw=1.5, alpha=0.4)

    # Carriers
    legend_handles = {}
    for i in range(len(names)):
        tid   = int(type_id[i])
        col   = _TYPE_TO_COLOUR.get(tid, "gray")
        label_str = _TYPE_TO_LABEL.get(tid, "other")
        r_disp = max(float(s[i]) * 0.5, 0.05)  # visual proxy sphere radius

        _draw_sphere(ax, x[i], radius=r_disp, colour=col, alpha=0.3)
        sc = ax.scatter(*x[i], s=80, c=col, zorder=10,
                        edgecolors="black", linewidths=0.3, label=label_str)
        if label_str not in legend_handles:
            legend_handles[label_str] = sc

        # p-vector arrow overlay (visual proxy — see note below)
        pn = p_norms[i]
        if pn > 1e-3:
            arrow_scale = min(pn * 0.5, 0.4)
            pdir = c1[i] / pn
            ax.quiver(*x[i], *(pdir * arrow_scale), color=col, arrow_length_ratio=0.3,
                      linewidth=0.8, alpha=0.7)

    ax.set_title(f"AURORA carrier geometry — {label}\n"
                 f"E_offset = {E_offset:+.4f} kcal/mol\n"
                 r"[visual proxy for anisotropic carrier shape — not exact decomposition]",
                 fontsize=9)
    ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("z (Å)")
    handles = list(legend_handles.values())
    labels  = list(legend_handles.keys())
    # Add nucleus handle
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                          markersize=10, label='Ag nucleus'))
    labels.append("Ag nucleus")
    ax.legend(handles=handles, labels=labels, loc="upper left", fontsize=8)

    png_path = out_dir / f"ag2_{charge_str}.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    PNG         → {png_path}")

    return {
        "charge": charge,
        "E_total": float(E),
        "E_carrier_offset": E_offset,
        "csv_path": str(csv_path),
        "xyz_path": str(xyz_path),
        "png_path": str(png_path),
    }


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--charge", default="all",
                    help="Charge state to visualise: 0, -1, +1, or 'all' (default)")
    ap.add_argument("--outdir", type=Path,
                    default=ROOT / "results" / "visuals" / "ag2")
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--device",      type=str,   default="auto")
    ap.add_argument("--smoke",       action="store_true",
                    help="Smoke test: run neutral only with 5 relax steps, write CSV only")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device:     {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output dir: {args.outdir}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state: dict = ckpt["trainable_state"]
    records = build_ag2_phaseA_records()

    # Choose charges
    if args.smoke:
        charges = [0]
        relax_steps = 5
    elif args.charge == "all":
        charges = [0, -1, +1]
        relax_steps = args.relax_steps
    else:
        charges = [int(args.charge)]
        relax_steps = args.relax_steps

    print("\nVisualising AURORA carrier geometry for Ag₂:")
    results = []
    for ch in charges:
        r = evaluate_and_visualise_charge(
            charge      = ch,
            records     = records,
            state       = state,
            device      = device,
            out_dir     = args.outdir,
            relax_steps = relax_steps if not args.smoke else 5,
            lr_relax    = args.lr_relax,
        )
        results.append(r)

    print(f"\nDone. Files written to {args.outdir}/")
    return results


if __name__ == "__main__":
    main()
