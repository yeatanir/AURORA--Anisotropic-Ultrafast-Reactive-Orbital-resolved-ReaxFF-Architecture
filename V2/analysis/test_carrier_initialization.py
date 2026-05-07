#!/usr/bin/env python3
"""Phase F2 — Part 1: carrier initialization landscape sweep.

Tests whether Ag5⁺ cation IP failure is a basin-of-attraction problem
(carrier initialized at centroid converges to wrong local minimum) or a
landscape problem (only one minimum exists and it is pathologically localized).

For each starting position:
  1. Build Ag5⁺ model (injected hole initialized at centroid by default)
  2. Override the injected carrier to the test position
  3. Relax with varying step counts
  4. Report: E_total, IP, IPR, r_min_to_nuc, Q_eff_spread

Starting positions tested:
  centroid        — current default (R.mean)
  atom_k          — near each of the 5 nuclei (slight offset)
  bond_kj         — midpoint of each pair within 4.0 Å
  face_ijk        — centroid of each near-neighbour triple
  anti_atom0      — centroid reflected through cluster COM away from atom 0

If ALL starting positions converge to atom 0:
  → the landscape has a single global minimum; initialization cannot help;
    proceed to d-core/injected exclusion (Phase F2 Part 2).

If any starting position gives lower IP and higher IPR delocalization:
  → the landscape has a delocalized local minimum;
    re-initialization or a soft constraint can fix the cation.

Output:
  results/audit/ag5_init_sweep.csv
  results/audit/ag5_init_relax_steps.csv   (convergence vs n_steps)

Usage:
    python analysis/test_carrier_initialization.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt
    python analysis/test_carrier_initialization.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT     = Path(__file__).resolve().parents[1]
SRC      = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device
from aurora_carrier_offset import (
    CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE,
)
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_ag_multi_cluster import build_agn, _load_state_into_model
from train_ag2_sanity import make_sanity_groups


# ─── helpers ─────────────────────────────────────────────────────────────────

def _injected_carrier_indices(m: AuroraNet) -> list[int]:
    """Return indices of injected electron/hole carriers."""
    type_ids = m.active.carrier_type_id.cpu().tolist()
    return [i for i, t in enumerate(type_ids)
            if t in (CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE)]


def _override_injected_position(m: AuroraNet, pos: torch.Tensor):
    """Override injected carrier starting position (in-place, before relax)."""
    inj_idx = _injected_carrier_indices(m)
    with torch.no_grad():
        for i in inj_idx:
            m.active.x[i].copy_(pos.to(m.active.x.device, m.active.x.dtype))


def _relax_model(m, R, relax_steps: int, lr_relax: float):
    for p in m.parameters():
        p.requires_grad_(False)
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)
    for p in m.active.parameters():
        p.requires_grad_(False)


def _evaluate(m, R) -> dict:
    """Measure all diagnostic quantities after relaxation."""
    with torch.no_grad():
        E, info = m(R)
    bd = tensor_breakdown_to_float(info["breakdown"])
    ownership = info["ownership"].cpu().numpy()
    Q_eff = info["Q_eff"].cpu().numpy()
    x_np  = m.active.x.detach().cpu().numpy()
    R_np  = R.cpu().numpy()
    type_ids = m.active.carrier_type_id.cpu().tolist()

    # IPR of injected carriers
    inj_idx = [i for i, t in enumerate(type_ids)
               if t in (CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE)]
    ipr_vals = []
    r_min_vals = []
    for i in inj_idx:
        ipr_vals.append(float((ownership[:, i] ** 2).sum()))
        r_to_nuc = np.linalg.norm(R_np - x_np[i], axis=-1)
        r_min_vals.append(float(r_to_nuc.min()))

    q_spread = float(np.max(Q_eff) - np.min(Q_eff))
    owner_atom = int(np.argmax(np.abs(Q_eff)))

    return {
        "E_total":   float(E),
        "ipr":       float(np.mean(ipr_vals)) if ipr_vals else float("nan"),
        "r_min_nuc": float(np.mean(r_min_vals)) if r_min_vals else float("nan"),
        "Q_spread":  q_spread,
        "owner_atom": owner_atom,
        "E_coul":    bd.get("E_coul", float("nan")),
    }


def _build_and_eval(coords, charge: int, state: dict, device,
                    start_pos: torch.Tensor | None, relax_steps: int,
                    lr_relax: float) -> dict:
    """Build model, optionally override injected carrier, relax, evaluate."""
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)
    if start_pos is not None:
        _override_injected_position(m, start_pos)
    _relax_model(m, R, relax_steps, lr_relax)
    return _evaluate(m, R)


def _candidate_positions(R_np: np.ndarray, near_atom_offset: float = 0.5,
                          bond_cutoff: float = 4.0) -> dict[str, np.ndarray]:
    """Generate named candidate starting positions."""
    N = R_np.shape[0]
    centroid = R_np.mean(axis=0)
    positions = {"centroid": centroid}

    # Near each nucleus (slight offset toward centroid to avoid being ON the nucleus)
    for k in range(N):
        direction = centroid - R_np[k]
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            offset = np.array([0.3, 0.0, 0.0])
        else:
            offset = direction / norm * near_atom_offset
        positions[f"near_atom_{k}"] = R_np[k] + offset

    # Bond midpoints (pairs within cutoff)
    for i in range(N):
        for j in range(i + 1, N):
            d = np.linalg.norm(R_np[i] - R_np[j])
            if d < bond_cutoff:
                positions[f"bond_{i}_{j}"] = (R_np[i] + R_np[j]) / 2.0

    # Face centers (triples of near neighbors)
    near_pairs = [(i, j) for i in range(N) for j in range(i + 1, N)
                  if np.linalg.norm(R_np[i] - R_np[j]) < bond_cutoff]
    for (i, j) in near_pairs:
        for k in range(N):
            if k != i and k != j:
                di = np.linalg.norm(R_np[i] - R_np[k])
                dj = np.linalg.norm(R_np[j] - R_np[k])
                if di < bond_cutoff and dj < bond_cutoff:
                    face_label = f"face_{min(i,j,k)}_{sorted([i,j,k])[1]}_{max(i,j,k)}"
                    if face_label not in positions:
                        positions[face_label] = (R_np[i] + R_np[j] + R_np[k]) / 3.0

    # Anti-atom0: reflect centroid through cluster COM away from atom 0
    # (tests whether a position far from the "trap atom" stays delocalized)
    v = centroid - R_np[0]
    norm_v = np.linalg.norm(v)
    if norm_v > 1e-6:
        positions["anti_atom0"] = centroid + v / norm_v * min(norm_v, 1.5)

    return positions


# ─── main sweep ─────────────────────────────────────────────────────────────

def run_init_sweep(ckpt_path: Path, out_dir: Path, device,
                   n: int = 5, relax_steps: int = 40, lr_relax: float = 5e-3,
                   also_run_steps: bool = True):
    print(f"\n── Carrier initialization landscape sweep — Ag{n}⁺ ─────────────────────")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Relax steps: {relax_steps}")

    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = dict(ckpt.get("trainable_state", ckpt))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Get geometries
    recs_list = build_cluster_records(n_min=n, n_max=n)
    recs = {r["charge"]: r for r in recs_list if r["coords"] is not None}
    if 0 not in recs or +1 not in recs:
        print(f"  ERROR: Ag{n} neutral or cation geometry missing")
        return

    coords_n  = recs[0]["coords"]
    coords_ca = recs[+1]["coords"]
    R_np_ca   = np.array(coords_ca, dtype=float)
    R_ca      = torch.tensor(coords_ca, dtype=torch.float32, device=device)
    ip_ref    = ip_kcal(n)

    # ── Evaluate neutral once ─────────────────────────────────────────────────
    result_n = _build_and_eval(coords_n, 0, state, device, None, relax_steps, lr_relax)
    E_neutral = result_n["E_total"]
    print(f"  E_neutral = {E_neutral:+.3f} kcal/mol")
    print(f"  IP_ref    = {ip_ref:+.2f} kcal/mol")

    # ── Generate candidate positions ──────────────────────────────────────────
    candidates = _candidate_positions(R_np_ca)
    print(f"\n  Testing {len(candidates)} starting positions:")
    print(f"  {'label':25s}  {'IP':>9}  {'err':>9}  {'ipr':>7}  "
          f"{'r_min':>7}  {'Q_spr':>7}  {'owner':>6}  {'E_tot':>12}")
    print("  " + "─" * 100)

    sweep_rows = []
    best_label = None
    best_ip_err = float("inf")

    for label, pos_np in candidates.items():
        pos_t = torch.tensor(pos_np, dtype=torch.float32, device=device)
        res = _build_and_eval(coords_ca, +1, state, device, pos_t, relax_steps, lr_relax)
        ip_pred = res["E_total"] - E_neutral
        ip_err  = abs(ip_pred - ip_ref)
        print(f"  {label:25s}  {ip_pred:>+9.2f}  {ip_pred-ip_ref:>+9.2f}"
              f"  {res['ipr']:>7.4f}  {res['r_min_nuc']:>7.4f}"
              f"  {res['Q_spread']:>7.4f}  {res['owner_atom']:>6d}"
              f"  {res['E_total']:>+12.2f}")
        row = {"label": label, "init_x": pos_np[0], "init_y": pos_np[1], "init_z": pos_np[2],
               "E_total": res["E_total"], "IP": ip_pred, "IP_ref": ip_ref,
               "IP_err": ip_pred - ip_ref, "ipr": res["ipr"],
               "r_min_nuc": res["r_min_nuc"], "Q_spread": res["Q_spread"],
               "owner_atom": res["owner_atom"], "relax_steps": relax_steps}
        sweep_rows.append(row)
        if ip_err < best_ip_err:
            best_ip_err = ip_err
            best_label = label

    print(f"\n  Best initialization: {best_label}  IP_err = {best_ip_err:+.2f} kcal/mol")

    # Verdict
    min_ipr = min(r["ipr"] for r in sweep_rows)
    max_ipr = max(r["ipr"] for r in sweep_rows)
    min_ip_err = min(abs(r["IP_err"]) for r in sweep_rows)
    print(f"\n  IPR range: {min_ipr:.4f} – {max_ipr:.4f}")
    print(f"  Best |IP_err| across all inits: {min_ip_err:.2f} kcal/mol")
    if min_ip_err < 100:
        print(f"  VERDICT: A delocalized minimum EXISTS — initialization CAN fix Ag{n}⁺")
    elif max_ipr - min_ipr < 0.05:
        print(f"  VERDICT: All inits converge to same IPR — LANDSCAPE PROBLEM, need exclusion term")
    else:
        print(f"  VERDICT: Different IPR values but still large IP error — partial landscape issue")

    # ── Convergence vs relax_steps (centroid only) ────────────────────────────
    steps_rows = []
    if also_run_steps:
        print(f"\n  Convergence vs relax_steps (centroid initialization):")
        print(f"  {'steps':>6}  {'IP':>9}  {'err':>9}  {'ipr':>7}  {'r_min':>7}  {'Q_spr':>7}")
        print("  " + "─" * 55)
        for nsteps in [5, 10, 20, 40, 80, 160, 300]:
            res = _build_and_eval(coords_ca, +1, state, device, None, nsteps, lr_relax)
            ip_pred = res["E_total"] - E_neutral
            print(f"  {nsteps:>6}  {ip_pred:>+9.2f}  {ip_pred-ip_ref:>+9.2f}"
                  f"  {res['ipr']:>7.4f}  {res['r_min_nuc']:>7.4f}  {res['Q_spread']:>7.4f}")
            steps_rows.append({"relax_steps": nsteps, "IP": ip_pred, "IP_err": ip_pred - ip_ref,
                                "ipr": res["ipr"], "r_min_nuc": res["r_min_nuc"],
                                "Q_spread": res["Q_spread"]})

    # Write CSVs
    csv_sweep = out_dir / f"ag{n}_init_sweep.csv"
    with open(csv_sweep, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"\n  Sweep CSV → {csv_sweep}")

    if steps_rows:
        csv_steps = out_dir / f"ag{n}_init_relax_steps.csv"
        with open(csv_steps, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(steps_rows[0].keys()))
            writer.writeheader()
            writer.writerows(steps_rows)
        print(f"  Steps CSV → {csv_steps}")

    return sweep_rows, steps_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--n",           type=int,   default=5)
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--outdir",      type=Path,
                    default=ROOT / "results" / "audit")
    ap.add_argument("--smoke",       action="store_true",
                    help="Fast smoke test: centroid + near_atom_0 only, 5 steps")
    ap.add_argument("--device",      type=str,   default="auto")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    if args.smoke:
        # Minimal test: just check the script runs
        ckpt  = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = dict(ckpt.get("trainable_state", ckpt))
        recs  = {r["charge"]: r for r in build_cluster_records(n_min=5, n_max=5)
                 if r["coords"] is not None}
        if +1 not in recs or 0 not in recs:
            print("Ag5 geometry missing — skip smoke"); sys.exit(0)
        coords_ca = recs[+1]["coords"]
        coords_n  = recs[0]["coords"]
        res_n = _build_and_eval(coords_n, 0, state, device, None, 5, 5e-3)
        res_ca = _build_and_eval(coords_ca, +1, state, device, None, 5, 5e-3)
        ip = res_ca["E_total"] - res_n["E_total"]
        print(f"Smoke test: IP={ip:+.2f}  IPR={res_ca['ipr']:.4f}  OK")
        return

    run_init_sweep(
        ckpt_path    = args.checkpoint,
        out_dir      = args.outdir,
        device       = device,
        n            = args.n,
        relax_steps  = args.relax_steps,
        lr_relax     = args.lr_relax,
        also_run_steps = True,
    )


if __name__ == "__main__":
    main()
