#!/usr/bin/env python3
"""Check force smoothness for host-aware TB bond-order coupling.

This diagnostic loads a trained V2 TB-shell residual and evaluates the TB-only
energy/force along an Ag2 bond stretch with live ReaxFF-lite bond order passed
to the TB Hamiltonian in ``bo_mode="full"``.

It is intentionally a diagnostic, not a training script.  Detached BO can be
useful for fitting single-point residuals, but only full BO gives forces that
are the gradient of the TB energy.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device
from train_phase_a_multicluster import build_agn, _init_master_state, _load_state_into_model


def _load_tb_weights(model, weights_path: Path, device):
    state = torch.load(weights_path, map_location=device, weights_only=False)
    with torch.no_grad():
        if "weights" in state:
            model.tb_shell.weights.copy_(state["weights"].to(device))
            model.tb_shell.bias.copy_(state["bias"].to(device))
        elif "shell_weights" in state:
            model.tb_shell.weights.copy_(state["shell_weights"].to(device))
            model.tb_shell.bias.copy_(state["shell_bias"].to(device))
        else:
            raise ValueError(f"unrecognized TB weights file: {weights_path}")


def _ag2_coords(distance: float):
    half = 0.5 * float(distance)
    return [[0.0, 0.0, -half], [0.0, 0.0, half]]


def evaluate_distance(distance: float, charge: int, master, weights_path: Path, device):
    model, R0 = build_agn(_ag2_coords(distance), charge, device)
    _load_state_into_model(model, master)
    _load_tb_weights(model, weights_path, device)
    for p in model.parameters():
        p.requires_grad_(False)
    R = R0.detach().clone().requires_grad_(True)
    _, info = model(R, enable_tb_shell=False)
    tb = model.tb_shell(
        R,
        charge=charge,
        bo_full=info["host"]["bo_full"],
        Q_eff=info["Q_eff"],
        bo_mode="full",
        qeff_mode="off",
    )
    E = tb["E_tb_shell"]
    grad = torch.autograd.grad(E, R, create_graph=False)[0]
    force = -grad
    axial_force = 0.5 * (force[1, 2] - force[0, 2])
    bo01 = info["host"]["bo_full"][0, 1]
    return {
        "r": float(distance),
        "E_tb_shell": float(E.detach().cpu()),
        "F_axial": float(axial_force.detach().cpu()),
        "bo01": float(bo01.detach().cpu()),
        "gap_eV": float(tb["info"]["gap_eV"]),
        "frontier_ipr": float(tb["info"]["frontier_ipr"]),
        "dos_proxy": float(tb["info"]["dos_proxy"]),
    }


def _write_summary(path: Path, rows: list[dict], args):
    forces = [r["F_axial"] for r in rows]
    jumps = [abs(b - a) for a, b in zip(forces, forces[1:])]
    max_jump = max(jumps) if jumps else 0.0
    max_force = max(abs(f) for f in forces) if forces else 0.0
    lines = [
        "# V2 TB BO Force Smoothness",
        "",
        "TB-only Ag2 bond-stretch diagnostic with live host BO gradients.",
        "",
        f"- checkpoint: `{args.checkpoint}`",
        f"- tb weights: `{args.weights}`",
        f"- charge: `{args.charge}`",
        f"- r range: {args.r_min:.3f}-{args.r_max:.3f} A",
        f"- points: {args.points}",
        "",
        f"- max |F_axial|: {max_force:.6f} kcal/mol/A",
        f"- max adjacent |delta F_axial|: {max_jump:.6f} kcal/mol/A",
        "",
        "| r | E_tb_shell | F_axial | BO01 | gap_eV | frontier_ipr | dos_proxy |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['r']:.4f} | {row['E_tb_shell']:+.6f} | {row['F_axial']:+.6f} "
            f"| {row['bo01']:.6f} | {row['gap_eV']:.6f} | {row['frontier_ipr']:.6f} "
            f"| {row['dos_proxy']:.6f} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="V2 TB BO force smoothness diagnostic")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "results/ag_phaseA_multicluster.pt")
    ap.add_argument("--weights", type=Path, default=ROOT / "runs/v2_tb_shell_bo_detached_ag2_22/tb_shell_weights.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v2_tb_bo_force_smoothness")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--r-min", type=float, default=2.2)
    ap.add_argument("--r-max", type=float, default=7.0)
    ap.add_argument("--points", type=int, default=97)
    args = ap.parse_args()

    device = default_device(args.device)
    master = _init_master_state(args.checkpoint, device)
    distances = torch.linspace(args.r_min, args.r_max, args.points).tolist()
    rows = [evaluate_distance(r, args.charge, master, args.weights, device) for r in distances]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "ag2_stretch.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    _write_summary(args.out_dir / "summary.md", rows, args)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
