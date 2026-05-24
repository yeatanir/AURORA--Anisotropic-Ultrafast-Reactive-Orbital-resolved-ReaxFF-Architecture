#!/usr/bin/env python3
"""V2_Spline trial: frozen-backbone Ne spline residual fit.

This is intentionally not a promoted AURORA phase.  It tests whether a
carrier-type-aware Ne spline can reduce EA/IP residuals on top of an existing
frozen checkpoint without touching the baseline model.

Usage:
    python training/train_v2_spline_trial.py --epochs 25
    python training/train_v2_spline_trial.py --epochs 2 --dry-run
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
from aurora_spline import AuroraNESplineCorrection
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_phase_a_multicluster import build_agn, _init_master_state, _load_state_into_model


def _build_frozen_states(n_min: int, n_max: int, ckpt: Path, device):
    master = _init_master_state(ckpt, device)
    recs = build_cluster_records(n_min=n_min, n_max=n_max, charges=(0, +1, -1))
    records = {(r["n"], r["charge"]): r for r in recs if r["coords"] is not None}
    states = {}
    for n in range(n_min, n_max + 1):
        if not all((n, q) in records for q in (0, -1, +1)):
            continue
        states[n] = {}
        for q in (0, -1, +1):
            model, R = build_agn(records[(n, q)]["coords"], q, device)
            _load_state_into_model(model, master)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                base_E, _ = model(R)
            states[n][q] = {
                "model": model,
                "R": R,
                "base_E": base_E.detach(),
            }
    return states


def _spline_energy(spline: AuroraNESplineCorrection, state: dict) -> torch.Tensor:
    model = state["model"]
    active = model.active
    return spline(
        state["R"],
        active.x,
        active.c0,
        active.c1_effective,
        active.C2,
        active.carrier_type_id,
    )["E_ne_spline"]


def _predict_for_n(spline: AuroraNESplineCorrection, states_n: dict):
    energies = {}
    for q, state in states_n.items():
        energies[q] = state["base_E"] + _spline_energy(spline, state)
    ea = energies[0] - energies[-1]
    ip = energies[+1] - energies[0]
    return ea, ip, energies


def _metrics(spline: AuroraNESplineCorrection, states: dict):
    rows = []
    losses = []
    for n, states_n in sorted(states.items()):
        ea, ip, _ = _predict_for_n(spline, states_n)
        ea_ref = torch.tensor(float(ea_kcal(n)), dtype=ea.dtype, device=ea.device)
        ip_ref = torch.tensor(float(ip_kcal(n)), dtype=ip.dtype, device=ip.device)
        ea_err = ea - ea_ref
        ip_err = ip - ip_ref
        rows.append({
            "n": n,
            "EA_pred": ea,
            "EA_ref": ea_ref,
            "EA_err": ea_err,
            "IP_pred": ip,
            "IP_ref": ip_ref,
            "IP_err": ip_err,
        })
        losses.append((ea_err / 20.0).pow(2) + (ip_err / 20.0).pow(2))
    loss = torch.stack(losses).mean() if losses else torch.tensor(0.0)
    return loss, rows


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["n", "EA_pred", "EA_ref", "EA_err", "IP_pred", "IP_ref", "IP_err"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: (float(v.detach().cpu()) if torch.is_tensor(v) else v)
                for k, v in row.items()
            })


def _write_summary(path: Path, before_rows: list[dict], after_rows: list[dict], args):
    def mae(rows, key):
        return sum(abs(float(r[key].detach().cpu())) for r in rows) / max(1, len(rows))

    lines = [
        "# V2_Spline Trial Summary",
        "",
        "Experimental Ne spline correction on a frozen AURORA checkpoint.",
        "",
        f"- checkpoint: `{args.checkpoint}`",
        f"- train sizes: Ag{args.n_min}-Ag{args.n_max}",
        f"- epochs: {args.epochs}",
        f"- n_basis: {args.n_basis}",
        f"- lr: {args.lr}",
        "",
        "| Metric | Before | After |",
        "|---|---:|---:|",
        f"| EA MAE | {mae(before_rows, 'EA_err'):.3f} | {mae(after_rows, 'EA_err'):.3f} |",
        f"| IP MAE | {mae(before_rows, 'IP_err'):.3f} | {mae(after_rows, 'IP_err'):.3f} |",
        "",
        "This is not a promoted phase. It only tests whether smooth Ne residual",
        "capacity helps the frozen backbone.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="V2_Spline frozen-backbone Ne trial")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "results/ag_phaseA_multicluster.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v2_spline_trial")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-min", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--n-basis", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = default_device(args.device)
    states = _build_frozen_states(args.n_min, args.n_max, args.checkpoint, device)
    if not states:
        raise RuntimeError("no complete neutral/anion/cation cluster triplets found")

    spline = AuroraNESplineCorrection(n_basis=args.n_basis, r_min=0.0, r_max=6.0, device=device)
    opt = torch.optim.Adam([spline.coeff], lr=args.lr)

    before_loss, before_rows = _metrics(spline, states)
    print(f"V2_Spline trial: initial loss={float(before_loss.detach()):.6f}")

    epochs = 1 if args.dry_run else args.epochs
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = _metrics(spline, states)
        # Light smoothness regularization across adjacent basis coefficients.
        d2 = spline.coeff[:, :, 2:] - 2.0 * spline.coeff[:, :, 1:-1] + spline.coeff[:, :, :-2]
        total = loss + 1e-4 * d2.pow(2).mean()
        total.backward()
        opt.step()
        if epoch == 1 or epoch == epochs or epoch % 10 == 0:
            print(f"  epoch {epoch:4d}  loss={float(loss.detach()):.6f}")

    after_loss, after_rows = _metrics(spline, states)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "before.csv", before_rows)
    _write_csv(args.out_dir / "after.csv", after_rows)
    _write_summary(args.out_dir / "summary.md", before_rows, after_rows, args)
    torch.save({"coeff": spline.coeff.detach().cpu(), "args": vars(args)}, args.out_dir / "ne_spline_coeff.pt")

    print(f"V2_Spline trial: final loss={float(after_loss.detach()):.6f}")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
