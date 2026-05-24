#!/usr/bin/env python3
"""V2_TB_Shell trial: frozen-backbone charge-aware TB shell fit.

Fits only `model.tb_shell.weights` and `model.tb_shell.bias` on top of frozen
AURORA state energies. This tests whether explicit MO filling features fix the
Ag2/Ag3 parity problem better than smooth spline residuals.

Usage:
    python training/train_v2_tb_shell_trial.py --epochs 1000
    python training/train_v2_tb_shell_trial.py --epochs 2 --dry-run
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
from aurora_tb_shell import AuroraTBShell
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_phase_a_multicluster import build_agn, _init_master_state, _load_state_into_model


def _build_states(n_min: int, n_max: int, ckpt: Path, device):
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
                base_E, info = model(R)
            states[n][q] = {
                "R": R,
                "charge": q,
                "base_E": base_E.detach(),
                "bo_full": info["host"].get("bo_full", None).detach(),
                "Q_eff": info.get("Q_eff", None).detach(),
            }
    return states


def _predict_for_n(tb: AuroraTBShell, states_n: dict, tb_bo_mode: str = "off", tb_qeff_mode: str = "off"):
    energies = {}
    for q, state in states_n.items():
        energies[q] = state["base_E"] + tb(
            state["R"],
            charge=q,
            bo_full=state.get("bo_full", None),
            Q_eff=state.get("Q_eff", None),
            bo_mode=tb_bo_mode,
            qeff_mode=tb_qeff_mode,
        )["E_tb_shell"]
    ea = energies[0] - energies[-1]
    ip = energies[+1] - energies[0]
    return ea, ip, energies


def _metrics(tb: AuroraTBShell, states: dict, tb_bo_mode: str = "off", tb_qeff_mode: str = "off"):
    rows = []
    losses = []
    for n, states_n in sorted(states.items()):
        ea, ip, _ = _predict_for_n(tb, states_n, tb_bo_mode=tb_bo_mode, tb_qeff_mode=tb_qeff_mode)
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
        losses.append((ea_err / 10.0).pow(2) + (ip_err / 10.0).pow(2))
    return torch.stack(losses).mean(), rows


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


def _mae(rows, key: str) -> float:
    return sum(abs(float(r[key].detach().cpu())) for r in rows) / max(1, len(rows))


def _write_summary(path: Path, before_rows: list[dict], after_rows: list[dict], tb: AuroraTBShell, args):
    lines = [
        "# V2_TB_Shell Trial Summary",
        "",
        "Frozen-backbone charge-aware tight-binding shell fit.",
        "",
        f"- checkpoint: `{args.checkpoint}`",
        f"- train sizes: Ag{args.n_min}-Ag{args.n_max}",
        f"- epochs: {args.epochs}",
        f"- lr: {args.lr}",
        f"- l2: {args.l2}",
        f"- tb_bo_mode: `{args.tb_bo_mode}`",
        f"- tb_qeff_mode: `{args.tb_qeff_mode}`",
        "",
        "| Metric | Before | After |",
        "|---|---:|---:|",
        f"| EA MAE | {_mae(before_rows, 'EA_err'):.3f} | {_mae(after_rows, 'EA_err'):.3f} |",
        f"| IP MAE | {_mae(before_rows, 'IP_err'):.3f} | {_mae(after_rows, 'IP_err'):.3f} |",
        "",
        "## Learned Weights",
        "",
        "| Feature | Weight |",
        "|---|---:|",
    ]
    weights = tb.weights.detach().cpu()
    for name, value in zip(tb.feature_names, weights):
        lines.append(f"| `{name}` | {float(value):+.6f} |")
    lines.append(f"| `bias` | {float(tb.bias.detach().cpu()):+.6f} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="V2_TB_Shell frozen-backbone trial")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "results/ag_phaseA_multicluster.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v2_tb_shell_trial")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-min", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--tb-bo-mode", choices=("off", "detached", "full"), default="off",
                    help="Use host ReaxFF bond order in TB hopping. Use detached for frozen-backbone ablations.")
    ap.add_argument("--tb-qeff-mode", choices=("off", "detached"), default="off",
                    help="Use detached effective atomic charge in TB onsite shifts.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = default_device(args.device)
    states = _build_states(args.n_min, args.n_max, args.checkpoint, device)
    if not states:
        raise RuntimeError("no complete neutral/anion/cation triplets found")

    tb = AuroraTBShell(device=device)
    opt = torch.optim.Adam([tb.weights, tb.bias], lr=args.lr)
    before_loss, before_rows = _metrics(tb, states, tb_bo_mode=args.tb_bo_mode, tb_qeff_mode=args.tb_qeff_mode)
    print(f"V2_TB_Shell trial: initial loss={float(before_loss.detach()):.6f}")

    epochs = 1 if args.dry_run else args.epochs
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = _metrics(tb, states, tb_bo_mode=args.tb_bo_mode, tb_qeff_mode=args.tb_qeff_mode)
        total = loss + args.l2 * tb.weights.pow(2).mean()
        total.backward()
        opt.step()
        if epoch == 1 or epoch == epochs or epoch % 100 == 0:
            print(f"  epoch {epoch:4d}  loss={float(loss.detach()):.6f}")

    after_loss, after_rows = _metrics(tb, states, tb_bo_mode=args.tb_bo_mode, tb_qeff_mode=args.tb_qeff_mode)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "before.csv", before_rows)
    _write_csv(args.out_dir / "after.csv", after_rows)
    _write_summary(args.out_dir / "summary.md", before_rows, after_rows, tb, args)
    torch.save({
        "weights": tb.weights.detach().cpu(),
        "bias": tb.bias.detach().cpu(),
        "feature_names": tb.feature_names,
        "args": vars(args),
    }, args.out_dir / "tb_shell_weights.pt")
    print(f"V2_TB_Shell trial: final loss={float(after_loss.detach()):.6f}")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
