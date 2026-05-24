#!/usr/bin/env python3
"""Train/evaluate V2 TB metallic-response residuals on frozen AURORA energies."""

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
from aurora_tb_metallic_response import AuroraTBMetallicResponse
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
                base_E, _ = model(R)
            states[n][q] = {"R": R, "base_E": base_E.detach(), "charge": q}
    return states


def _state_correction(R, q, shell, metallic, mode):
    zero = R.sum() * 0.0
    E = zero
    if mode in {"shell", "combined"}:
        E = E + shell(R, charge=q)["E_tb_shell"]
    if mode in {"metallic", "combined"}:
        E = E + metallic(R, charge=q)["E_tb_metallic_response"]
    return E


def _metrics(states, shell, metallic, mode):
    rows = []
    losses = []
    for n, triplet in sorted(states.items()):
        energies = {}
        for q, state in triplet.items():
            energies[q] = state["base_E"] + _state_correction(state["R"], q, shell, metallic, mode)
        ea = energies[0] - energies[-1]
        ip = energies[+1] - energies[0]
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


def _params_for_mode(shell, metallic, mode):
    params = []
    if mode in {"shell", "combined"}:
        params += [shell.weights, shell.bias]
    if mode in {"metallic", "combined"}:
        params += [metallic.weights, metallic.bias]
    return params


def _mae(rows, key, lo=None, hi=None):
    vals = []
    for row in rows:
        n = int(row["n"])
        if lo is not None and n < lo:
            continue
        if hi is not None and n > hi:
            continue
        vals.append(abs(float(row[key].detach().cpu())))
    return sum(vals) / max(1, len(vals))


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["n", "EA_pred", "EA_ref", "EA_err", "IP_pred", "IP_ref", "IP_err"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (float(v.detach().cpu()) if torch.is_tensor(v) else v) for k, v in row.items()})


def _write_summary(path: Path, before_rows, after_rows, shell, metallic, args):
    lines = [
        "# V2 TB Metallic Response Trial Summary",
        "",
        f"- mode: `{args.mode}`",
        f"- checkpoint: `{args.checkpoint}`",
        f"- train sizes: Ag{args.n_min}-Ag{args.n_max}",
        f"- epochs: {args.epochs}",
        f"- lr: {args.lr}",
        f"- l2: {args.l2}",
        "",
        "| Metric | Before | After |",
        "|---|---:|---:|",
        f"| EA MAE Ag2-22 | {_mae(before_rows, 'EA_err'):.3f} | {_mae(after_rows, 'EA_err'):.3f} |",
        f"| IP MAE Ag2-22 | {_mae(before_rows, 'IP_err'):.3f} | {_mae(after_rows, 'IP_err'):.3f} |",
        f"| EA MAE Ag2-6 | {_mae(before_rows, 'EA_err', 2, 6):.3f} | {_mae(after_rows, 'EA_err', 2, 6):.3f} |",
        f"| IP MAE Ag2-6 | {_mae(before_rows, 'IP_err', 2, 6):.3f} | {_mae(after_rows, 'IP_err', 2, 6):.3f} |",
        f"| EA MAE Ag7-22 | {_mae(before_rows, 'EA_err', 7, 22):.3f} | {_mae(after_rows, 'EA_err', 7, 22):.3f} |",
        f"| IP MAE Ag7-22 | {_mae(before_rows, 'IP_err', 7, 22):.3f} | {_mae(after_rows, 'IP_err', 7, 22):.3f} |",
        "",
        "## Metallic Weights",
        "",
        "| Feature | Weight |",
        "|---|---:|",
    ]
    for name, val in zip(metallic.feature_names, metallic.weights.detach().cpu()):
        lines.append(f"| `{name}` | {float(val):+.6f} |")
    lines += ["", "## Shell Weights", "", "| Feature | Weight |", "|---|---:|"]
    for name, val in zip(shell.feature_names, shell.weights.detach().cpu()):
        lines.append(f"| `{name}` | {float(val):+.6f} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="V2 TB metallic-response comparison")
    ap.add_argument("--mode", choices=("shell", "metallic", "combined"), default="combined")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "results/ag_phaseA_multicluster.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v2_tb_metallic_response_trial")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-min", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=22)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = default_device(args.device)
    states = _build_states(args.n_min, args.n_max, args.checkpoint, device)
    shell = AuroraTBShell(device=device)
    metallic = AuroraTBMetallicResponse(tb=shell, device=device)
    opt = torch.optim.Adam(_params_for_mode(shell, metallic, args.mode), lr=args.lr)

    before_loss, before_rows = _metrics(states, shell, metallic, args.mode)
    print(f"V2 TB metallic-response {args.mode} trial: initial loss={float(before_loss.detach()):.6f}")
    epochs = 1 if args.dry_run else args.epochs
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = _metrics(states, shell, metallic, args.mode)
        reg = shell.weights.pow(2).mean() + metallic.weights.pow(2).mean()
        total = loss + args.l2 * reg
        total.backward()
        opt.step()
        if epoch == 1 or epoch == epochs or epoch % 100 == 0:
            print(f"  epoch {epoch:4d}  loss={float(loss.detach()):.6f}")

    after_loss, after_rows = _metrics(states, shell, metallic, args.mode)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "before.csv", before_rows)
    _write_csv(args.out_dir / "after.csv", after_rows)
    _write_summary(args.out_dir / "summary.md", before_rows, after_rows, shell, metallic, args)
    torch.save({
        "mode": args.mode,
        "shell_weights": shell.weights.detach().cpu(),
        "shell_bias": shell.bias.detach().cpu(),
        "metallic_weights": metallic.weights.detach().cpu(),
        "metallic_bias": metallic.bias.detach().cpu(),
        "args": vars(args),
    }, args.out_dir / "weights.pt")
    print(f"V2 TB metallic-response {args.mode} trial: final loss={float(after_loss.detach()):.6f}")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
