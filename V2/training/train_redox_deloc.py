#!/usr/bin/env python3
"""Phase F — Train IPR delocalization coefficients a_e and a_h.

Trains only a_e and a_h (physical IPR penalty coefficients) in
AuroraRedoxDelocalization.  All Phase D checkpoint parameters are frozen.

Why finite differences (not autograd):
  The delocalization penalty changes the ENERGY LANDSCAPE, so carrier positions
  change after re-relaxation.  The autograd gradient dL/d(a) holds positions
  fixed (treating relaxed positions as constants) — this gives the WRONG sign
  for a_h on Ag5 cation (penalty adds energy, but re-relaxation removes MORE
  energy by moving the hole outward).  Finite differences in physical space
  capture the full effect including re-relaxation, at the cost of 2 extra
  forward passes per parameter per step.

Failure modes logged:
  - gradient sign flip between same/different cluster sizes
  - a_e or a_h diverging (clamped at MAX_A)
  - Ag2 EA/IP degrading while Ag5 improves (structural tension)

Output:
    results/ag_phaseF_deloc.pt  — checkpoint with trained a_e, a_h
    results/ag_phaseF_deloc.csv — training log

Usage:
    python training/train_redox_deloc.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --epochs 40 --lr 3.0 --fd-delta 0.5
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT     = Path(__file__).resolve().parents[1]
SRC      = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_ag_multi_cluster import build_agn, _load_state_into_model
from train_ag2_sanity import make_sanity_groups

TRAIN_SIZES = [2, 3, 4, 5, 6]
SCALE       = 20.0      # kcal/mol normalisation
MAX_A       = 500.0     # hard clamp on physical a_e / a_h


# ─── core evaluation ─────────────────────────────────────────────────────────

def _relax(m, R, relax_steps: int, lr_relax: float):
    for p in m.parameters():
        p.requires_grad_(False)
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)
    for p in m.active.parameters():
        p.requires_grad_(False)


def _set_deloc_coeffs(m: AuroraNet, a_e: float, a_h: float):
    """Write physical a_e, a_h into the model's delocalization raw params."""
    def inv_sp(x: float) -> float:
        import math
        if x <= 1e-8:
            return -20.0
        return math.log(math.exp(x) - 1.0)
    with torch.no_grad():
        m.redox_deloc.raw_a_e.fill_(inv_sp(a_e))
        m.redox_deloc.raw_a_h.fill_(inv_sp(a_h))


def eval_E(n: int, charge: int, coords, base_state: dict,
           a_e: float, a_h: float, device,
           relax_steps: int, lr_relax: float) -> float | None:
    """Build Ag_n[charge], set delocalization coeffs, relax, return E_total."""
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, base_state)
    _set_deloc_coeffs(m, a_e, a_h)
    _relax(m, R, relax_steps, lr_relax)
    with torch.no_grad():
        E, info = m(R)
    val = float(E)
    if not torch.isfinite(torch.tensor(val)):
        return None
    return val


def compute_loss(records: dict, base_state: dict, a_e: float, a_h: float,
                 device, relax_steps: int, lr_relax: float
                 ) -> tuple[float, dict]:
    """Evaluate total EA/IP loss for all training clusters.

    Returns (loss, results_dict).
    """
    total_loss = 0.0
    results: dict[int, dict] = {}

    for n in TRAIN_SIZES:
        es: dict[int, float] = {}
        ok = True
        for ch in [0, -1, +1]:
            if (n, ch) not in records:
                ok = False; break
            coords = records[(n, ch)]["coords"]
            E = eval_E(n, ch, coords, base_state, a_e, a_h,
                       device, relax_steps, lr_relax)
            if E is None:
                ok = False; break
            es[ch] = E
        if not ok:
            continue

        EA = es[0] - es[-1]
        IP = es[+1] - es[0]
        ea_ref = ea_kcal(n)
        ip_ref = ip_kcal(n)
        L = ((EA - ea_ref) / SCALE) ** 2 + ((IP - ip_ref) / SCALE) ** 2
        total_loss += L
        results[n] = {"EA": EA, "IP": IP, "EA_ref": ea_ref, "IP_ref": ip_ref, "L": L}

    return total_loss, results


# ─── main training loop ───────────────────────────────────────────────────────

def run_phase_F(
    ckpt_path: Path,
    out_ckpt: Path,
    device,
    n_epochs: int = 40,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
    lr: float = 3.0,
    fd_delta: float = 0.5,
    eval_every: int = 5,
):
    print(f"\n── Phase F — Redox delocalization training (finite-difference) ──────────")
    print(f"  Checkpoint:  {ckpt_path}")
    print(f"  Epochs: {n_epochs}  LR: {lr}  FD delta: {fd_delta}")

    ckpt       = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_state = dict(ckpt.get("trainable_state", ckpt))

    all_records = build_cluster_records(n_min=min(TRAIN_SIZES), n_max=max(TRAIN_SIZES))
    records = {(r["n"], r["charge"]): r for r in all_records if r["coords"] is not None}

    # Physical-space initialization: start slightly above zero
    a_e = 0.1
    a_h = 0.1

    log_rows: list[dict] = []

    for epoch in range(1, n_epochs + 1):
        # ── Evaluate at current (a_e, a_h) ────────────────────────────────────
        L0, results = compute_loss(records, base_state, a_e, a_h,
                                    device, relax_steps, lr_relax)

        # ── Finite-difference gradient ─────────────────────────────────────────
        L_ae, _ = compute_loss(records, base_state, a_e + fd_delta, a_h,
                                device, relax_steps, lr_relax)
        L_ah, _ = compute_loss(records, base_state, a_e, a_h + fd_delta,
                                device, relax_steps, lr_relax)

        grad_ae = (L_ae - L0) / fd_delta
        grad_ah = (L_ah - L0) / fd_delta

        # ── SGD update in physical space ───────────────────────────────────────
        a_e = max(0.0, a_e - lr * grad_ae)
        a_h = max(0.0, a_h - lr * grad_ah)
        a_e = min(a_e, MAX_A)
        a_h = min(a_h, MAX_A)

        should_print = (epoch == 1 or epoch % eval_every == 0 or epoch == n_epochs)
        if should_print:
            print(f"\n  Epoch {epoch:3d}/{n_epochs}  loss={L0:.4f}"
                  f"  a_e={a_e:.4f}  a_h={a_h:.4f}"
                  f"  grad_ae={grad_ae:+.4f}  grad_ah={grad_ah:+.4f}")
            print(f"    {'n':>3}  {'EA':>9}  {'EA_ref':>9}  {'EA_err':>9}"
                  f"  {'IP':>9}  {'IP_ref':>9}  {'IP_err':>9}  {'L_n':>8}")
            for n in TRAIN_SIZES:
                r = results.get(n)
                if r is None:
                    continue
                print(f"    {n:>3}  {r['EA']:>+9.2f}  {r['EA_ref']:>+9.2f}"
                      f"  {r['EA']-r['EA_ref']:>+9.2f}"
                      f"  {r['IP']:>+9.2f}  {r['IP_ref']:>+9.2f}"
                      f"  {r['IP']-r['IP_ref']:>+9.2f}  {r['L']:>8.3f}")

        row = {"epoch": epoch, "loss": L0, "a_e": a_e, "a_h": a_h,
               "grad_ae": grad_ae, "grad_ah": grad_ah}
        for n, r in results.items():
            row[f"EA_{n}"] = r["EA"]
            row[f"IP_{n}"] = r["IP"]
        log_rows.append(row)

    # Final evaluation
    L_final, results_final = compute_loss(records, base_state, a_e, a_h,
                                           device, relax_steps, lr_relax)
    print(f"\n── Final evaluation  a_e={a_e:.4f}  a_h={a_h:.4f}  loss={L_final:.4f} ──")
    for n in TRAIN_SIZES:
        r = results_final.get(n)
        if r is None:
            continue
        print(f"  Ag{n}: EA={r['EA']:+.2f} (ref {r['EA_ref']:+.2f})  "
              f"IP={r['IP']:+.2f} (ref {r['IP_ref']:+.2f})")

    # Check for tension: Ag2/3 vs Ag5
    if 2 in results_final and 5 in results_final:
        ea2_err = abs(results_final[2]["EA"] - results_final[2]["EA_ref"])
        ea5_err = abs(results_final[5]["EA"] - results_final[5]["EA_ref"])
        ip2_err = abs(results_final[2]["IP"] - results_final[2]["IP_ref"])
        ip5_err = abs(results_final[5]["IP"] - results_final[5]["IP_ref"])
        print(f"\n  Tension diagnostic:")
        print(f"    Ag2 MAE: EA={ea2_err:.1f}  IP={ip2_err:.1f}")
        print(f"    Ag5 MAE: EA={ea5_err:.1f}  IP={ip5_err:.1f}")
        if ea5_err < 100 and ip5_err < 200:
            print(f"  STATUS: Ag5 significantly improved — delocalization term is working")
        elif ea2_err > 100 or ip2_err > 100:
            print(f"  STATUS: Ag2 degraded — structural tension between sizes")
        else:
            print(f"  STATUS: Ag5 still bad — delocalization alone cannot fix the catastrophe")

    # Save checkpoint
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    def inv_sp(x: float) -> float:
        import math
        if x <= 1e-8:
            return -20.0
        return math.log(math.exp(x) - 1.0)

    final_state = dict(base_state)
    final_state["redox_deloc.raw_a_e"] = torch.tensor(inv_sp(a_e))
    final_state["redox_deloc.raw_a_h"] = torch.tensor(inv_sp(a_h))
    torch.save({"trainable_state": final_state,
                "a_e": a_e, "a_h": a_h,
                "epochs_trained": n_epochs},
               out_ckpt)
    print(f"  Checkpoint → {out_ckpt}")

    csv_path = out_ckpt.with_suffix(".csv")
    if log_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(log_rows)
    print(f"  Training log → {csv_path}")

    return final_state


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt")
    ap.add_argument("--out",         type=Path,
                    default=ROOT / "results" / "ag_phaseF_deloc.pt")
    ap.add_argument("--epochs",      type=int,   default=40)
    ap.add_argument("--lr",          type=float, default=3.0)
    ap.add_argument("--fd-delta",    type=float, default=0.5,
                    help="Finite-difference step size for gradient (kcal/mol)")
    ap.add_argument("--relax-steps", type=int,   default=40)
    ap.add_argument("--lr-relax",    type=float, default=5e-3)
    ap.add_argument("--eval-every",  type=int,   default=5)
    ap.add_argument("--device",      type=str,   default="auto")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_phase_F(
        ckpt_path    = args.checkpoint,
        out_ckpt     = args.out,
        device       = device,
        n_epochs     = args.epochs,
        relax_steps  = args.relax_steps,
        lr_relax     = args.lr_relax,
        lr           = args.lr,
        fd_delta     = args.fd_delta,
        eval_every   = args.eval_every,
    )


if __name__ == "__main__":
    main()
