#!/usr/bin/env python3
"""Phase F — Train IPR delocalization coefficients a_e and a_h.

Trains only raw_a_e and raw_a_h in AuroraRedoxDelocalization.  All other
parameters (Phase D checkpoint values) are frozen.

Strategy:
  For each training step on cluster n (charge ∈ {0, -1, +1}):
    1. Build model with frozen Phase D params + current a_e / a_h
    2. Re-relax carriers WITH the delocalization term in the energy
    3. Compute EA = E(neutral) − E(anion), IP = E(cation) − E(neutral)
    4. Accumulate loss = Σ_n [ ((EA−EA_ref)/SCALE)² + ((IP−IP_ref)/SCALE)² ]
    5. Backprop through a_e, a_h (positions treated as fixed after relaxation)

Why this works:
  - E_redox_deloc = a_e * IPR_e + a_h * IPR_h
  - At the relaxed position, dE/d(a_e) = IPR_e (non-zero for localized carrier)
  - Gradient flows from EA/IP loss → a_e / a_h
  - On the NEXT epoch, re-relaxation moves the carrier to a position that
    is optimal under the NEW delocalization penalty → self-consistent loop

Failure modes to watch for (logged carefully):
  - a_e or a_h diverging (clamped at MAX_A)
  - Ag2 EA/IP degrading while Ag5 improves (structural tension)
  - Loss oscillation (limit cycle in relaxation–gradient loop)

Output:
    results/ag_phaseF_deloc.pt  — checkpoint with trained a_e, a_h
    results/ag_phaseF_deloc.csv — per-epoch EA/IP for all training clusters

Usage:
    python training/train_redox_deloc.py \\
        --checkpoint results/sanity/ag2_phaseD_offset.pt \\
        --epochs 60 --lr 1.0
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

TRAIN_SIZES   = [2, 3, 4, 5, 6]
SCALE         = 20.0       # kcal/mol normalisation
MAX_GRAD_NORM = 5.0
MAX_A         = 500.0      # hard clamp on a_e / a_h


# ─── helpers ─────────────────────────────────────────────────────────────────

def _get_deloc_params(m: AuroraNet):
    return [m.redox_deloc.raw_a_e, m.redox_deloc.raw_a_h]


def _build_model_frozen(n: int, charge: int, records: dict,
                        base_state: dict, a_e_val: float, a_h_val: float,
                        device):
    """Build Ag_n[charge] with all params frozen except redox_deloc.raw_a_e/h."""
    coords = records[(n, charge)]["coords"]
    m, R = build_agn(coords, charge, device)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, base_state)
    # Load delocalization coefficients (inverse-softplus)
    with torch.no_grad():
        # a_e = softplus(raw_a_e) → raw_a_e = log(exp(a_e) - 1)
        def inv_sp(x):
            x_t = torch.tensor(x, dtype=torch.float32)
            return torch.log(torch.exp(x_t) - 1.0) if x > 0 else torch.tensor(-10.0)
        m.redox_deloc.raw_a_e.fill_(inv_sp(a_e_val).item())
        m.redox_deloc.raw_a_h.fill_(inv_sp(a_h_val).item())
    # Freeze everything
    for p in m.parameters():
        p.requires_grad_(False)
    return m, R


def _relax_model(m: AuroraNet, R, relax_steps: int, lr_relax: float):
    """Relax active space (carrier positions) with frozen global params."""
    for p in [m.active.x, m.active.log_s, m.active.c0,
              m.active.c1, m.active.C2_raw]:
        p.requires_grad_(True)
    relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)
    for p in m.active.parameters():
        p.requires_grad_(False)


def _eval_E(n: int, charge: int, records: dict, base_state: dict,
            a_e: float, a_h: float, device,
            relax_steps: int, lr_relax: float) -> float | None:
    """Build, relax, evaluate E_total for ONE (n, charge) combination."""
    if (n, charge) not in records:
        return None
    m, R = _build_model_frozen(n, charge, records, base_state, a_e, a_h, device)
    _relax_model(m, R, relax_steps, lr_relax)
    with torch.no_grad():
        E, _ = m(R)
    return float(E)


def _train_step(n: int, records: dict, base_state: dict,
                a_e_val: float, a_h_val: float, device,
                relax_steps: int, lr_relax: float):
    """Compute EA, IP and their gradients w.r.t. a_e, a_h for cluster Ag_n.

    Returns (EA, IP, grad_a_e, grad_a_h) or None if cluster unavailable.

    The gradient computation: after relaxation (positions frozen), enable
    raw_a_e and raw_a_h, re-run forward once to get a differentiable E_total.
    Then EA = E_neutral - E_anion (using the numerical neutral from no-grad pass)
    and IP = E_cation - E_neutral; backprop through a_e/a_h.
    """
    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None

    # ── Phase 1: relax all three charge states (no grad through params) ──────
    E_relaxed: dict[int, float] = {}
    for ch in [0, -1, +1]:
        E_val = _eval_E(n, ch, records, base_state, a_e_val, a_h_val,
                         device, relax_steps, lr_relax)
        if E_val is None or not torch.isfinite(torch.tensor(E_val)):
            return None
        E_relaxed[ch] = E_val

    EA_obs = E_relaxed[0] - E_relaxed[-1]
    IP_obs = E_relaxed[+1] - E_relaxed[0]
    ea_ref = ea_kcal(n)
    ip_ref = ip_kcal(n)

    # ── Phase 2: differentiable forward for anion (w.r.t. a_e) ──────────────
    m_an, R_an = _build_model_frozen(n, -1, records, base_state, a_e_val, a_h_val, device)
    _relax_model(m_an, R_an, relax_steps, lr_relax)
    m_an.redox_deloc.raw_a_e.requires_grad_(True)
    m_an.redox_deloc.raw_a_h.requires_grad_(True)
    E_an, _ = m_an(R_an)

    # ── Phase 3: differentiable forward for cation (w.r.t. a_h) ─────────────
    m_ca, R_ca = _build_model_frozen(n, +1, records, base_state, a_e_val, a_h_val, device)
    _relax_model(m_ca, R_ca, relax_steps, lr_relax)
    m_ca.redox_deloc.raw_a_e.requires_grad_(True)
    m_ca.redox_deloc.raw_a_h.requires_grad_(True)
    E_ca, _ = m_ca(R_ca)

    E_neutral_const = E_relaxed[0]  # constant (neutral has no injected carrier)

    # Loss for EA and IP
    EA_diff = (E_neutral_const - E_an - ea_ref) / SCALE
    IP_diff = (E_ca - E_neutral_const - ip_ref) / SCALE
    loss_n  = EA_diff ** 2 + IP_diff ** 2
    loss_n.backward()

    grad_a_e = float(m_an.redox_deloc.raw_a_e.grad or 0.0)
    grad_a_h = float(m_ca.redox_deloc.raw_a_h.grad or 0.0)

    return EA_obs, IP_obs, grad_a_e, grad_a_h


# ─── main training loop ───────────────────────────────────────────────────────

def run_phase_F(
    ckpt_path: Path,
    out_ckpt: Path,
    device,
    n_epochs: int = 60,
    relax_steps: int = 40,
    lr_relax: float = 5e-3,
    lr: float = 1.0,
    eval_every: int = 5,
):
    print(f"\n── Phase F — Redox delocalization training ──────────────────────────────")
    print(f"  Checkpoint:  {ckpt_path}")
    print(f"  Epochs:      {n_epochs}  LR: {lr}")

    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_state = dict(ckpt.get("trainable_state", ckpt))

    all_records = build_cluster_records(n_min=min(TRAIN_SIZES), n_max=max(TRAIN_SIZES))
    records = {(r["n"], r["charge"]): r for r in all_records if r["coords"] is not None}

    # Initialize a_e = a_h = 0 (softplus(−10) ≈ 4.5e-5)
    raw_a_e = torch.tensor(-10.0, dtype=torch.float32, requires_grad=False)
    raw_a_h = torch.tensor(-10.0, dtype=torch.float32, requires_grad=False)

    log_rows: list[dict] = []

    for epoch in range(1, n_epochs + 1):
        a_e_val = float(F.softplus(raw_a_e))
        a_h_val = float(F.softplus(raw_a_h))

        total_loss  = 0.0
        grad_a_e_acc = 0.0
        grad_a_h_acc = 0.0
        n_clusters  = 0

        results_epoch: dict[int, dict] = {}

        for n in TRAIN_SIZES:
            res = _train_step(n, records, base_state, a_e_val, a_h_val, device,
                              relax_steps, lr_relax)
            if res is None:
                continue
            EA, IP, g_e, g_h = res
            ea_ref = ea_kcal(n)
            ip_ref = ip_kcal(n)
            total_loss += ((EA - ea_ref) / SCALE) ** 2 + ((IP - ip_ref) / SCALE) ** 2
            grad_a_e_acc += g_e
            grad_a_h_acc += g_h
            n_clusters += 1
            results_epoch[n] = {"EA": EA, "IP": IP}

        if n_clusters == 0:
            print(f"  Epoch {epoch:3d}: no clusters available — stopping")
            break

        # Gradient clipping
        grad_norm = (grad_a_e_acc ** 2 + grad_a_h_acc ** 2) ** 0.5
        if grad_norm > MAX_GRAD_NORM:
            grad_a_e_acc *= MAX_GRAD_NORM / grad_norm
            grad_a_h_acc *= MAX_GRAD_NORM / grad_norm

        # SGD update (raw space)
        raw_a_e = raw_a_e - lr * grad_a_e_acc
        raw_a_h = raw_a_h - lr * grad_a_h_acc

        # Clamp physical values
        with torch.no_grad():
            a_e_new = float(F.softplus(raw_a_e).clamp(max=MAX_A))
            a_h_new = float(F.softplus(raw_a_h).clamp(max=MAX_A))

        if epoch == 1 or epoch % eval_every == 0 or epoch == n_epochs:
            print(f"\n  Epoch {epoch:3d}/{n_epochs}  loss={total_loss:.4f}"
                  f"  a_e={a_e_new:.4f}  a_h={a_h_new:.4f}"
                  f"  |grad|={grad_norm:.4f}")
            print(f"    {'n':>3}  {'EA_pred':>9}  {'EA_ref':>9}  {'EA_err':>9}"
                  f"  {'IP_pred':>9}  {'IP_ref':>9}  {'IP_err':>9}")
            for n, r in sorted(results_epoch.items()):
                ea_ref = ea_kcal(n); ip_ref = ip_kcal(n)
                print(f"    {n:>3}  {r['EA']:>+9.2f}  {ea_ref:>+9.2f}  {r['EA']-ea_ref:>+9.2f}"
                      f"  {r['IP']:>+9.2f}  {ip_ref:>+9.2f}  {r['IP']-ip_ref:>+9.2f}")

        # Log
        row = {"epoch": epoch, "loss": total_loss, "a_e": a_e_new, "a_h": a_h_new,
               "grad_ae": grad_a_e_acc, "grad_ah": grad_a_h_acc}
        for n, r in results_epoch.items():
            row[f"EA_{n}"] = r["EA"]
            row[f"IP_{n}"] = r["IP"]
        log_rows.append(row)

    # Final report
    a_e_final = float(F.softplus(raw_a_e))
    a_h_final = float(F.softplus(raw_a_h))
    print(f"\n── Final parameters ──────────────────────────────────────────────────────")
    print(f"  a_e = {a_e_final:.4f} kcal/mol")
    print(f"  a_h = {a_h_final:.4f} kcal/mol")

    # Determine raw_a_e / raw_a_h for checkpoint
    def to_inv_sp(x: float) -> float:
        import math
        if x <= 0:
            return -10.0
        return math.log(math.exp(x) - 1.0)

    # Save checkpoint
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    final_state = dict(base_state)
    final_state["redox_deloc.raw_a_e"] = torch.tensor(to_inv_sp(a_e_final))
    final_state["redox_deloc.raw_a_h"] = torch.tensor(to_inv_sp(a_h_final))
    torch.save({"trainable_state": final_state,
                "a_e": a_e_final,
                "a_h": a_h_final,
                "epochs_trained": n_epochs},
               out_ckpt)
    print(f"  Checkpoint → {out_ckpt}")

    # Save CSV log
    csv_path = out_ckpt.with_suffix(".csv")
    if log_rows:
        fieldnames = list(log_rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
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
    ap.add_argument("--epochs",      type=int,   default=60)
    ap.add_argument("--lr",          type=float, default=1.0)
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
        eval_every   = args.eval_every,
    )


if __name__ == "__main__":
    main()
