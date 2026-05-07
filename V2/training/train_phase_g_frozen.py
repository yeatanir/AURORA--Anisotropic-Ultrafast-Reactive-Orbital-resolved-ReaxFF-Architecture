#!/usr/bin/env python3
"""Phase G-frozen: d-core Pauli + delocalization band on Phase A-MC checkpoint.

Trains 4 parameters (A_d, sigma_d, A_deloc, sigma_deloc) with frozen carrier
positions (consistent with Phase A-MC training protocol).

Physical rationale:
  Phase A-MC left alternating EA residuals: Ag2=+27.5, Ag3=-28.9, Ag4=+2.5,
  Ag5=-8.3, Ag6=0.0 kcal/mol.  Coulomb and overlap params cannot break this
  pattern because they shift EA for all clusters in the same direction.

  G modules are SIZE-DEPENDENT:
    d-core Pauli (A_d, sigma_d): raises E(anion) ∝ exp(-r²/σ²) summed over nuclei.
      Larger for Ag2 (electron at bond midpoint, r≈1.3 Å) than Ag4+ (r≈1.8-2.3 Å).
      → reduces EA selectively for small/compact clusters.
    Delocalization band (A_deloc, sigma_deloc): lowers E(anion) by Finnis-Sinclair
      sum over all nuclei.  Grows with cluster size (more atoms = more stabilization).
      → raises EA selectively for larger clusters.

  Combined, the 4 G parameters can potentially fit the alternating EA pattern
  while leaving IPs unchanged (G modules only affect injected electrons).

Loss: EA MAE over Ag2–Ag6 (primary). IP monitored but not penalized.

Checkpoint flow:
  Input:  results/ag_phaseA_multicluster.pt
  Output: results/ag_phaseG_frozen.pt

Usage:
    python training/train_phase_g_frozen.py --epochs 200
    python training/train_phase_g_frozen.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import math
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
from aurora_net import AuroraNet, tensor_breakdown_to_float
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from train_phase_a_multicluster import (
    build_agn, _init_master_state as _init_amc_master,
    _load_state_into_model as _load_amc_state,
)
from train_ag2_sanity import make_sanity_groups

# ─── configuration ────────────────────────────────────────────────────────────

TRAIN_SIZES = [2, 3, 4, 5, 6]
VAL_SIZES   = [7, 8, 9, 10]

# G module initial values (raw, before softplus)
INIT_A_D         = 10.0    # kcal/mol — start small, let training find A_d
INIT_SIGMA_D     = 0.8     # Å
INIT_A_DELOC     = 5.0     # kcal/mol
INIT_SIGMA_DELOC = 1.5     # Å

LR_A_D         = 5e-2
LR_SIGMA_D     = 1e-3
LR_A_DELOC     = 5e-2
LR_SIGMA_DELOC = 1e-3

# Physical bounds enforced by clamp after each update
A_D_MAX         = 2000.0   # kcal/mol
A_DELOC_MAX     = 500.0
SIGMA_D_MIN     = 0.3      # Å
SIGMA_D_MAX     = 2.0
SIGMA_DELOC_MIN = 0.5
SIGMA_DELOC_MAX = 3.0


# ─── G module forward (standalone, avoids aurora_net coupling) ─────────────────

def _compute_g_energy(R: torch.Tensor, x_inj: torch.Tensor,
                      A_d: float, sigma_d: float,
                      A_deloc: float, sigma_deloc: float) -> torch.Tensor:
    """Compute d-core Pauli + delocalization band energy for one injected electron.

    E_dcore = A_d * sum_I exp(-|x_inj - R_I|² / sigma_d²)
    E_deloc = -A_deloc * sqrt(sum_I exp(-|x_inj - R_I|² / sigma_deloc²))

    Both energies are added to E_total. E_dcore > 0 raises E(anion) → lowers EA.
    E_deloc < 0 lowers E(anion) → raises EA.
    """
    diff = x_inj.unsqueeze(0) - R          # (N, 3)
    r2   = (diff ** 2).sum(dim=-1)          # (N,)

    E_dcore = A_d  * torch.exp(-r2 / (sigma_d  ** 2)).sum()
    rho     =        torch.exp(-r2 / (sigma_deloc ** 2)).sum()
    E_deloc = -A_deloc * torch.sqrt(rho + 1e-12)

    return E_dcore + E_deloc


def _eval_ea_ip_with_g(
    n: int, records: dict, amc_state: dict, device,
    A_d: float, sigma_d: float,
    A_deloc: float, sigma_deloc: float,
) -> dict | None:
    """Evaluate EA/IP with frozen carriers + G correction added analytically.

    Instead of re-running the forward pass through AuroraNet with G enabled,
    we compute the G energy correction separately for the injected carrier
    and add it to the base E_total from Phase A-MC.  This avoids touching
    the model's enable_* flags and is exact for frozen-carrier positions.
    """
    E_base: dict[int, float] = {}
    x_inj: dict[int, torch.Tensor] = {}  # injected carrier position per charge

    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None
        coords = records[(n, ch)]["coords"]
        if coords is None:
            return None
        m, R = build_agn(coords, ch, device)
        _load_amc_state(m, amc_state)
        make_sanity_groups(m, "A")

        with torch.no_grad():
            E, info = m(R)
        if not torch.isfinite(E):
            return None
        E_base[ch] = float(E)

        # Store injected carrier position for G computation
        from aurora_carrier_offset import (
            CARRIER_TYPE_INJECTED_ELECTRON,
            CARRIER_TYPE_INJECTED_HOLE,
        )
        ct = m.active.carrier_type_id
        if ch == -1:
            mask = ct == CARRIER_TYPE_INJECTED_ELECTRON
        elif ch == +1:
            mask = ct == CARRIER_TYPE_INJECTED_HOLE
        else:
            mask = torch.zeros(ct.shape[0], dtype=torch.bool, device=device)

        if mask.any():
            x_inj[ch] = m.active.x[mask][0].detach().clone()

    # G correction: only for charged states (injected electron only for now)
    E_g: dict[int, float] = {0: 0.0, -1: 0.0, +1: 0.0}
    if -1 in x_inj:
        eg = _compute_g_energy(
            R.to(device), x_inj[-1],
            A_d, sigma_d, A_deloc, sigma_deloc
        )
        E_g[-1] = float(eg)

    E0  = E_base[0]  + E_g[0]
    E_1 = E_base[-1] + E_g[-1]
    E1  = E_base[+1] + E_g[+1]

    EA = E0 - E_1
    IP = E1 - E0

    return {
        "n": n,
        "EA_pred": EA, "IP_pred": IP,
        "EA_ref": ea_kcal(n), "IP_ref": ip_kcal(n),
        "EA_error": EA - ea_kcal(n),
        "IP_error": IP - ip_kcal(n),
        "E_g_anion": E_g[-1],
    }


# ─── gradient computation via finite differences ──────────────────────────────

def _compute_loss_and_grads(
    records: dict, amc_state: dict, device,
    A_d: float, sigma_d: float,
    A_deloc: float, sigma_deloc: float,
    fd_delta_A: float = 0.5,
    fd_delta_sigma: float = 0.01,
) -> tuple[float, dict[str, float], dict]:
    """Compute EA MAE loss and finite-difference gradients for G params.

    Returns (loss, grads, results).
    """
    def _loss(ad, sd, adl, sdl):
        total = 0.0
        cnt = 0
        for n in TRAIN_SIZES:
            res = _eval_ea_ip_with_g(n, records, amc_state, device, ad, sd, adl, sdl)
            if res is None:
                continue
            total += abs(res["EA_error"])
            cnt += 1
        return total / max(cnt, 1)

    L0 = _loss(A_d, sigma_d, A_deloc, sigma_deloc)

    L_ad  = _loss(A_d + fd_delta_A,     sigma_d,            A_deloc, sigma_deloc)
    L_sd  = _loss(A_d, sigma_d + fd_delta_sigma, A_deloc, sigma_deloc)
    L_adl = _loss(A_d, sigma_d, A_deloc + fd_delta_A,       sigma_deloc)
    L_sdl = _loss(A_d, sigma_d, A_deloc, sigma_deloc + fd_delta_sigma)

    grads = {
        "A_d":         (L_ad  - L0) / fd_delta_A,
        "sigma_d":     (L_sd  - L0) / fd_delta_sigma,
        "A_deloc":     (L_adl - L0) / fd_delta_A,
        "sigma_deloc": (L_sdl - L0) / fd_delta_sigma,
    }

    results = {}
    for n in TRAIN_SIZES:
        res = _eval_ea_ip_with_g(n, records, amc_state, device, A_d, sigma_d, A_deloc, sigma_deloc)
        if res:
            results[n] = res

    return L0, grads, results


# ─── main training loop ───────────────────────────────────────────────────────

def run_phase_G_frozen(
    ckpt_path: Path,
    out_ckpt: Path,
    device,
    n_epochs: int = 200,
    eval_every: int = 10,
    log_csv: Path | None = None,
    dry_run: bool = False,
) -> dict:
    print(f"\n── Phase G-frozen: d-core Pauli + deloc band (frozen carriers) ──")
    print(f"  Checkpoint:  {ckpt_path}")
    print(f"  Output:      {out_ckpt}")
    print(f"  Epochs:      {n_epochs}")

    # Load Phase A-MC base state (frozen params for all Coulomb/overlap)
    amc_state = _init_amc_master(ckpt_path, device)

    # G parameters (physical space, not raw)
    A_d         = INIT_A_D
    sigma_d     = INIT_SIGMA_D
    A_deloc     = INIT_A_DELOC
    sigma_deloc = INIT_SIGMA_DELOC

    all_records_list = build_cluster_records(n_min=2, n_max=max(TRAIN_SIZES + VAL_SIZES))
    records = {(r["n"], r["charge"]): r for r in all_records_list
               if r["coords"] is not None}

    available_train = [n for n in TRAIN_SIZES
                       if all((n, ch) in records for ch in [0, -1, +1])]
    available_val   = [n for n in VAL_SIZES
                       if all((n, ch) in records for ch in [0, -1, +1])]

    print(f"\nPre-training baseline (no G correction):")
    for n in available_train:
        res = _eval_ea_ip_with_g(n, records, amc_state, device, 0.0, 0.8, 0.0, 1.5)
        if res:
            print(f"  Ag{n}: EA={res['EA_pred']:+.2f} (ref {res['EA_ref']:+.2f})  "
                  f"IP={res['IP_pred']:+.2f} (ref {res['IP_ref']:+.2f})  "
                  f"|dEA|={abs(res['EA_error']):.1f}  |dIP|={abs(res['IP_error']):.1f}")

    print(f"\nInitial G params: A_d={A_d:.2f}  sigma_d={sigma_d:.3f}  "
          f"A_deloc={A_deloc:.2f}  sigma_deloc={sigma_deloc:.3f}")

    log_rows: list[dict] = []
    best_ea_mae = float("inf")

    print(f"\n{'Epoch':>6}  {'EA_MAE':>8}  {'A_d':>8}  {'σ_d':>7}  "
          f"{'A_del':>8}  {'σ_del':>7}  Ag2|Ag3|Ag4|Ag5|Ag6 ΔEA")
    print("─" * 100)

    for epoch in range(1, n_epochs + 1):
        L0, grads, results = _compute_loss_and_grads(
            records, amc_state, device,
            A_d, sigma_d, A_deloc, sigma_deloc
        )

        # SGD update with clamp
        A_d         = max(0.0, min(A_D_MAX,         A_d         - LR_A_D         * grads["A_d"]))
        sigma_d     = max(SIGMA_D_MIN,     min(SIGMA_D_MAX,     sigma_d     - LR_SIGMA_D     * grads["sigma_d"]))
        A_deloc     = max(0.0, min(A_DELOC_MAX,     A_deloc     - LR_A_DELOC     * grads["A_deloc"]))
        sigma_deloc = max(SIGMA_DELOC_MIN, min(SIGMA_DELOC_MAX, sigma_deloc - LR_SIGMA_DELOC * grads["sigma_deloc"]))

        ea_errs = "  ".join(
            f"{results[n]['EA_error']:+.1f}" if n in results else "N/A"
            for n in TRAIN_SIZES
        )
        print(f"  {epoch:>5}  {L0:>8.3f}  {A_d:>8.2f}  {sigma_d:>7.4f}  "
              f"{A_deloc:>8.2f}  {sigma_deloc:>7.4f}  {ea_errs}")

        if not math.isfinite(L0):
            print(f"  ABORT: NaN loss at epoch {epoch}")
            break

        row = {"epoch": epoch, "EA_MAE": L0,
               "A_d": A_d, "sigma_d": sigma_d,
               "A_deloc": A_deloc, "sigma_deloc": sigma_deloc}
        for n, r in results.items():
            row[f"EA_{n}"] = r["EA_pred"]
            row[f"IP_{n}"] = r["IP_pred"]
            row[f"dEA_{n}"] = r["EA_error"]
        log_rows.append(row)

        if epoch % eval_every == 0 or epoch == n_epochs:
            print(f"\n  ── Epoch {epoch} evaluation ──")
            ea_list, ip_list = [], []
            for n in available_train:
                res = _eval_ea_ip_with_g(n, records, amc_state, device,
                                         A_d, sigma_d, A_deloc, sigma_deloc)
                if res:
                    print(f"    Ag{n:2d}: EA={res['EA_pred']:+7.2f} (ref {res['EA_ref']:+6.2f})"
                          f"  IP={res['IP_pred']:+7.2f} (ref {res['IP_ref']:+6.2f})"
                          f"  |ΔEA|={abs(res['EA_error']):5.1f}  |ΔIP|={abs(res['IP_error']):5.1f}"
                          f"  E_g_anion={res['E_g_anion']:+.2f}")
                    ea_list.append(abs(res["EA_error"]))
                    ip_list.append(abs(res["IP_error"]))
            if ea_list:
                ea_mae = sum(ea_list) / len(ea_list)
                ip_mae = sum(ip_list) / len(ip_list)
                print(f"    EA MAE={ea_mae:.2f}  IP MAE={ip_mae:.2f} kcal/mol")
                if ea_mae < best_ea_mae:
                    best_ea_mae = ea_mae
                    _save_checkpoint(out_ckpt, amc_state, A_d, sigma_d,
                                     A_deloc, sigma_deloc, epoch, ea_mae)
                    print(f"    ✓ Checkpoint saved (EA MAE={ea_mae:.2f})")
            print()

        if dry_run and epoch >= 3:
            print("  [dry-run] stopping after 3 epochs")
            break

    # Final save
    _save_checkpoint(out_ckpt, amc_state, A_d, sigma_d,
                     A_deloc, sigma_deloc, n_epochs, best_ea_mae, tag="final")

    # CSV log
    if log_csv and log_rows:
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(log_csv, "w", newline="") as f:
            keys = list(log_rows[0].keys())
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in log_rows:
                w.writerow({k: row.get(k, "") for k in keys})
        print(f"Training log → {log_csv}")

    print(f"\n── Transfer evaluation (Ag{VAL_SIZES[0]}–Ag{VAL_SIZES[-1]}) ──")
    for n in available_val:
        res = _eval_ea_ip_with_g(n, records, amc_state, device,
                                 A_d, sigma_d, A_deloc, sigma_deloc)
        if res:
            print(f"  Ag{n:2d}: EA={res['EA_pred']:+7.2f} (ref {res['EA_ref']:+6.2f})"
                  f"  IP={res['IP_pred']:+7.2f} (ref {res['IP_ref']:+6.2f})"
                  f"  |ΔEA|={abs(res['EA_error']):6.1f}  |ΔIP|={abs(res['IP_error']):6.1f}")

    print(f"\nFinal G params: A_d={A_d:.4f}  sigma_d={sigma_d:.4f}  "
          f"A_deloc={A_deloc:.4f}  sigma_deloc={sigma_deloc:.4f}")

    return {"A_d": A_d, "sigma_d": sigma_d,
            "A_deloc": A_deloc, "sigma_deloc": sigma_deloc}


def _save_checkpoint(path: Path, amc_state: dict,
                     A_d, sigma_d, A_deloc, sigma_deloc,
                     epoch: int, ea_mae: float, tag: str = "best"):
    import math as _math
    def _inv_sp(x):
        if x <= 1e-8: return -20.0
        return _math.log(_math.exp(x) - 1.0)

    state = dict(amc_state)
    state["dcore_pauli.raw_A_d"]             = torch.tensor(_inv_sp(A_d))
    state["dcore_pauli.raw_sigma_d"]         = torch.tensor(_inv_sp(sigma_d))
    state["deloc_band.raw_A_deloc"]          = torch.tensor(_inv_sp(A_deloc))
    state["deloc_band.raw_sigma_deloc"]      = torch.tensor(_inv_sp(sigma_deloc))

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "phase": "G-frozen",
        "epoch": epoch,
        "trainable_state": state,
        "elements": ["Ag"],
        "g_params": {"A_d": A_d, "sigma_d": sigma_d,
                     "A_deloc": A_deloc, "sigma_deloc": sigma_deloc},
        "meta": {"ea_mae": ea_mae, "tag": tag},
    }, path)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "ag_phaseA_multicluster.pt")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results" / "ag_phaseG_frozen.pt")
    ap.add_argument("--epochs",     type=int,   default=200)
    ap.add_argument("--eval-every", type=int,   default=10)
    ap.add_argument("--device",     type=str,   default="auto")
    ap.add_argument("--log-csv",    type=Path,
                    default=ROOT / "results" / "ag_phaseG_frozen_log.csv")
    ap.add_argument("--dry-run",    action="store_true")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_phase_G_frozen(
        ckpt_path  = args.checkpoint,
        out_ckpt   = args.output,
        device     = device,
        n_epochs   = args.epochs,
        eval_every = args.eval_every,
        log_csv    = args.log_csv,
        dry_run    = args.dry_run,
    )


if __name__ == "__main__":
    main()
