"""Phase L — Joint fit of ChargeSmooth + MagicShell on Ag2–Ag10.

State-energy model (energy-consistent):

    E_total(R, N, q) = E_AURORA(R, N, q)
                     + E_charge_smooth(R, N, q)    [q * mu(R) + q^2 / (2*C(R))]
                     + E_magic_shell(N_e, R)        [Σ_M Gaussian at magic Ne]

Baseline strategy (critical):
    Ag2–6:  baseline = Phase J C4+ predictions (EA residuals already ≈ 0;
            Phase L only adds small corrections on top of an accurate base)
    Ag7–10: baseline = pure AURORA (Phase L must explain the +22-41 systematic offset)

Loss:
    L = W_EA_TR * MAE_EA(Ag2-6)  +  W_EA_XF * MAE_EA(Ag7-10)   [EA-only, no IP]
      + λ_size  * Σ_n |E_corr(n,q=0)| / n    — per-atom neutral correction ≈ 0
      + λ_large * Σ_{M>8} A_M^2              — suppress out-of-range magic shells
      + λ_reg   * (Σ_M A_M^2 + γ^2)         — prevent parameter explosion
      + λ_base  * δ_EA^2                     — regularise global offset

Parameter bounds (hard-clamped after each step):
    γ ≤ 0.5   — geometry gate not too aggressive
    σ_M ≤ 3.0 — magic Gaussians remain localised
    A_M ≤ 200 — amplitudes bounded

Produces:
    results/phase_l_checkpoint.pt   — model state + delta params
    results/phase_l_metrics.json    — fit metrics, per-cluster predictions,
                                      per-magic contribution, state energies

Usage:
    cd V2
    python experiments/ag_shell_filling/fit_phase_l.py [--n-epochs N] [--lr LR]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

ROOT       = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS    = SCRIPT_DIR / "results"
RESULTS.mkdir(exist_ok=True)

for p in (str(SCRIPT_DIR), str(ROOT / "src"), str(ROOT / "training"), str(ROOT / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aurora_charge_smooth import ChargeSmooth
from aurora_magic_shell   import MagicShell

# ── Pure AURORA baselines (Phase A-MC, no C4+) ───────────────────────────────
EA_BASE_AURORA = {
    2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83,
    7: 12.26, 8: 13.50, 9: 14.69, 10: 13.53,
}
IP_BASE_AURORA = {
    2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67,
    7: 188.76, 8: 126.85, 9: 154.92, 10: 114.61,
}

# ── Phase J C4+ predictions for Ag2–6 (from phase_j_metrics.json J3_c4plus) ──
# Using Phase J as baseline for training clusters so Phase L residuals are small.
# Ag7–10 remain at pure AURORA (Phase L must explain the large systematic offset).
EA_BASE = {
    2: 24.470, 3: 46.089, 4: 39.650, 5: 50.512, 6: 31.791,   # Phase J C4+
    7: 12.26,  8: 13.50,  9: 14.69,  10: 13.53,               # AURORA
}
IP_BASE = {
    2: 179.652, 3: 163.380, 4: 166.045, 5: 138.010, 6: 152.526,  # Phase J C4+
    7: 188.76,  8: 126.85,  9: 154.92,  10: 114.61,               # AURORA
}

ALL_N   = list(range(2, 11))

# Previous model references (for comparison in metrics output)
PHASE_J_EA_MAE = 1.85
PHASE_J_IP_MAE = 4.04
PHASE_K_EA_MAE = 1.84
PHASE_K_IP_MAE = 4.02


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def _coords(n: int, charge: int) -> Optional[torch.Tensor]:
    try:
        from ag_clusters_dft import COORDS
        c = COORDS.get((n, charge)) or COORDS.get((n, 0))
        return torch.tensor(c, dtype=torch.float32) if c is not None else None
    except Exception:
        return None


def _load_refs() -> Dict[int, Dict]:
    try:
        from ag_clusters_dft import ea_kcal, ip_kcal
        return {n: {"EA_ref": ea_kcal(n), "IP_ref": ip_kcal(n)} for n in ALL_N}
    except Exception as e:
        raise RuntimeError(f"Cannot load DFT references: {e}")


def _sep(w=80): print("─" * w)
def _hdr(s):    print("\n" + "=" * 80 + f"\n  {s}\n" + "=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction helpers
# ─────────────────────────────────────────────────────────────────────────────

def predict_ea_ip(
    cs: ChargeSmooth,
    ms: MagicShell,
    dea: torch.Tensor,
    dip: torch.Tensor,
    sizes: List[int],
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    ΔEA_pred(n) = dea + ΔEA_cs(n) + ΔEA_ms(n)
    ΔIP_pred(n) = dip + ΔIP_cs(n) + ΔIP_ms(n)

    EA_pred(n) = EA_BASE[n] + ΔEA_pred(n)
    IP_pred(n) = IP_BASE[n] + ΔIP_pred(n)
    """
    ea_pred, ip_pred = {}, {}
    for n in sizes:
        Rn = _coords(n, 0)
        Ra = _coords(n, -1)
        Rc = _coords(n, +1)
        if Rn is None or Ra is None or Rc is None:
            continue

        dea_cs = cs.delta_ea(Rn, Ra, n)
        dip_cs = cs.delta_ip(Rc, Rn, n)
        dea_ms = ms.delta_ea(Rn, Ra, n)
        dip_ms = ms.delta_ip(Rc, Rn, n)

        ea_pred[n] = torch.tensor(EA_BASE[n]) + dea + dea_cs + dea_ms
        ip_pred[n] = torch.tensor(IP_BASE[n]) + dip + dip_cs + dip_ms

    return ea_pred, ip_pred


def state_energies(
    cs: ChargeSmooth,
    ms: MagicShell,
    n: int,
) -> Dict[int, float]:
    """E_corr(q) for q in {+1, 0, -1}."""
    out = {}
    for q in [+1, 0, -1]:
        R = _coords(n, q)
        if R is None:
            R = _coords(n, 0)
        if R is None:
            out[q] = float("nan")
            continue
        with torch.no_grad():
            e_cs = float(cs.forward(R, n, q)["energy"])
            e_ms = float(ms.forward(R, n, q)["energy"])
        out[q] = e_cs + e_ms
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main fit
# ─────────────────────────────────────────────────────────────────────────────

def fit(
    n_epochs: int = 8000,
    lr: float = 3e-2,
    lambda_size: float = 0.01,
    lambda_large: float = 0.5,
    lambda_base: float = 0.01,
    lambda_reg: float = 1e-4,
    seed: int = 42,
) -> Tuple[ChargeSmooth, MagicShell, torch.Tensor, torch.Tensor, Dict]:
    """Joint fit of ChargeSmooth + MagicShell on Phase-J-corrected Ag2–6 + AURORA Ag7–10."""
    torch.manual_seed(seed)

    refs = _load_refs()
    ea_resid = {n: refs[n]["EA_ref"] - EA_BASE[n] for n in ALL_N}
    ip_resid = {n: refs[n]["IP_ref"] - IP_BASE[n] for n in ALL_N}

    _hdr("Phase L: ChargeSmooth + MagicShell (Phase J baseline for Ag2-6)")
    print("  EA residuals (DFT ref − baseline):")
    print("  [Ag2-6 baseline = Phase J C4+ predictions; Ag7-10 baseline = AURORA]")
    for n in ALL_N:
        marker = "***" if n >= 7 else "   "
        print(f"    Ag{n:2d}: EA_resid={ea_resid[n]:+7.2f}  IP_resid={ip_resid[n]:+7.2f} kcal/mol  {marker}")

    # ─────────────────────────────────────────────────────────────────
    # Loss weights:
    #   Ag2-6 EA: soft constraint (Phase J baseline already ≈ DFT; residuals small)
    #   Ag7-10 EA: hard target (primary — must explain +22–41 systematic offset)
    #   ALL IP: excluded — IP residuals are irregular and not explained by this model
    # ─────────────────────────────────────────────────────────────────
    TRAIN_N = [2, 3, 4, 5, 6]
    XFER_N  = [7, 8, 9, 10]
    W_EA_TR = 0.3   # soft — Ag2-6 baseline already accurate via Phase J
    W_IP_TR = 0.0   # IP excluded: ChargeSmooth ΔIP ≥ ΔEA always, actual IP residuals irregular
    W_EA_XF = 1.0   # hard — primary target
    W_IP_XF = 0.0   # IP excluded for same reason

    # ── Models ──
    # ChargeSmooth: start near-zero (flat) and let optimizer find size dependence.
    # MagicShell: meaningful initial A_8 to capture Ag7/Ag8 asymmetry.
    cs  = ChargeSmooth(mu0_init=0.0, mu1_init=0.0, C0_init=0.5)
    ms  = MagicShell(gamma_init=0.2)
    with torch.no_grad():
        ms.log_A[str(2)].fill_(math.log(10.0))
        ms.log_sigma[str(2)].fill_(math.log(1.2))
        ms.log_A[str(8)].fill_(math.log(15.0))
        ms.log_sigma[str(8)].fill_(math.log(1.5))
        for m in [18, 20, 34]:
            ms.log_A[str(m)].fill_(math.log(0.5))
    dea = nn.Parameter(torch.tensor(0.0))
    dip = nn.Parameter(torch.tensor(0.0))

    all_params = list(cs.parameters()) + list(ms.parameters()) + [dea, dip]
    opt   = optim.Adam(all_params, lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    # Hard bounds to prevent degenerate collapse (applied after each step)
    LOG_GAMMA_MAX = math.log(0.5)    # γ ≤ 0.5 — gate not too aggressive
    LOG_SIGMA_MAX = math.log(3.0)    # σ_M ≤ 3.0 e — Gaussians remain localised
    LOG_A_MAX     = math.log(200.0)  # A_M ≤ 200 kcal/mol

    best_loss  = float("inf")
    best_cs    = {k: v.clone() for k, v in cs.state_dict().items()}
    best_ms    = {k: v.clone() for k, v in ms.state_dict().items()}
    best_dea   = dea.detach().clone()
    best_dip   = dip.detach().clone()

    print(f"\n  Optimising {sum(p.numel() for p in all_params)} parameters for {n_epochs} epochs ...")

    for epoch in range(n_epochs + 1):
        opt.zero_grad()

        ea_pred, ip_pred = predict_ea_ip(cs, ms, dea, dip, ALL_N)

        # Weighted loss: separate training (Ag2-6) and transfer (Ag7-10) clusters
        ea_tr_terms, ip_tr_terms, ea_xf_terms = [], [], []
        for n in TRAIN_N:
            if n in ea_pred:
                ea_tr_terms.append(torch.abs(ea_pred[n] - torch.tensor(refs[n]["EA_ref"])))
            if n in ip_pred:
                ip_tr_terms.append(torch.abs(ip_pred[n] - torch.tensor(refs[n]["IP_ref"])))
        for n in XFER_N:
            if n in ea_pred:
                ea_xf_terms.append(torch.abs(ea_pred[n] - torch.tensor(refs[n]["EA_ref"])))

        mae_ea_tr = torch.stack(ea_tr_terms).mean() if ea_tr_terms else torch.tensor(0.0)
        mae_ip_tr = torch.stack(ip_tr_terms).mean() if ip_tr_terms else torch.tensor(0.0)
        mae_ea_xf = torch.stack(ea_xf_terms).mean() if ea_xf_terms else torch.tensor(0.0)

        # For logging: all-N MAE (not in loss)
        mae_ea = torch.stack(ea_tr_terms + ea_xf_terms).mean() if (ea_tr_terms + ea_xf_terms) else torch.tensor(0.0)
        mae_ip = mae_ip_tr

        # Per-atom neutral shell energy regulariser
        l_size = torch.tensor(0.0)
        for n in ALL_N:
            Rn = _coords(n, 0)
            if Rn is None:
                continue
            e_cs0 = cs.forward(Rn, n, 0)["energy"]   # = 0 always
            e_ms0 = ms.forward(Rn, n, 0)["energy"]
            l_size = l_size + torch.abs(e_cs0 + e_ms0) / n
        l_size = l_size / len(ALL_N)

        # Suppress large-M magic shells (out of Ag2-10 range)
        l_large = torch.tensor(0.0)
        for m in [18, 20, 34]:
            l_large = l_large + ms.A(m) ** 2

        # Global offset regulariser (EA only since IP excluded)
        l_base = dea ** 2

        # Prevent parameter explosion: L2 on all A_M and gamma
        l_reg = ms.gamma ** 2
        for m in ms.magic_numbers:
            l_reg = l_reg + ms.A(m) ** 2

        loss = (W_EA_TR * mae_ea_tr
                + W_EA_XF * mae_ea_xf
                + lambda_size * l_size + lambda_large * l_large
                + lambda_base * l_base + lambda_reg * l_reg)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 5.0)
        opt.step()
        sched.step()

        # Hard-clamp to prevent degenerate collapse
        with torch.no_grad():
            ms.log_gamma.clamp_(max=LOG_GAMMA_MAX)
            for m in ms.magic_numbers:
                ms.log_sigma[str(m)].clamp_(max=LOG_SIGMA_MAX)
                ms.log_A[str(m)].clamp_(max=LOG_A_MAX)

        if float(loss.detach()) < best_loss:
            best_loss  = float(loss.detach())
            best_cs    = {k: v.clone() for k, v in cs.state_dict().items()}
            best_ms    = {k: v.clone() for k, v in ms.state_dict().items()}
            best_dea   = dea.detach().clone()
            best_dip   = dip.detach().clone()

        if epoch % 1000 == 0:
            print(f"  epoch {epoch:5d}  loss={float(loss.detach()):.4f}  "
                  f"MAE_EA={float(mae_ea.detach()):.2f}  MAE_IP={float(mae_ip.detach()):.2f}  "
                  f"δEA={float(dea.detach()):+.2f}  δIP={float(dip.detach()):+.2f}")

    # ── Restore best ──
    cs.load_state_dict(best_cs)
    ms.load_state_dict(best_ms)
    dea.data.copy_(best_dea)
    dip.data.copy_(best_dip)

    print(f"\n  Best loss: {best_loss:.4f}")
    print(cs.param_summary())
    print(ms.param_summary())
    print(f"  delta_EA = {float(dea.detach()):+.3f}  delta_IP = {float(dip.detach()):+.3f}")

    # ── Per-cluster results ──
    ea_pred, ip_pred = predict_ea_ip(cs, ms, dea, dip, ALL_N)
    with torch.no_grad():
        mae_ea_f = float(torch.stack([torch.abs(ea_pred[n] - torch.tensor(refs[n]["EA_ref"])) for n in ALL_N if n in ea_pred]).mean())
        mae_ip_f = float(torch.stack([torch.abs(ip_pred[n] - torch.tensor(refs[n]["IP_ref"])) for n in ALL_N if n in ip_pred]).mean())

    print(f"\n  Final  MAE_EA = {mae_ea_f:.3f}  MAE_IP = {mae_ip_f:.3f}")

    # ── Ordering checks ──
    for label, n1, n2 in [("Ag3>Ag2", 3, 2), ("Ag5>Ag4", 5, 4)]:
        ok = float(ea_pred.get(n1, torch.tensor(0)).detach()) > float(ea_pred.get(n2, torch.tensor(0)).detach())
        print(f"  Ordering {label}: {'PASS' if ok else 'FAIL'}")

    # ── Build metrics dict ──
    metrics = {
        "fit": {
            "EA_MAE": mae_ea_f,
            "IP_MAE": mae_ip_f,
            "delta_ea": float(dea.detach()),
            "delta_ip": float(dip.detach()),
            "best_loss": best_loss,
            "n_epochs":  n_epochs,
        },
        "phase_comparison": {
            "Baseline_A-MC":     {"EA_MAE": 13.46, "IP_MAE": 18.16},
            "Phase_J_C4plus":    {"EA_MAE": PHASE_J_EA_MAE, "IP_MAE": PHASE_J_IP_MAE},
            "Phase_K_smooth_C4": {"EA_MAE": PHASE_K_EA_MAE, "IP_MAE": PHASE_K_IP_MAE},
            "Phase_L_this":      {"EA_MAE": mae_ea_f, "IP_MAE": mae_ip_f},
        },
        "charge_smooth_params": {
            "mu0": float(cs.mu0.detach()),
            "mu1": float(cs.mu1.detach()),
            "C0":  float(cs.C0.detach()),
        },
        "magic_shell_params": {
            str(m): {
                "A_M":     float(ms.A(m).detach()),
                "sigma_M": float(ms.sigma(m).detach()),
            }
            for m in ms.magic_numbers
        },
        "gamma": float(ms.gamma.detach()),
        "per_cluster": {},
        "state_energies": {},
        "magic_contributions": {},
    }

    print(f"\n  Per-cluster decomposition:")
    print(f"  {'N':>4}  {'EA_base':>9}  {'ΔEA_cs':>8}  {'ΔEA_ms':>8}  {'EA_pred':>9}  {'EA_ref':>9}  {'EA_err':>8}"
          f"  | {'IP_base':>9}  {'ΔIP_cs':>8}  {'ΔIP_ms':>8}  {'IP_pred':>9}  {'IP_ref':>9}  {'IP_err':>8}")
    _sep()

    with torch.no_grad():
        for n in ALL_N:
            Rn = _coords(n, 0)
            Ra = _coords(n, -1)
            Rc = _coords(n, +1)
            if Rn is None or Ra is None or Rc is None:
                continue

            dea_cs = float(cs.delta_ea(Rn, Ra, n))
            dip_cs = float(cs.delta_ip(Rc, Rn, n))
            dea_ms = float(ms.delta_ea(Rn, Ra, n))
            dip_ms = float(ms.delta_ip(Rc, Rn, n))

            ea_p = EA_BASE[n] + float(dea) + dea_cs + dea_ms
            ip_p = IP_BASE[n] + float(dip) + dip_cs + dip_ms
            ea_r = refs[n]["EA_ref"]
            ip_r = refs[n]["IP_ref"]

            print(f"  {n:>4}  {EA_BASE[n]:>9.2f}  {dea_cs:>+8.2f}  {dea_ms:>+8.2f}  "
                  f"{ea_p:>9.2f}  {ea_r:>9.2f}  {ea_p-ea_r:>+8.2f}"
                  f"  | {IP_BASE[n]:>9.2f}  {dip_cs:>+8.2f}  {dip_ms:>+8.2f}  "
                  f"{ip_p:>9.2f}  {ip_r:>9.2f}  {ip_p-ip_r:>+8.2f}")

            metrics["per_cluster"][str(n)] = {
                "EA_base": EA_BASE[n], "EA_cs": dea_cs, "EA_ms": dea_ms,
                "EA_pred": ea_p, "EA_ref": ea_r, "EA_err": ea_p - ea_r,
                "IP_base": IP_BASE[n], "IP_cs": dip_cs, "IP_ms": dip_ms,
                "IP_pred": ip_p, "IP_ref": ip_r, "IP_err": ip_p - ip_r,
            }

            # State energies
            se = state_energies(cs, ms, n)
            metrics["state_energies"][str(n)] = {
                "E_corr_cation":  se[+1],
                "E_corr_neutral": se[ 0],
                "E_corr_anion":   se[-1],
            }

            # Magic contributions per N
            ms_n_out = ms.forward(Rn, n, 0)
            ms_a_out = ms.forward(Ra, n, -1)
            ms_c_out = ms.forward(Rc, n, +1)
            metrics["magic_contributions"][str(n)] = {
                "neutral": ms_n_out["contributions"],
                "anion":   ms_a_out["contributions"],
                "cation":  ms_c_out["contributions"],
                "Ne_neutral": n,
                "Ne_anion":   n + 1,
                "Ne_cation":  n - 1,
            }

    # Print state energies
    print(f"\n  State energies E_corr(q) [kcal/mol] (energy-consistent):")
    print(f"  {'N':>4}  {'E_corr(+1)':>12}  {'E_corr(0)':>11}  {'E_corr(-1)':>12}  "
          f"{'2nd-diff':>10}")
    _sep()
    for n in ALL_N:
        se = metrics["state_energies"].get(str(n), {})
        ec = se.get("E_corr_cation", float("nan"))
        en = se.get("E_corr_neutral", float("nan"))
        ea_ = se.get("E_corr_anion", float("nan"))
        sec_diff = abs(ec - 2 * en + ea_) if not any(math.isnan(x) for x in [ec, en, ea_]) else float("nan")
        print(f"  {n:>4}  {ec:>+12.2f}  {en:>+11.2f}  {ea_:>+12.2f}  {sec_diff:>10.2f}")

    # Print magic Ne table
    print(f"\n  Magic shell E(Ne) with fitted parameters [g=1]:")
    print(ms.ne_table(ne_max=13))

    # Save checkpoint
    ckpt_path = RESULTS / "phase_l_checkpoint.pt"
    torch.save(
        {
            "cs_state": cs.state_dict(),
            "ms_state": ms.state_dict(),
            "delta_ea": float(dea.detach()),
            "delta_ip": float(dip.detach()),
        },
        ckpt_path,
    )
    print(f"\n  Checkpoint saved: {ckpt_path}")

    # Save JSON metrics
    json_path = RESULTS / "phase_l_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved:    {json_path}")

    return cs, ms, dea, dip, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase L joint fit")
    parser.add_argument("--n-epochs",     type=int,   default=8000)
    parser.add_argument("--lr",           type=float, default=3e-2)
    parser.add_argument("--lambda-size",  type=float, default=0.01)
    parser.add_argument("--lambda-large", type=float, default=0.5)
    parser.add_argument("--lambda-base",  type=float, default=0.01)
    parser.add_argument("--lambda-reg",   type=float, default=1e-4)
    args = parser.parse_args()

    fit(
        n_epochs=args.n_epochs,
        lr=args.lr,
        lambda_size=args.lambda_size,
        lambda_large=args.lambda_large,
        lambda_base=args.lambda_base,
        lambda_reg=args.lambda_reg,
    )


if __name__ == "__main__":
    main()
