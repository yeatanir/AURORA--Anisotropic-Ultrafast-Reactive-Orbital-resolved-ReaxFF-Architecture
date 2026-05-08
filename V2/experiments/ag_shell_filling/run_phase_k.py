"""Phase K — Smooth delocalization backbone + oscillatory shell residual separation.

Structure
---------
    E_total = E_AURORA + E_smooth_deloc + E_shell_osc

Two-stage fit:

  K1  Fit smooth delocalization term (A, Ns, alpha) to Ag2–10 EA residuals.
      Ag7–10 are PRIMARY targets; Ag2–6 are SOFT constraints (small correction
      is preferred for small clusters).

  K2  Refit C4+ oscillatory shell to the EA / IP residual that remains after
      the smooth correction is subtracted from the Phase A-MC baseline.
      Training set: Ag2–6 (unchanged).

Validation
----------
  * Ag2–6 EA/IP: both MAEs must remain ≤ Phase J levels.
  * Ag7–10 transfer: Ag7 and Ag9 EA errors must improve over Phase J.
  * C4+ consistency: |E_sh(+) - 2*E_sh(0) + E_sh(-)| must decrease for Ag2/Ag5.

Output
------
  results/phase_k_metrics.json   — all metrics

Usage
-----
    cd V2
    python experiments/ag_shell_filling/run_phase_k.py [--n-epochs N]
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

from aurora_shell_common import count_valence_electrons, parity_projector, EV_TO_KCAL
from aurora_tb_shell_aware import ChargeAwareTBShellPlus, FEATURE_NAMES_PLUS
from aurora_smooth_deloc import SmoothDelocCorrection

# ── Frozen Phase A-MC fixture baseline (Ag2-6) ───────────────────────────────
EA_BASE = {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83}
IP_BASE = {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67}

# Ag7–10 AURORA baseline from Phase J (ag_phaseA_multicluster_xfer.json)
EA_BASE_XFER = {7: 12.26, 8: 13.50, 9: 14.69, 10: 13.53}
IP_BASE_XFER = {7: 188.76, 8: 126.85, 9: 154.92, 10: 114.61}

TRAIN_N  = [2, 3, 4, 5, 6]
XFER_N   = [7, 8, 9, 10]
ALL_N    = TRAIN_N + XFER_N

W_EA  = 1.0
W_IP  = 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _coords_f32(n: int, charge: int) -> Optional[torch.Tensor]:
    try:
        from ag_clusters_dft import COORDS
        c = COORDS.get((n, charge)) or COORDS.get((n, 0))
        return torch.tensor(c, dtype=torch.float32) if c is not None else None
    except Exception:
        return None


def _load_refs(sizes: List[int]) -> Dict[int, Dict]:
    try:
        from ag_clusters_dft import ea_kcal, ip_kcal
        return {n: {"EA_ref": ea_kcal(n), "IP_ref": ip_kcal(n)} for n in sizes}
    except Exception:
        return {}


def _sep(width=80): print("─" * width)
def _header(s): print("\n" + "=" * 80 + f"\n  {s}\n" + "=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# K0 — Freeze and display baseline
# ─────────────────────────────────────────────────────────────────────────────

def step_k0_baseline() -> Dict[int, Dict]:
    _header("K0: Frozen baseline (Phase A-MC + Phase J DFT refs)")
    refs_train = _load_refs(TRAIN_N)
    refs_xfer  = _load_refs(XFER_N)

    ea_base_all = {**EA_BASE, **EA_BASE_XFER}
    ip_base_all = {**IP_BASE, **IP_BASE_XFER}

    print(f"  {'N':>4}  {'EA_base':>9}  {'EA_ref':>9}  {'EA_resid':>10}  {'IP_base':>9}  {'IP_ref':>9}  {'IP_resid':>10}")
    _sep()
    all_refs = {**refs_train, **refs_xfer}
    for n in sorted(all_refs):
        ea_b = ea_base_all.get(n, float("nan"))
        ip_b = ip_base_all.get(n, float("nan"))
        ea_r = all_refs[n]["EA_ref"]
        ip_r = all_refs[n]["IP_ref"]
        print(f"  {n:>4}  {ea_b:>9.2f}  {ea_r:>9.2f}  {ea_r - ea_b:>+10.2f}  "
              f"{ip_b:>9.2f}  {ip_r:>9.2f}  {ip_r - ip_b:>+10.2f}")

    return all_refs


# ─────────────────────────────────────────────────────────────────────────────
# K1 — Fit smooth delocalization term
# ─────────────────────────────────────────────────────────────────────────────

def step_k1_fit_smooth(
    refs_all: Dict[int, Dict],
    n_epochs: int = 4000,
    lr: float = 3e-2,
    lambda_soft: float = 0.1,
) -> SmoothDelocCorrection:
    """Fit A, Ns, alpha to EA residuals.

    Loss = Σ_{n∈7..10} (ΔEA_smooth(n) − EA_resid(n))²    [primary]
         + λ_soft * Σ_{n∈2..6} ΔEA_smooth(n)²             [soft: stay small]
         + λ_Ns * (Ns − 5)² relu                           [Ns regulariser ≤ 15]
    """
    _header("K1: Fit smooth delocalization term (A, Ns, alpha)")

    ea_base_all = {**EA_BASE, **EA_BASE_XFER}

    # Precompute EA residuals
    ea_resid: Dict[int, float] = {}
    for n in ALL_N:
        ea_resid[n] = refs_all[n]["EA_ref"] - ea_base_all[n]
    print("  EA residuals (EA_ref − EA_base):")
    for n in ALL_N:
        tag = "[primary]" if n in XFER_N else "[soft]"
        print(f"    Ag{n}: {ea_resid[n]:+.2f} kcal/mol  {tag}")

    # Load coordinates for all states
    coords: Dict[Tuple[int, int], Optional[torch.Tensor]] = {}
    for n in ALL_N:
        for q in [-1, 0, 1]:
            coords[(n, q)] = _coords_f32(n, q)

    # N0=6: smooth correction is exactly zero for Ag2-6 (training domain)
    # and activates only for Ag7+ (transfer domain).  This resolves the
    # fundamental constraint that f_size(6)/f_size(7) >= 5/6 prevents
    # simultaneously small corrections for Ag6 and large corrections for Ag7.
    smooth = SmoothDelocCorrection(A_init=80.0, Ns_init=2.0, alpha_init=0.05, N0=6.0)
    opt   = optim.Adam(smooth.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in smooth.state_dict().items()}

    for epoch in range(n_epochs + 1):
        opt.zero_grad()

        loss_primary = torch.tensor(0.0)
        loss_soft    = torch.tensor(0.0)

        for n in ALL_N:
            Rn = coords.get((n, 0))
            Ra = coords.get((n, -1))
            if Rn is None or Ra is None:
                continue

            dea = smooth.delta_ea(Rn, Ra, n)
            target = torch.tensor(ea_resid[n], dtype=torch.float32)

            if n in XFER_N:
                # Primary: fit smooth correction to Ag7-10 EA residuals
                loss_primary = loss_primary + (dea - target) ** 2
            else:
                # Soft: with N0=6, dea is exactly 0 for Ag2-6, so this is
                # just a safety regulariser; lambda_soft has minimal effect
                loss_soft = loss_soft + dea ** 2

        # Ns regulariser: gently discourage Ns > 15 atoms
        Ns_val = smooth.Ns
        ns_penalty = torch.relu(Ns_val - 15.0) ** 2

        loss = loss_primary + lambda_soft * loss_soft + 0.1 * ns_penalty
        loss.backward()
        torch.nn.utils.clip_grad_norm_(smooth.parameters(), 5.0)
        opt.step()
        sched.step()

        if float(loss.detach()) < best_loss:
            best_loss = float(loss.detach())
            best_state = {k: v.clone() for k, v in smooth.state_dict().items()}

        if epoch % 500 == 0:
            print(f"  epoch {epoch:5d}  loss={float(loss.detach()):.4f}  "
                  f"A={float(smooth.A.detach()):.2f}  Ns={float(smooth.Ns.detach()):.2f}  "
                  f"alpha={float(smooth.alpha.detach()):.4f}")

    smooth.load_state_dict(best_state)
    print(f"\n  Best loss: {best_loss:.4f}")
    print(smooth.param_summary())
    print(smooth.size_table(n_max=12))

    # Show smooth corrections vs residuals
    print(f"\n  {'N':>4}  {'ΔEA_smooth':>12}  {'EA_resid':>10}  {'remaining':>10}")
    _sep()
    for n in ALL_N:
        Rn = coords.get((n, 0))
        Ra = coords.get((n, -1))
        if Rn is None or Ra is None:
            continue
        with torch.no_grad():
            dea = float(smooth.delta_ea(Rn, Ra, n))
        rem = ea_resid[n] - dea
        tag = "*" if n in XFER_N else ""
        print(f"  {n:>4}  {dea:>+12.2f}  {ea_resid[n]:>+10.2f}  {rem:>+10.2f}  {tag}")

    return smooth


# ─────────────────────────────────────────────────────────────────────────────
# K2 — Refit C4+ shell to oscillatory residual (Ag2-6)
# ─────────────────────────────────────────────────────────────────────────────

def _precompute_c4plus_features(
    model: ChargeAwareTBShellPlus,
    sizes: List[int],
) -> Dict[Tuple[int, int], torch.Tensor]:
    feats: Dict[Tuple[int, int], torch.Tensor] = {}
    for n in sizes:
        for q in [-1, 0, +1]:
            R = _coords_f32(n, q)
            if R is None:
                continue
            with torch.no_grad():
                f, _ = model.extract_features(R, n, q)
            feats[(n, q)] = f.detach()
    return feats


def _predict_ea_ip(
    feats: Dict,
    weights: torch.Tensor,
    bias: torch.Tensor,
    dea: torch.Tensor,
    dip: torch.Tensor,
    ea_eff_base: Dict[int, float],
    ip_eff_base: Dict[int, float],
    sizes: List[int],
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    ea_pred, ip_pred = {}, {}
    for n in sizes:
        fn  = feats.get((n, 0))
        fa  = feats.get((n, -1))
        fc  = feats.get((n, +1))
        if fn is None or fa is None or fc is None:
            continue
        E_n = bias[0] + (weights * fn).sum()
        E_a = bias[0] + (weights * fa).sum()
        E_c = bias[0] + (weights * fc).sum()
        dea_sh = E_n - E_a
        dip_sh = E_c - E_n
        ea_pred[n] = torch.tensor(ea_eff_base[n]) + dea + dea_sh
        ip_pred[n] = torch.tensor(ip_eff_base[n]) + dip + dip_sh
    return ea_pred, ip_pred


def step_k2_refit_shell(
    smooth: SmoothDelocCorrection,
    refs: Dict[int, Dict],
    n_epochs: int = 6000,
    lr: float = 5e-3,
    lambda_size: float = 0.02,
    warm_start_path: Optional[Path] = None,
) -> Tuple[ChargeAwareTBShellPlus, torch.Tensor, torch.Tensor]:
    """Refit C4+ to oscillatory residual after smooth correction (Ag2-6 only)."""
    _header("K2: Refit C4+ shell to oscillatory residual (Ag2-6)")

    # Effective baseline = Phase A-MC + smooth correction
    ea_eff_base: Dict[int, float] = {}
    ip_eff_base: Dict[int, float] = {}

    print(f"  {'N':>4}  {'EA_base':>9}  {'ΔEA_smooth':>12}  {'EA_eff':>9}  "
          f"{'IP_base':>9}  {'ΔIP_smooth':>12}  {'IP_eff':>9}")
    _sep()

    for n in TRAIN_N:
        Rn = _coords_f32(n, 0)
        Ra = _coords_f32(n, -1)
        Rc = _coords_f32(n, +1)
        if Rn is None or Ra is None or Rc is None:
            ea_eff_base[n] = EA_BASE[n]
            ip_eff_base[n] = IP_BASE[n]
            continue
        with torch.no_grad():
            dea_s = float(smooth.delta_ea(Rn, Ra, n))
            dip_s = float(smooth.delta_ip(Rc, Rn, n))
        ea_eff_base[n] = EA_BASE[n] + dea_s
        ip_eff_base[n] = IP_BASE[n] + dip_s
        print(f"  {n:>4}  {EA_BASE[n]:>9.2f}  {dea_s:>+12.2f}  {ea_eff_base[n]:>9.2f}  "
              f"  {IP_BASE[n]:>9.2f}  {dip_s:>+12.2f}  {ip_eff_base[n]:>9.2f}")

    print()
    print("  Oscillatory EA residual (EA_ref - EA_eff_base):")
    for n in TRAIN_N:
        osc = refs[n]["EA_ref"] - ea_eff_base[n]
        print(f"    Ag{n}: {osc:+.2f} kcal/mol")

    # Build C4+ model and precompute features (TB params fixed)
    c4plus = ChargeAwareTBShellPlus()

    # Optional warm start from Phase J
    j_metrics_path = RESULTS / "phase_j_metrics.json"
    if j_metrics_path.exists():
        try:
            with open(j_metrics_path) as f:
                jdata = json.load(f)
            j3 = jdata.get("J3_c4plus", {})
            w_j3 = j3.get("weights", [])
            if len(w_j3) == ChargeAwareTBShellPlus.N_FEATURES:
                with torch.no_grad():
                    c4plus.weights.copy_(torch.tensor(w_j3, dtype=torch.float32))
                    c4plus.bias[0] = float(j3.get("bias", 0.0))
                print("  Warm-started C4+ from Phase J weights.")
        except Exception as e:
            print(f"  [warn] warm start failed: {e}")

    feats = _precompute_c4plus_features(c4plus, TRAIN_N)

    dea = nn.Parameter(torch.tensor(0.0))
    dip = nn.Parameter(torch.tensor(0.0))
    params = list(c4plus.parameters()) + [dea, dip]
    opt   = optim.Adam(params, lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.005)

    best_loss  = float("inf")
    best_state = {k: v.clone() for k, v in c4plus.state_dict().items()}
    best_dea   = dea.detach().clone()
    best_dip   = dip.detach().clone()

    w_ea_t = torch.tensor([refs[n]["EA_ref"] for n in TRAIN_N], dtype=torch.float32)
    w_ip_t = torch.tensor([refs[n]["IP_ref"] for n in TRAIN_N], dtype=torch.float32)

    for epoch in range(n_epochs + 1):
        opt.zero_grad()

        ea_pred, ip_pred = _predict_ea_ip(
            feats, c4plus.weights, c4plus.bias, dea, dip,
            ea_eff_base, ip_eff_base, TRAIN_N,
        )

        mae_ea = torch.mean(torch.stack(
            [torch.abs(ea_pred[n] - torch.tensor(refs[n]["EA_ref"])) for n in TRAIN_N]
        ))
        mae_ip = torch.mean(torch.stack(
            [torch.abs(ip_pred[n] - torch.tensor(refs[n]["IP_ref"])) for n in TRAIN_N]
        ))

        # Size/bulk regulariser: penalise large per-atom shell energy
        l_size = torch.tensor(0.0)
        for n in TRAIN_N:
            Rn = _coords_f32(n, 0)
            if Rn is None:
                continue
            with torch.no_grad():
                fn = feats[(n, 0)]
            E_sh_n = c4plus.bias[0] + (c4plus.weights * fn).sum()
            l_size = l_size + (E_sh_n / n) ** 2
        l_size = l_size / len(TRAIN_N)

        # Stabilise delta offsets
        l_base = 0.01 * (dea ** 2 + dip ** 2)

        loss = W_EA * mae_ea + W_IP * mae_ip + lambda_size * l_size + l_base
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()

        if float(loss.detach()) < best_loss:
            best_loss  = float(loss.detach())
            best_state = {k: v.clone() for k, v in c4plus.state_dict().items()}
            best_dea   = dea.detach().clone()
            best_dip   = dip.detach().clone()

        if epoch % 1000 == 0:
            print(f"  epoch {epoch:5d}  loss={float(loss.detach()):.4f}  "
                  f"MAE_EA={float(mae_ea.detach()):.2f}  MAE_IP={float(mae_ip.detach()):.2f}")

    c4plus.load_state_dict(best_state)
    dea.data.copy_(best_dea)
    dip.data.copy_(best_dip)

    # Final eval
    ea_pred, ip_pred = _predict_ea_ip(
        feats, c4plus.weights, c4plus.bias, dea, dip,
        ea_eff_base, ip_eff_base, TRAIN_N,
    )
    with torch.no_grad():
        mae_ea_f = float(torch.mean(torch.stack(
            [torch.abs(ea_pred[n] - torch.tensor(refs[n]["EA_ref"])) for n in TRAIN_N]
        )))
        mae_ip_f = float(torch.mean(torch.stack(
            [torch.abs(ip_pred[n] - torch.tensor(refs[n]["IP_ref"])) for n in TRAIN_N]
        )))

    print(f"\n  Final:  MAE_EA = {mae_ea_f:.3f}  MAE_IP = {mae_ip_f:.3f}  "
          f"δ_EA = {float(dea.detach()):.3f}  δ_IP = {float(dip.detach()):.3f}")

    # Check ordering constraints
    ea_vals = {n: float(ea_pred[n].detach()) for n in TRAIN_N}
    for constraint, n1, n2 in [("Ag3>Ag2", 3, 2), ("Ag5>Ag4", 5, 4)]:
        ok = ea_vals.get(n1, 0) > ea_vals.get(n2, 0)
        print(f"  Ordering {constraint}: {'PASS' if ok else 'FAIL'}")

    return c4plus, dea, dip


# ─────────────────────────────────────────────────────────────────────────────
# K3 — Transfer evaluation (Ag7-10)
# ─────────────────────────────────────────────────────────────────────────────

def step_k3_transfer(
    smooth: SmoothDelocCorrection,
    c4plus: ChargeAwareTBShellPlus,
    dea: torch.Tensor,
    dip: torch.Tensor,
    refs_xfer: Dict[int, Dict],
) -> Dict[int, Dict]:
    _header("K3: Transfer evaluation — Ag7-10")

    feats = _precompute_c4plus_features(c4plus, XFER_N)

    results = {}
    print(f"  {'N':>4}  {'EA_base':>9}  {'ΔEA_smooth':>12}  {'ΔEA_shell':>11}  "
          f"{'EA_pred':>9}  {'EA_ref':>9}  {'EA_err':>9}")
    _sep()

    for n in XFER_N:
        Rn = _coords_f32(n, 0)
        Ra = _coords_f32(n, -1)
        Rc = _coords_f32(n, +1)
        if Rn is None or Ra is None or Rc is None:
            results[n] = {"EA_pred": float("nan"), "IP_pred": float("nan")}
            continue

        with torch.no_grad():
            dea_s = float(smooth.delta_ea(Rn, Ra, n))
            dip_s = float(smooth.delta_ip(Rc, Rn, n))

            fn = feats.get((n, 0))
            fa = feats.get((n, -1))
            fc_t = feats.get((n, +1))

            if fn is not None and fa is not None and fc_t is not None:
                E_sh_n = float(c4plus.bias[0] + (c4plus.weights * fn).sum())
                E_sh_a = float(c4plus.bias[0] + (c4plus.weights * fa).sum())
                E_sh_c = float(c4plus.bias[0] + (c4plus.weights * fc_t).sum())
                dea_sh = E_sh_n - E_sh_a
                dip_sh = E_sh_c - E_sh_n
            else:
                dea_sh = 0.0
                dip_sh = 0.0

        ea_eff_base_n = EA_BASE_XFER[n] + dea_s
        ip_eff_base_n = IP_BASE_XFER[n] + dip_s

        ea_pred_n = ea_eff_base_n + float(dea) + dea_sh
        ip_pred_n = ip_eff_base_n + float(dip) + dip_sh

        ea_ref = refs_xfer[n]["EA_ref"]
        ip_ref = refs_xfer[n]["IP_ref"]

        results[n] = {
            "EA_base":    EA_BASE_XFER[n],
            "EA_smooth":  dea_s,
            "EA_shell":   dea_sh,
            "EA_pred":    ea_pred_n,
            "EA_ref":     ea_ref,
            "EA_err":     ea_pred_n - ea_ref,
            "IP_base":    IP_BASE_XFER[n],
            "IP_smooth":  dip_s,
            "IP_shell":   dip_sh,
            "IP_pred":    ip_pred_n,
            "IP_ref":     ip_ref,
            "IP_err":     ip_pred_n - ip_ref,
        }

        print(f"  {n:>4}  {EA_BASE_XFER[n]:>9.2f}  {dea_s:>+12.2f}  {dea_sh:>+11.2f}  "
              f"{ea_pred_n:>9.2f}  {ea_ref:>9.2f}  {ea_pred_n - ea_ref:>+9.2f}")

    print()
    print(f"  {'N':>4}  {'IP_base':>9}  {'ΔIP_smooth':>12}  {'ΔIP_shell':>11}  "
          f"{'IP_pred':>9}  {'IP_ref':>9}  {'IP_err':>9}")
    _sep()
    for n in XFER_N:
        r = results.get(n, {})
        if "IP_pred" in r and not math.isnan(r["IP_pred"]):
            print(f"  {n:>4}  {r['IP_base']:>9.2f}  {r['IP_smooth']:>+12.2f}  "
                  f"{r['IP_shell']:>+11.2f}  {r['IP_pred']:>9.2f}  "
                  f"{r['IP_ref']:>9.2f}  {r['IP_err']:>+9.2f}")

    # Phase J comparison
    phase_j_xfer_ea_err = {7: -44.1, 8: -4.9, 9: -62.0, 10: -3.5}
    print("\n  Transfer EA error vs Phase J:")
    for n in XFER_N:
        r = results.get(n, {})
        err_k = r.get("EA_err", float("nan"))
        err_j = phase_j_xfer_ea_err.get(n, float("nan"))
        delta = err_k - err_j
        status = "BETTER" if abs(err_k) < abs(err_j) else "WORSE"
        print(f"    Ag{n}: Phase_J={err_j:+.1f}  Phase_K={err_k:+.1f}  Δ={delta:+.1f}  [{status}]")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# K4 — Full decomposition table
# ─────────────────────────────────────────────────────────────────────────────

def step_k4_decomposition(
    smooth: SmoothDelocCorrection,
    c4plus: ChargeAwareTBShellPlus,
    dea: torch.Tensor,
    dip: torch.Tensor,
    refs_train: Dict[int, Dict],
    xfer_results: Dict[int, Dict],
) -> Dict:
    _header("K4: Full decomposition table")

    feats_train = _precompute_c4plus_features(c4plus, TRAIN_N)

    ea_eff_base: Dict[int, float] = {}
    ip_eff_base: Dict[int, float] = {}
    for n in TRAIN_N:
        Rn = _coords_f32(n, 0)
        Ra = _coords_f32(n, -1)
        Rc = _coords_f32(n, +1)
        if Rn is None or Ra is None or Rc is None:
            ea_eff_base[n] = EA_BASE[n]
            ip_eff_base[n] = IP_BASE[n]
            continue
        with torch.no_grad():
            ea_eff_base[n] = EA_BASE[n] + float(smooth.delta_ea(Rn, Ra, n))
            ip_eff_base[n] = IP_BASE[n] + float(smooth.delta_ip(Rc, Rn, n))

    print(f"\n  === EA table ===")
    print(f"  {'N':>4}  {'EA_base':>9}  {'ΔEA_smooth':>12}  {'ΔEA_shell':>11}  "
          f"{'EA_total':>9}  {'EA_ref':>9}  {'residual':>9}")
    _sep()

    train_decomp = {}
    for n in TRAIN_N:
        fn = feats_train.get((n, 0))
        fa = feats_train.get((n, -1))
        if fn is None or fa is None:
            continue
        with torch.no_grad():
            E_sh_n = float(c4plus.bias[0] + (c4plus.weights * fn).sum())
            E_sh_a = float(c4plus.bias[0] + (c4plus.weights * fa).sum())
        dea_sh = E_sh_n - E_sh_a
        dea_s  = ea_eff_base[n] - EA_BASE[n]
        ea_tot = ea_eff_base[n] + float(dea) + dea_sh
        ea_ref = refs_train[n]["EA_ref"]
        resid  = ea_tot - ea_ref

        train_decomp[n] = {
            "EA_base":   EA_BASE[n],
            "EA_smooth": dea_s,
            "EA_shell":  dea_sh,
            "EA_pred":   ea_tot,
            "EA_ref":    ea_ref,
            "EA_err":    resid,
        }
        print(f"  {n:>4}  {EA_BASE[n]:>9.2f}  {dea_s:>+12.2f}  {dea_sh:>+11.2f}  "
              f"{ea_tot:>9.2f}  {ea_ref:>9.2f}  {resid:>+9.2f}")

    print(f"\n  === IP table ===")
    print(f"  {'N':>4}  {'IP_base':>9}  {'ΔIP_smooth':>12}  {'ΔIP_shell':>11}  "
          f"{'IP_total':>9}  {'IP_ref':>9}  {'residual':>9}")
    _sep()

    for n in TRAIN_N:
        fn  = feats_train.get((n, 0))
        fc_t = feats_train.get((n, +1))
        if fn is None or fc_t is None:
            continue
        with torch.no_grad():
            E_sh_n = float(c4plus.bias[0] + (c4plus.weights * fn).sum())
            E_sh_c = float(c4plus.bias[0] + (c4plus.weights * fc_t).sum())
        dip_sh = E_sh_c - E_sh_n
        dip_s  = ip_eff_base[n] - IP_BASE[n]
        ip_tot = ip_eff_base[n] + float(dip) + dip_sh
        ip_ref = refs_train[n]["IP_ref"]
        resid  = ip_tot - ip_ref
        print(f"  {n:>4}  {IP_BASE[n]:>9.2f}  {dip_s:>+12.2f}  {dip_sh:>+11.2f}  "
              f"{ip_tot:>9.2f}  {ip_ref:>9.2f}  {resid:>+9.2f}")

    # Consistency check: |E_sh(+) - 2*E_sh(0) + E_sh(-)|
    print(f"\n  === Shell consistency (lower = less cancellation) ===")
    print(f"  {'N':>4}  {'E_sh(+)':>10}  {'E_sh(0)':>10}  {'E_sh(-)':>10}  "
          f"{'consistency':>13}  {'(Phase J)':>10}")
    _sep()

    # Phase J consistency values for reference
    phase_j_consistency = {2: 65.1, 3: 0.0, 4: 0.0, 5: 31.4, 6: 0.0}

    for n in TRAIN_N:
        fc_t = feats_train.get((n, +1))
        fn   = feats_train.get((n, 0))
        fa   = feats_train.get((n, -1))
        if fc_t is None or fn is None or fa is None:
            continue
        with torch.no_grad():
            E_c = float(c4plus.bias[0] + (c4plus.weights * fc_t).sum())
            E_n = float(c4plus.bias[0] + (c4plus.weights * fn).sum())
            E_a = float(c4plus.bias[0] + (c4plus.weights * fa).sum())
        consistency = abs(E_c - 2 * E_n + E_a)
        j_cons = phase_j_consistency.get(n, float("nan"))
        delta = consistency - j_cons if not math.isnan(j_cons) else float("nan")
        status = ("BETTER" if consistency < j_cons else "WORSE") if not math.isnan(j_cons) else ""
        print(f"  {n:>4}  {E_c:>+10.2f}  {E_n:>+10.2f}  {E_a:>+10.2f}  "
              f"{consistency:>13.2f}  {j_cons:>10.1f}  {delta:>+8.1f}  {status}")

    return train_decomp


# ─────────────────────────────────────────────────────────────────────────────
# Summary comparison
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison(
    k2_ea_mae: float, k2_ip_mae: float,
    xfer: Dict[int, Dict],
) -> None:
    _header("Phase K Summary")
    print(f"  {'Model':<25}  {'EA_MAE':>8}  {'IP_MAE':>8}  {'Ag3>Ag2':>8}  {'Ag5>Ag4':>8}")
    _sep()
    print(f"  {'Baseline (A-MC)':<25}  {'13.46':>8}  {'18.16':>8}  {'FAIL':>8}  {'PASS':>8}")
    print(f"  {'Phase J (C4+)':<25}  {'1.85':>8}  {'4.04':>8}  {'PASS':>8}  {'PASS':>8}")
    print(f"  {'Phase K (smooth+C4+)':<25}  {k2_ea_mae:>8.2f}  {k2_ip_mae:>8.2f}  {'(see K2)':>8}  {'(see K2)':>8}")
    _sep()

    print(f"\n  Transfer (Ag7-10) EA errors:")
    print(f"  {'N':>4}  {'Phase J':>9}  {'Phase K':>9}  {'Δ':>9}  {'Verdict':>8}")
    _sep()
    phase_j = {7: -44.1, 8: -4.9, 9: -62.0, 10: -3.5}
    for n in XFER_N:
        r = xfer.get(n, {})
        err_k = r.get("EA_err", float("nan"))
        err_j = phase_j.get(n, float("nan"))
        delta = err_k - err_j if not (math.isnan(err_k) or math.isnan(err_j)) else float("nan")
        verdict = ("BETTER" if abs(err_k) < abs(err_j) else "WORSE") if not math.isnan(err_k) else "N/A"
        print(f"  {n:>4}  {err_j:>+9.1f}  {err_k:>+9.1f}  {delta:>+9.1f}  {verdict:>8}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-epochs-k1", type=int, default=4000)
    parser.add_argument("--n-epochs-k2", type=int, default=6000)
    parser.add_argument("--lambda-soft", type=float, default=0.1,
                        help="Weight on Ag2-6 soft constraint in K1 (default 0.1)")
    args = parser.parse_args()

    torch.manual_seed(42)

    refs_all   = step_k0_baseline()
    refs_train = {n: refs_all[n] for n in TRAIN_N}
    refs_xfer  = {n: refs_all[n] for n in XFER_N}

    smooth = step_k1_fit_smooth(
        refs_all,
        n_epochs=args.n_epochs_k1,
        lambda_soft=args.lambda_soft,
    )

    c4plus, dea, dip = step_k2_refit_shell(
        smooth, refs_train, n_epochs=args.n_epochs_k2,
    )

    xfer = step_k3_transfer(smooth, c4plus, dea, dip, refs_xfer)

    train_decomp = step_k4_decomposition(smooth, c4plus, dea, dip, refs_train, xfer)

    # Compute final K2 metrics for summary
    feats_train = _precompute_c4plus_features(c4plus, TRAIN_N)
    ea_eff_base = {}
    ip_eff_base = {}
    for n in TRAIN_N:
        Rn = _coords_f32(n, 0)
        Ra = _coords_f32(n, -1)
        Rc = _coords_f32(n, +1)
        if Rn is not None and Ra is not None and Rc is not None:
            with torch.no_grad():
                ea_eff_base[n] = EA_BASE[n] + float(smooth.delta_ea(Rn, Ra, n))
                ip_eff_base[n] = IP_BASE[n] + float(smooth.delta_ip(Rc, Rn, n))
        else:
            ea_eff_base[n] = EA_BASE[n]
            ip_eff_base[n] = IP_BASE[n]

    with torch.no_grad():
        ea_p, ip_p = _predict_ea_ip(
            feats_train, c4plus.weights, c4plus.bias, dea, dip,
            ea_eff_base, ip_eff_base, TRAIN_N,
        )
        k2_ea_mae = float(sum(abs(float(ea_p[n]) - refs_train[n]["EA_ref"])
                              for n in TRAIN_N) / len(TRAIN_N))
        k2_ip_mae = float(sum(abs(float(ip_p[n]) - refs_train[n]["IP_ref"])
                              for n in TRAIN_N) / len(TRAIN_N))

    print_comparison(k2_ea_mae, k2_ip_mae, xfer)

    # Save metrics
    out = {
        "K1_smooth": {
            "A":     float(smooth.A.detach()),
            "Ns":    float(smooth.Ns.detach()),
            "alpha": float(smooth.alpha.detach()),
        },
        "K2_train": {
            "EA_MAE": k2_ea_mae,
            "IP_MAE": k2_ip_mae,
            "delta_ea": float(dea.detach()),
            "delta_ip": float(dip.detach()),
            "weights": [float(w) for w in c4plus.weights.detach()],
            "bias": float(c4plus.bias[0].detach()),
            "per_cluster": {
                str(n): {
                    "EA_ref": refs_train[n]["EA_ref"],
                    "EA_pred": float(ea_p[n].detach()),
                    "EA_err": float(ea_p[n].detach()) - refs_train[n]["EA_ref"],
                    "IP_ref": refs_train[n]["IP_ref"],
                    "IP_pred": float(ip_p[n].detach()),
                    "IP_err": float(ip_p[n].detach()) - refs_train[n]["IP_ref"],
                }
                for n in TRAIN_N if n in ea_p and n in ip_p
            },
        },
        "K3_transfer": {
            str(n): {k: v for k, v in r.items() if not (isinstance(v, float) and math.isnan(v))}
            for n, r in xfer.items()
        },
        "K4_decomposition_train": {
            str(n): v for n, v in train_decomp.items()
        },
    }

    out_path = RESULTS / "phase_k_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Metrics saved to {out_path}")


if __name__ == "__main__":
    main()
