"""Phase I — Constrained joint refit: charge-aware TB shell + smooth baseline.

Stages:
  J0  Fit only smooth baseline offsets (delta_EA, delta_IP) — 2 parameters
      Best purely-constant correction on top of Phase A-MC baseline.
  J1  Joint fit of C4 shell model + smooth baseline — 10 parameters
      weights[7] + bias[1] + delta_EA + delta_IP

Loss:
  L = w_EA * MAE_EA + w_IP * MAE_IP
    + lambda_shell  * mean_n(|E_shell(n, neutral)| / N_atoms)
    + lambda_base   * (delta_EA**2 + delta_IP**2)
    + lambda_cancel * |delta_EA + mean_n(E_shell_n - E_shell_a)|

LOOCV: leave-one-cluster-out over Ag2-6 (5 folds)
Transfer: Ag7-10 (coordinates available in ag_clusters_dft)

Non-negotiable constraints (inherited from experiment specification):
  - Do not modify any src/ AURORA module.
  - No GNN, no external QC calls, no per-cluster lookup tables.
  - All corrections are additive: E_total = E_baseline + delta_smooth + E_shell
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
from aurora_tb_shell_aware import ChargeAwareTBShell, FEATURE_NAMES

# ── Phase A-MC fixture baseline ───────────────────────────────────────────────
EA_BASE = {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83}
IP_BASE = {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67}

TRAIN_N  = [2, 3, 4, 5, 6]
XFER_N   = [7, 8, 9, 10]

# Loss weights
W_EA = 1.0
W_IP = 0.3


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def _coords_f32(n: int, charge: int) -> Optional[torch.Tensor]:
    try:
        from ag_clusters_dft import COORDS
        c = COORDS.get((n, charge))
        if c is None:
            c = COORDS.get((n, 0))  # fall back to neutral geometry
        return torch.tensor(c, dtype=torch.float32) if c is not None else None
    except Exception:
        return None


def _load_refs(sizes: List[int]) -> Dict[int, Dict]:
    try:
        from ag_clusters_dft import ea_kcal, ip_kcal
        return {n: {"EA_ref": ea_kcal(n), "IP_ref": ip_kcal(n)} for n in sizes}
    except Exception as e:
        print(f"[WARNING] ag_clusters_dft not available: {e}")
        return {}


def _load_xfer_baseline() -> Dict[int, Dict]:
    """Attempt to load transfer baseline predictions from a saved checkpoint."""
    xfer_ckpt = RESULTS / "ag_phaseA_multicluster_xfer.json"
    if xfer_ckpt.exists():
        with open(xfer_ckpt) as f:
            data = json.load(f)
        return {int(k): v for k, v in data.items()}
    # Fall back: return NaN (no baseline available)
    return {n: {"EA_pred": float("nan"), "IP_pred": float("nan")} for n in XFER_N}


# ─────────────────────────────────────────────────────────────────────────────
# Feature pre-computation
# ─────────────────────────────────────────────────────────────────────────────

def precompute_features(
    c4: ChargeAwareTBShell, sizes: List[int]
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Compute C4 feature vectors once for all (n, q) states.

    Positions are fixed; TB parameters are fixed buffers.
    Returns a dict (n, q) -> float32 tensor [N_FEATURES].
    """
    features = {}
    with torch.no_grad():
        for n in sizes:
            for q in [0, -1, +1]:
                R = _coords_f32(n, q)
                if R is None:
                    print(f"[WARNING] No coordinates for Ag{n} q={q:+d}")
                    continue
                f, _ = c4.extract_features(R, n, q)
                features[(n, q)] = f.detach().float()
    return features


# ─────────────────────────────────────────────────────────────────────────────
# Prediction and loss
# ─────────────────────────────────────────────────────────────────────────────

def predict_ea_ip(
    features: Dict[Tuple[int, int], torch.Tensor],
    weights: torch.Tensor,
    bias: torch.Tensor,
    delta_ea: torch.Tensor,
    delta_ip: torch.Tensor,
    ea_base: Dict[int, float],
    ip_base: Dict[int, float],
    sizes: List[int],
) -> Tuple[Dict, Dict]:
    """Compute predicted EA/IP for given shell parameters and baseline offsets."""
    ea_pred, ip_pred = {}, {}
    for n in sizes:
        if (n, 0) not in features or (n, -1) not in features or (n, +1) not in features:
            continue
        f_n = features[(n, 0)]
        f_a = features[(n, -1)]
        f_c = features[(n, +1)]
        E_n = bias[0] + (weights * f_n).sum()
        E_a = bias[0] + (weights * f_a).sum()
        E_c = bias[0] + (weights * f_c).sum()
        ea_pred[n] = ea_base[n] + delta_ea + (E_n - E_a)
        ip_pred[n] = ip_base[n] + delta_ip + (E_c - E_n)
    return ea_pred, ip_pred


def compute_loss(
    ea_pred: Dict,
    ip_pred: Dict,
    refs: Dict,
    sizes: List[int],
    weights: torch.Tensor,
    delta_ea: torch.Tensor,
    delta_ip: torch.Tensor,
    features: Dict[Tuple[int, int], torch.Tensor],
    lambda_shell: float = 0.1,
    lambda_base: float = 0.05,
    lambda_cancel: float = 0.05,
) -> Tuple[torch.Tensor, Dict]:
    """Total loss with regularization."""
    ea_errs, ip_errs = [], []
    for n in sizes:
        if n not in ea_pred or n not in refs:
            continue
        ea_errs.append(torch.abs(ea_pred[n] - refs[n]["EA_ref"]))
        ip_errs.append(torch.abs(ip_pred[n] - refs[n]["IP_ref"]))

    mae_ea = torch.stack(ea_errs).mean() if ea_errs else torch.tensor(0.0)
    mae_ip = torch.stack(ip_errs).mean() if ip_errs else torch.tensor(0.0)
    L_fit  = W_EA * mae_ea + W_IP * mae_ip

    # Regularize shell magnitude
    shell_norms = []
    for n in sizes:
        if (n, 0) in features:
            f_n = features[(n, 0)]
            n_atoms = n
            E_n_abs = torch.abs(weights @ f_n + delta_ea.detach() * 0)  # |E_shell_neutral|
            shell_norms.append(E_n_abs / n_atoms)
    L_shell = torch.stack(shell_norms).mean() if shell_norms else torch.tensor(0.0)

    # Regularize baseline offsets
    L_base = delta_ea ** 2 + delta_ip ** 2

    # Cancellation penalty: |delta_EA + mean(E_shell_n - E_shell_a)|
    ea_shifts = []
    for n in sizes:
        if (n, 0) in features and (n, -1) in features:
            f_n = features[(n, 0)]
            f_a = features[(n, -1)]
            E_n = (weights * f_n).sum()
            E_a = (weights * f_a).sum()
            ea_shifts.append(E_n - E_a)
    if ea_shifts:
        mean_shell_ea = torch.stack(ea_shifts).mean()
        L_cancel = torch.abs(delta_ea + mean_shell_ea)
    else:
        L_cancel = torch.tensor(0.0)

    L_total = L_fit + lambda_shell * L_shell + lambda_base * L_base + lambda_cancel * L_cancel

    diagnostics = {
        "L_fit":    float(L_fit.detach()),
        "L_shell":  float(L_shell.detach()),
        "L_base":   float(L_base.detach()),
        "L_cancel": float(L_cancel.detach()),
        "MAE_EA":   float(mae_ea.detach()),
        "MAE_IP":   float(mae_ip.detach()),
    }
    return L_total, diagnostics


# ─────────────────────────────────────────────────────────────────────────────
# Stage J0 — baseline-only fit
# ─────────────────────────────────────────────────────────────────────────────

def stage_j0(
    refs: Dict, sizes: List[int], n_epochs: int = 500
) -> Tuple[float, float, Dict]:
    """Fit only (delta_EA, delta_IP) — 2 parameters, no shell."""
    delta_ea = nn.Parameter(torch.tensor(0.0))
    delta_ip = nn.Parameter(torch.tensor(0.0))
    opt = optim.Adam([delta_ea, delta_ip], lr=0.5)

    for _ in range(n_epochs):
        opt.zero_grad()
        ea_errs, ip_errs = [], []
        for n in sizes:
            if n not in refs:
                continue
            ea_errs.append(torch.abs(EA_BASE[n] + delta_ea - refs[n]["EA_ref"]))
            ip_errs.append(torch.abs(IP_BASE[n] + delta_ip - refs[n]["IP_ref"]))
        loss = W_EA * torch.stack(ea_errs).mean() + W_IP * torch.stack(ip_errs).mean()
        loss.backward()
        opt.step()

    dea = float(delta_ea.detach())
    dip = float(delta_ip.detach())

    metrics = {}
    for n in sizes:
        if n not in refs:
            continue
        metrics[n] = {
            "EA_ref":  refs[n]["EA_ref"],
            "EA_pred": EA_BASE[n] + dea,
            "EA_err":  EA_BASE[n] + dea - refs[n]["EA_ref"],
            "IP_ref":  refs[n]["IP_ref"],
            "IP_pred": IP_BASE[n] + dip,
            "IP_err":  IP_BASE[n] + dip - refs[n]["IP_ref"],
        }
    mae_ea = sum(abs(v["EA_err"]) for v in metrics.values()) / len(metrics)
    mae_ip = sum(abs(v["IP_err"]) for v in metrics.values()) / len(metrics)
    print(f"  J0: delta_EA={dea:+.2f}  delta_IP={dip:+.2f}  MAE_EA={mae_ea:.2f}  MAE_IP={mae_ip:.2f}")
    return dea, dip, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Stage J1 — joint fit
# ─────────────────────────────────────────────────────────────────────────────

def stage_j1(
    c4: ChargeAwareTBShell,
    features: Dict[Tuple[int, int], torch.Tensor],
    refs: Dict,
    sizes: List[int],
    init_delta_ea: float = 0.0,
    init_delta_ip: float = 0.0,
    n_epochs: int = 2000,
    lr: float = 3e-2,
    lambda_shell: float = 0.05,
    lambda_base: float = 0.02,
    lambda_cancel: float = 0.02,
    verbose: bool = True,
) -> Tuple[Dict, Dict]:
    """Jointly fit C4 shell + baseline offsets."""
    delta_ea = nn.Parameter(torch.tensor(float(init_delta_ea)))
    delta_ip = nn.Parameter(torch.tensor(float(init_delta_ip)))

    params = [c4.weights, c4.bias, delta_ea, delta_ip]
    opt    = optim.Adam(params, lr=lr)
    sched  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in
                  {"w": c4.weights, "b": c4.bias, "dea": delta_ea, "dip": delta_ip}.items()}

    for epoch in range(n_epochs):
        opt.zero_grad()
        ea_pred, ip_pred = predict_ea_ip(
            features, c4.weights, c4.bias, delta_ea, delta_ip,
            EA_BASE, IP_BASE, sizes,
        )
        loss, diag = compute_loss(
            ea_pred, ip_pred, refs, sizes,
            c4.weights, delta_ea, delta_ip, features,
            lambda_shell, lambda_base, lambda_cancel,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()

        if float(loss.detach()) < best_loss:
            best_loss = float(loss.detach())
            best_state["w"]   = c4.weights.data.clone()
            best_state["b"]   = c4.bias.data.clone()
            best_state["dea"] = delta_ea.data.clone()
            best_state["dip"] = delta_ip.data.clone()

        if verbose and (epoch + 1) % 500 == 0:
            print(f"  epoch {epoch+1:4d}: loss={float(loss):.3f} "
                  f"MAE_EA={diag['MAE_EA']:.2f} MAE_IP={diag['MAE_IP']:.2f} "
                  f"dEA={float(delta_ea):+.2f} dIP={float(delta_ip):+.2f}")

    # Restore best
    c4.weights.data.copy_(best_state["w"])
    c4.bias.data.copy_(best_state["b"])
    dea = float(best_state["dea"])
    dip = float(best_state["dip"])

    # Final predictions
    with torch.no_grad():
        ea_pred, ip_pred = predict_ea_ip(
            features, c4.weights, c4.bias,
            torch.tensor(dea), torch.tensor(dip),
            EA_BASE, IP_BASE, sizes,
        )

    per_cluster = {}
    for n in sizes:
        if n not in ea_pred:
            continue
        per_cluster[n] = {
            "EA_ref":  refs[n]["EA_ref"],
            "EA_pred": float(ea_pred[n]),
            "EA_err":  float(ea_pred[n]) - refs[n]["EA_ref"],
            "IP_ref":  refs[n]["IP_ref"],
            "IP_pred": float(ip_pred[n]),
            "IP_err":  float(ip_pred[n]) - refs[n]["IP_ref"],
        }

    mae_ea = sum(abs(v["EA_err"]) for v in per_cluster.values()) / len(per_cluster)
    mae_ip = sum(abs(v["IP_err"]) for v in per_cluster.values()) / len(per_cluster)

    fitted_params = {
        "delta_ea":  dea,
        "delta_ip":  dip,
        "weights":   [float(w) for w in c4.weights.detach()],
        "bias":      float(c4.bias.detach()[0]),
        "feature_names": FEATURE_NAMES,
    }
    metrics = {
        "EA_MAE": mae_ea,
        "IP_MAE": mae_ip,
        "per_cluster": per_cluster,
        "params": fitted_params,
    }
    return metrics, fitted_params


# ─────────────────────────────────────────────────────────────────────────────
# LOOCV
# ─────────────────────────────────────────────────────────────────────────────

def loocv(
    features: Dict[Tuple[int, int], torch.Tensor],
    refs: Dict,
    sizes: List[int],
    n_epochs: int = 2000,
    **j1_kwargs,
) -> Dict:
    """Leave-one-cluster-out cross-validation for J1."""
    cv_errors = {}
    for held_out in sizes:
        train_sizes = [n for n in sizes if n != held_out]
        # Fresh C4 model for each fold
        c4_fold = ChargeAwareTBShell()

        metrics_fold, _ = stage_j1(
            c4_fold, features, refs, train_sizes,
            n_epochs=n_epochs, verbose=False, **j1_kwargs,
        )
        # Evaluate on held-out cluster using its pre-computed features
        dea = metrics_fold["params"]["delta_ea"]
        dip = metrics_fold["params"]["delta_ip"]
        w   = torch.tensor(metrics_fold["params"]["weights"])
        b   = torch.tensor([metrics_fold["params"]["bias"]])

        with torch.no_grad():
            ea_h, ip_h = predict_ea_ip(
                features, w, b,
                torch.tensor(dea), torch.tensor(dip),
                EA_BASE, IP_BASE, [held_out],
            )
        ea_err = float(ea_h[held_out]) - refs[held_out]["EA_ref"]
        ip_err = float(ip_h[held_out]) - refs[held_out]["IP_ref"]
        cv_errors[held_out] = {"EA_err": ea_err, "IP_err": ip_err}

    cv_mae_ea = sum(abs(v["EA_err"]) for v in cv_errors.values()) / len(cv_errors)
    cv_mae_ip = sum(abs(v["IP_err"]) for v in cv_errors.values()) / len(cv_errors)
    return {"per_size": cv_errors, "CV_MAE_EA": cv_mae_ea, "CV_MAE_IP": cv_mae_ip}


# ─────────────────────────────────────────────────────────────────────────────
# Transfer evaluation
# ─────────────────────────────────────────────────────────────────────────────

def eval_transfer(
    c4: ChargeAwareTBShell,
    fitted_params: Dict,
    refs_xfer: Dict,
    sizes: List[int],
) -> Dict:
    """Evaluate on transfer clusters using fitted C4 model."""
    dea = fitted_params["delta_ea"]
    dip = fitted_params["delta_ip"]
    w   = torch.tensor(fitted_params["weights"])
    b   = torch.tensor([fitted_params["bias"]])

    # Load transfer baseline (Phase A-MC predictions if available, else NaN)
    xfer_base = _load_xfer_baseline()

    results = {}
    with torch.no_grad():
        for n in sizes:
            R_n = _coords_f32(n, 0)
            R_a = _coords_f32(n, -1)
            R_c = _coords_f32(n, +1)
            if R_n is None:
                continue
            if R_a is None:
                R_a = R_n
            if R_c is None:
                R_c = R_n

            f_n, _ = c4.extract_features(R_n, n, 0)
            f_a, _ = c4.extract_features(R_a, n, -1)
            f_c, _ = c4.extract_features(R_c, n, +1)

            E_n = b[0] + (w * f_n).sum()
            E_a = b[0] + (w * f_a).sum()
            E_c = b[0] + (w * f_c).sum()

            ea_base = xfer_base.get(n, {}).get("EA_pred", float("nan"))
            ip_base = xfer_base.get(n, {}).get("IP_pred", float("nan"))

            ea_pred = ea_base + dea + float(E_n - E_a)
            ip_pred = ip_base + dip + float(E_c - E_n)

            ea_ref = refs_xfer.get(n, {}).get("EA_ref", float("nan"))
            ip_ref = refs_xfer.get(n, {}).get("IP_ref", float("nan"))

            results[n] = {
                "EA_ref":    ea_ref,
                "EA_base":   ea_base,
                "EA_pred":   ea_pred,
                "EA_shell":  float(E_n - E_a),
                "IP_ref":    ip_ref,
                "IP_base":   ip_base,
                "IP_pred":   ip_pred,
                "IP_shell":  float(E_c - E_n),
            }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Ordering check
# ─────────────────────────────────────────────────────────────────────────────

def check_ordering(per_cluster: Dict) -> Dict:
    """Check whether Ag3 and Ag5 are local EA maxima (odd-N clusters)."""
    ea = {n: v["EA_pred"] for n, v in per_cluster.items() if isinstance(n, int)}
    checks = {}
    if 3 in ea and 2 in ea:
        checks["Ag3>Ag2"] = {"pass": ea[3] > ea[2], "Ag2": ea[2], "Ag3": ea[3]}
    if 5 in ea and 4 in ea:
        checks["Ag5>Ag4"] = {"pass": ea[5] > ea[4], "Ag4": ea[4], "Ag5": ea[5]}
    if 3 in ea and 4 in ea:
        checks["Ag3_local_max"] = {"pass": ea[3] > ea[2] and ea[3] > ea[4]}
    if 5 in ea and 4 in ea and 6 in ea:
        checks["Ag5_local_max"] = {"pass": ea[5] > ea[4] and ea[5] > ea[6]}
    return checks


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def _sep(char="─", width=80):
    print(char * width)


def print_metrics(label: str, metrics: Dict, refs: Dict):
    print(f"\n  {label}")
    _sep()
    print(f"  {'n':>3}  {'EA_ref':>8} {'EA_pred':>8} {'EA_err':>8}  "
          f"{'IP_ref':>8} {'IP_pred':>8} {'IP_err':>8}")
    _sep()
    for n in sorted(k for k in metrics.get("per_cluster", {}).keys() if isinstance(k, int)):
        v = metrics["per_cluster"][n]
        print(f"  {n:>3}  {v['EA_ref']:>8.2f} {v['EA_pred']:>8.2f} {v['EA_err']:>+8.2f}  "
              f"  {v['IP_ref']:>8.2f} {v['IP_pred']:>8.2f} {v['IP_err']:>+8.2f}")
    _sep()
    print(f"  EA MAE = {metrics['EA_MAE']:.3f} kcal/mol   IP MAE = {metrics['IP_MAE']:.3f} kcal/mol")

    ordering = check_ordering(metrics.get("per_cluster", {}))
    print(f"\n  Ordering checks:")
    for key, val in ordering.items():
        status = "✓ PASS" if val["pass"] else "✗ FAIL"
        print(f"    {key:<20} {status}")


def print_feature_weights(c4: ChargeAwareTBShell):
    print("\n  C4 linear model weights:")
    _sep()
    for name, w in zip(FEATURE_NAMES, c4.weights.detach()):
        print(f"    {name:<16} {float(w):+.4f} kcal/mol per unit")
    print(f"    {'bias':<16} {float(c4.bias.detach()[0]):+.4f} kcal/mol")


def print_feature_table(c4: ChargeAwareTBShell, sizes: List[int]):
    print("\n  Feature vectors (pre-computed, fixed):")
    _sep()
    header = f"  {'n':>3} {'q':>3} {'Ne':>3} {'P':>2}  " + "  ".join(f"{name[:8]:>8}" for name in FEATURE_NAMES)
    print(header)
    _sep()
    for n in sizes:
        for q in [0, -1, +1]:
            R = _coords_f32(n, q)
            if R is None:
                continue
            with torch.no_grad():
                f, info = c4.extract_features(R, n, q)
            lbl = {0: "+0", -1: "-1", +1: "+1"}[q]
            vals = "  ".join(f"{float(x):>+8.3f}" for x in f)
            print(f"  {n:>3} {lbl:>3} {info['N_e']:>3} {info['P_even']:>2}  {vals}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-epochs",    type=int,   default=2000)
    parser.add_argument("--lr",          type=float, default=3e-2)
    parser.add_argument("--lambda-shell",type=float, default=0.05)
    parser.add_argument("--lambda-base", type=float, default=0.02)
    parser.add_argument("--lambda-cancel",type=float,default=0.02)
    parser.add_argument("--skip-cv",     action="store_true")
    parser.add_argument("--skip-xfer",   action="store_true")
    args = parser.parse_args()

    print("=" * 80)
    print("  PHASE I — CHARGE-AWARE TB SHELL + CONSTRAINED JOINT REFIT")
    print("=" * 80)

    refs       = _load_refs(TRAIN_N)
    refs_xfer  = _load_refs(XFER_N)
    c4         = ChargeAwareTBShell()

    # ── Feature pre-computation ──────────────────────────────────────────────
    print("\n[1] Pre-computing C4 features for Ag2-6 (all charge states)...")
    features = precompute_features(c4, TRAIN_N)
    print(f"    Computed {len(features)} feature vectors.")
    print_feature_table(c4, TRAIN_N)

    # ── Stage J0 — baseline only ─────────────────────────────────────────────
    print("\n[2] Stage J0 — baseline-only fit (delta_EA, delta_IP):")
    _sep()
    dea_j0, dip_j0, j0_per_cluster = stage_j0(refs, TRAIN_N, n_epochs=500)
    j0_mae_ea = sum(abs(v["EA_err"]) for v in j0_per_cluster.values()) / len(j0_per_cluster)
    j0_mae_ip = sum(abs(v["IP_err"]) for v in j0_per_cluster.values()) / len(j0_per_cluster)
    j0_metrics = {"EA_MAE": j0_mae_ea, "IP_MAE": j0_mae_ip, "per_cluster": j0_per_cluster}
    print_metrics("J0 results", j0_metrics, refs)

    # ── Stage J1 — joint refit ───────────────────────────────────────────────
    print("\n[3] Stage J1 — joint refit (C4 shell + baseline):")
    _sep()
    j1_metrics, fitted_params = stage_j1(
        c4, features, refs, TRAIN_N,
        init_delta_ea=dea_j0, init_delta_ip=dip_j0,
        n_epochs=args.n_epochs, lr=args.lr,
        lambda_shell=args.lambda_shell,
        lambda_base=args.lambda_base,
        lambda_cancel=args.lambda_cancel,
    )
    print_metrics("J1 results", j1_metrics, refs)
    print_feature_weights(c4)
    print(f"\n  delta_EA = {fitted_params['delta_ea']:+.3f} kcal/mol")
    print(f"  delta_IP = {fitted_params['delta_ip']:+.3f} kcal/mol")

    # ── LOOCV ────────────────────────────────────────────────────────────────
    if not args.skip_cv:
        print("\n[4] Leave-one-out cross-validation (J1):")
        _sep()
        print("  (Re-fitting 5 folds; results will be regularization-dependent)")
        cv_results = loocv(
            features, refs, TRAIN_N,
            n_epochs=args.n_epochs,
            lr=args.lr,
            lambda_shell=args.lambda_shell,
            lambda_base=args.lambda_base,
            lambda_cancel=args.lambda_cancel,
        )
        print(f"  CV MAE EA = {cv_results['CV_MAE_EA']:.3f} kcal/mol")
        print(f"  CV MAE IP = {cv_results['CV_MAE_IP']:.3f} kcal/mol")
        for n, v in sorted(cv_results["per_size"].items()):
            print(f"    Ag{n}: EA_err={v['EA_err']:+.2f}  IP_err={v['IP_err']:+.2f}")
    else:
        cv_results = {}

    # ── Transfer ─────────────────────────────────────────────────────────────
    xfer_results = {}
    if not args.skip_xfer and refs_xfer:
        print("\n[5] Transfer evaluation (Ag7-10):")
        _sep()
        print("  Note: baseline for Ag7-10 may be NaN if no checkpoint saved.")
        xfer_results = eval_transfer(c4, fitted_params, refs_xfer, XFER_N)
        for n, v in sorted(xfer_results.items()):
            print(f"  Ag{n}: EA_ref={v['EA_ref']:.1f}  EA_shell={v['EA_shell']:+.1f}  "
                  f"EA_pred={v['EA_pred']:.1f}  |  "
                  f"IP_ref={v['IP_ref']:.1f}  IP_shell={v['IP_shell']:+.1f}  IP_pred={v['IP_pred']:.1f}")

    # ── Regression check: parity flip at Delta=15 ────────────────────────────
    print("\n[6] Regression check (Phase H consistency): ungated parity flip at Delta=15")
    _sep()
    from aurora_shell_common import count_valence_electrons, parity_projector
    EA_BASE_check = EA_BASE.copy()
    delta_test = 15.0
    ea_test = {}
    for n in TRAIN_N:
        Pn = float(parity_projector(count_valence_electrons(n, 0)))
        Pa = float(parity_projector(count_valence_electrons(n, -1)))
        ea_test[n] = EA_BASE_check[n] + (-delta_test * Pn) - (-delta_test * Pa)
    flip = ea_test[3] > ea_test[2]
    print(f"  At Delta=15: EA_Ag2={ea_test[2]:.1f}  EA_Ag3={ea_test[3]:.1f}  Ag3>Ag2: {'✓ PASS' if flip else '✗ FAIL'}")

    # ── Save results ─────────────────────────────────────────────────────────
    out = {
        "J0": {"EA_MAE": j0_mae_ea, "IP_MAE": j0_mae_ip,
               "delta_ea": dea_j0, "delta_ip": dip_j0},
        "J1": j1_metrics,
        "J1_params": fitted_params,
        "CV": cv_results,
        "Transfer": {str(n): v for n, v in xfer_results.items()},
        "ordering_checks": {str(k): v for k, v in check_ordering(j1_metrics["per_cluster"]).items()},
    }
    out_path = RESULTS / "phase_i_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved → {out_path}")


if __name__ == "__main__":
    main()
