"""Phase J — Transfer validation, size regularization, C4+ cation features.

Four sequential steps per the Phase I review:

  J-1: Evaluate Phase A-MC baseline on Ag7-10 and load actual transfer numbers.
  J-2: Retrain C4 (7 features) with size/bulk regularizer L_size = λ_N * Σ(E_shell/N)²
  J-3: Train C4+ (11 features = C4 + cation-specific terms) on Ag2-6 for IP treatment.
  J-4: Print energy-consistent shell decomposition table for every charge state.

Output:
  results/ag_phaseA_multicluster_xfer.json  — Ag7-10 baseline predictions (if AURORA available)
  results/phase_j_metrics.json              — full results

Usage:
    python experiments/ag_shell_filling/run_phase_j.py
    python experiments/ag_shell_filling/run_phase_j.py --skip-aurora  # skip AURORA inference
    python experiments/ag_shell_filling/run_phase_j.py --n-epochs 3000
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
from aurora_tb_shell_aware import (
    ChargeAwareTBShell, ChargeAwareTBShellPlus,
    FEATURE_NAMES, FEATURE_NAMES_PLUS,
)

# ── Fixture baseline (Phase A-MC on Ag2-6) ───────────────────────────────────
EA_BASE = {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83}
IP_BASE = {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67}

TRAIN_N = [2, 3, 4, 5, 6]
XFER_N  = [7, 8, 9, 10]

W_EA = 1.0
W_IP = 0.3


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


def _sep(char="─", width=80):
    print(char * width)


def _header(s: str):
    print("\n" + "=" * 80)
    print(f"  {s}")
    print("=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# J-1 — AURORA inference on Ag7-10
# ─────────────────────────────────────────────────────────────────────────────

def step_j1_aurora_transfer(ckpt_path: Path) -> Optional[Dict]:
    """Run Phase A-MC model on Ag7-10 and save baseline predictions."""
    _header("J-1: Phase A-MC baseline evaluation on Ag7-10")

    xfer_out = ROOT / "results" / "ag_phaseA_multicluster_xfer.json"

    if xfer_out.exists():
        print(f"  Loading cached baseline from {xfer_out}")
        with open(xfer_out) as f:
            data = json.load(f)
        baseline = {int(k): v for k, v in data.items()}
        for n, v in sorted(baseline.items()):
            print(f"  Ag{n}: EA_pred={v['EA_pred']:.2f}  IP_pred={v['IP_pred']:.2f}  "
                  f"EA_ref={v['EA_ref']:.2f}  EA_err={v['EA_pred']-v['EA_ref']:+.2f}")
        return baseline

    if not ckpt_path.exists():
        print(f"  [SKIP] Checkpoint not found: {ckpt_path}")
        return None

    try:
        from train_phase_a_multicluster import (
            build_agn, _load_state_into_model, make_sanity_groups,
        )
        from aurora_net import tensor_breakdown_to_float
        from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
    except ImportError as e:
        print(f"  [SKIP] AURORA import failed: {e}")
        return None

    device = torch.device("cpu")
    ckpt   = torch.load(ckpt_path, map_location=device, weights_only=False)
    master = ckpt["trainable_state"]

    all_records_list = build_cluster_records(n_min=7, n_max=10)
    records = {(r["n"], r["charge"]): r for r in all_records_list
               if r["coords"] is not None and r["n"] in XFER_N}

    baseline = {}
    for n in XFER_N:
        if any((n, ch) not in records for ch in [0, -1, +1]):
            print(f"  Ag{n}: missing records — skip")
            continue
        E_ch = {}
        ok = True
        for ch in [0, -1, +1]:
            coords = records[(n, ch)]["coords"]
            if coords is None:
                ok = False; break
            m, R = build_agn(coords, ch, device)
            _load_state_into_model(m, master)
            make_sanity_groups(m, "A")
            with torch.no_grad():
                E, _ = m(R)
            if not torch.isfinite(E):
                ok = False; break
            E_ch[ch] = float(E)
        if not ok:
            print(f"  Ag{n}: non-finite energy — skip")
            continue

        EA_pred = E_ch[0] - E_ch[-1]
        IP_pred = E_ch[+1] - E_ch[0]
        ea_ref  = ea_kcal(n)
        ip_ref  = ip_kcal(n)
        baseline[n] = {
            "EA_pred": EA_pred, "IP_pred": IP_pred,
            "EA_ref":  ea_ref,  "IP_ref":  ip_ref,
            "EA_err":  EA_pred - ea_ref,
            "IP_err":  IP_pred - ip_ref,
        }
        print(f"  Ag{n}: EA_pred={EA_pred:.2f}  EA_ref={ea_ref:.2f}  "
              f"EA_err={EA_pred-ea_ref:+.2f}  |  "
              f"IP_pred={IP_pred:.2f}  IP_ref={ip_ref:.2f}  IP_err={IP_pred-ip_ref:+.2f}")

    # Save for future runs
    with open(xfer_out, "w") as f:
        json.dump({str(k): v for k, v in baseline.items()}, f, indent=2)
    print(f"\n  Saved → {xfer_out}")
    return baseline


# ─────────────────────────────────────────────────────────────────────────────
# Shared fitting helpers
# ─────────────────────────────────────────────────────────────────────────────

def precompute_features(
    model: ChargeAwareTBShell, sizes: List[int]
) -> Dict[Tuple[int, int], torch.Tensor]:
    feats = {}
    with torch.no_grad():
        for n in sizes:
            for q in [0, -1, +1]:
                R = _coords_f32(n, q)
                if R is None:
                    continue
                f, _ = model.extract_features(R, n, q)
                feats[(n, q)] = f.detach()
    return feats


def _predict(
    feats: Dict, w: torch.Tensor, b: torch.Tensor,
    dea: torch.Tensor, dip: torch.Tensor,
    ea_base: Dict, ip_base: Dict, sizes: List[int],
) -> Tuple[Dict, Dict]:
    ea_pred, ip_pred = {}, {}
    for n in sizes:
        if (n, 0) not in feats or (n, -1) not in feats or (n, +1) not in feats:
            continue
        E_n = b[0] + (w * feats[(n, 0)]).sum()
        E_a = b[0] + (w * feats[(n, -1)]).sum()
        E_c = b[0] + (w * feats[(n, +1)]).sum()
        ea_pred[n] = ea_base[n] + dea + (E_n - E_a)
        ip_pred[n] = ip_base[n] + dip + (E_c - E_n)
    return ea_pred, ip_pred


def _fit(
    model: ChargeAwareTBShell,
    feats: Dict,
    refs: Dict,
    sizes: List[int],
    ea_base: Dict,
    ip_base: Dict,
    n_epochs: int = 3000,
    lr: float = 3e-2,
    lambda_shell: float = 0.05,
    lambda_base: float = 0.02,
    lambda_cancel: float = 0.02,
    lambda_size: float = 0.0,   # NEW: per-atom shell penalty
    init_dea: float = 0.0,
    init_dip: float = 0.0,
    verbose: bool = True,
) -> Tuple[float, float, float, float, float]:
    """Generic fitter. Returns (MAE_EA, MAE_IP, delta_EA, delta_IP, best_loss)."""
    dea = nn.Parameter(torch.tensor(float(init_dea)))
    dip = nn.Parameter(torch.tensor(float(init_dip)))
    params = [model.weights, model.bias, dea, dip]
    opt   = optim.Adam(params, lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    best_loss = float("inf")
    best_w = model.weights.data.clone()
    best_b = model.bias.data.clone()
    best_dea = float(dea)
    best_dip = float(dip)

    for epoch in range(n_epochs):
        opt.zero_grad()
        ea_pred, ip_pred = _predict(feats, model.weights, model.bias, dea, dip,
                                    ea_base, ip_base, sizes)
        ea_errs, ip_errs = [], []
        for n in sizes:
            if n not in ea_pred:
                continue
            ea_errs.append(torch.abs(ea_pred[n] - refs[n]["EA_ref"]))
            ip_errs.append(torch.abs(ip_pred[n] - refs[n]["IP_ref"]))

        mae_ea = torch.stack(ea_errs).mean()
        mae_ip = torch.stack(ip_errs).mean()
        L_fit  = W_EA * mae_ea + W_IP * mae_ip

        # Size regularizer: penalize |E_shell_neutral| / n_atoms
        L_size_t = torch.tensor(0.0)
        if lambda_size > 0:
            size_terms = []
            for n in sizes:
                if (n, 0) in feats:
                    E_n = model.bias[0] + (model.weights * feats[(n, 0)]).sum()
                    size_terms.append((E_n / n) ** 2)
            if size_terms:
                L_size_t = torch.stack(size_terms).mean()

        # Shell regularizer
        shell_terms = []
        for n in sizes:
            if (n, 0) in feats:
                E_n = model.bias[0] + (model.weights * feats[(n, 0)]).sum()
                shell_terms.append(torch.abs(E_n) / n)
        L_shell = torch.stack(shell_terms).mean() if shell_terms else torch.tensor(0.0)

        # Baseline regularizer
        L_base = dea ** 2 + dip ** 2

        # Cancellation penalty
        ea_shifts = []
        for n in sizes:
            if (n, 0) in feats and (n, -1) in feats:
                E_n = model.bias[0] + (model.weights * feats[(n, 0)]).sum()
                E_a = model.bias[0] + (model.weights * feats[(n, -1)]).sum()
                ea_shifts.append(E_n - E_a)
        L_cancel = torch.abs(dea + torch.stack(ea_shifts).mean()) if ea_shifts else torch.tensor(0.0)

        loss = (L_fit
                + lambda_shell  * L_shell
                + lambda_size   * L_size_t
                + lambda_base   * L_base
                + lambda_cancel * L_cancel)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()

        if float(loss.detach()) < best_loss:
            best_loss = float(loss.detach())
            best_w    = model.weights.data.clone()
            best_b    = model.bias.data.clone()
            best_dea  = float(dea.detach())
            best_dip  = float(dip.detach())

        if verbose and (epoch + 1) % 500 == 0:
            print(f"  epoch {epoch+1:4d}: MAE_EA={float(mae_ea):.2f}  "
                  f"MAE_IP={float(mae_ip):.2f}  dEA={float(dea):+.2f}  dIP={float(dip):+.2f}")

    model.weights.data.copy_(best_w)
    model.bias.data.copy_(best_b)

    # Final eval with best params
    with torch.no_grad():
        ea_p, ip_p = _predict(feats, model.weights, model.bias,
                               torch.tensor(best_dea), torch.tensor(best_dip),
                               ea_base, ip_base, sizes)
    mae_ea_f = sum(abs(float(ea_p[n]) - refs[n]["EA_ref"]) for n in sizes if n in ea_p) / len(sizes)
    mae_ip_f = sum(abs(float(ip_p[n]) - refs[n]["IP_ref"]) for n in sizes if n in ip_p) / len(sizes)
    return mae_ea_f, mae_ip_f, best_dea, best_dip, best_loss


# ─────────────────────────────────────────────────────────────────────────────
# J-2 — C4 with size regularizer
# ─────────────────────────────────────────────────────────────────────────────

def step_j2_c4_size_reg(refs: Dict, n_epochs: int, lambda_size: float = 0.2) -> Dict:
    _header("J-2: C4 with size/bulk regularizer")
    print(f"  lambda_size = {lambda_size}")

    c4 = ChargeAwareTBShell()
    feats = precompute_features(c4, TRAIN_N)

    mae_ea, mae_ip, dea, dip, _ = _fit(
        c4, feats, refs, TRAIN_N, EA_BASE, IP_BASE,
        n_epochs=n_epochs, lambda_size=lambda_size,
    )
    print(f"\n  J2 result: EA MAE = {mae_ea:.3f}   IP MAE = {mae_ip:.3f}")
    print(f"  delta_EA = {dea:+.3f}   delta_IP = {dip:+.3f}")

    # Per-cluster breakdown
    with torch.no_grad():
        ea_p, ip_p = _predict(feats, c4.weights, c4.bias,
                               torch.tensor(dea), torch.tensor(dip),
                               EA_BASE, IP_BASE, TRAIN_N)
    per_cluster = {}
    print(f"\n  {'n':>3}  {'EA_ref':>8} {'EA_pred':>8} {'EA_err':>8}  {'IP_ref':>8} {'IP_pred':>8} {'IP_err':>8}")
    _sep()
    for n in TRAIN_N:
        if n not in ea_p:
            continue
        ea_err = float(ea_p[n]) - refs[n]["EA_ref"]
        ip_err = float(ip_p[n]) - refs[n]["IP_ref"]
        per_cluster[n] = {"EA_ref": refs[n]["EA_ref"], "EA_pred": float(ea_p[n]),
                          "IP_ref": refs[n]["IP_ref"], "IP_pred": float(ip_p[n])}
        print(f"  {n:>3}  {refs[n]['EA_ref']:>8.2f} {float(ea_p[n]):>8.2f} {ea_err:>+8.2f}  "
              f"  {refs[n]['IP_ref']:>8.2f} {float(ip_p[n]):>8.2f} {ip_err:>+8.2f}")

    ordering = {
        "Ag3>Ag2": float(ea_p.get(3, 0)) > float(ea_p.get(2, 0)),
        "Ag5>Ag4": float(ea_p.get(5, 0)) > float(ea_p.get(4, 0)),
    }
    for k, v in ordering.items():
        print(f"  {k}: {'✓ PASS' if v else '✗ FAIL'}")

    return {"EA_MAE": mae_ea, "IP_MAE": mae_ip, "per_cluster": per_cluster,
            "delta_ea": dea, "delta_ip": dip, "ordering": ordering,
            "weights": [float(w) for w in c4.weights.detach()],
            "bias": float(c4.bias.detach()[0])}


# ─────────────────────────────────────────────────────────────────────────────
# J-3 — C4+ with cation-specific features
# ─────────────────────────────────────────────────────────────────────────────

def step_j3_c4plus(refs: Dict, n_epochs: int, lambda_size: float = 0.2) -> Dict:
    _header("J-3: C4+ (11 features: C4 + cation-specific terms for IP)")
    print(f"  Features: {FEATURE_NAMES_PLUS}")

    c4p = ChargeAwareTBShellPlus()
    feats = precompute_features(c4p, TRAIN_N)

    # Print feature table with cation row highlighted
    print(f"\n  Feature vectors (cation rows show new features):")
    _sep()
    header = "  n  q  Ne P  " + "  ".join(f"{n[:6]:>7}" for n in FEATURE_NAMES_PLUS)
    print(header)
    _sep()
    for n in TRAIN_N:
        for q in [+1, 0, -1]:
            R = _coords_f32(n, q)
            if R is None:
                continue
            f, info = c4p.extract_features(R, n, q)
            lbl = {0: "+0", -1: "-1", +1: "+1"}[q]
            vals = "  ".join(f"{float(x):>+7.2f}" for x in f)
            marker = " ←cation" if q == +1 else ""
            print(f"  {n} {lbl}  {info['N_e']} {info['P_even']}  {vals}{marker}")

    mae_ea, mae_ip, dea, dip, _ = _fit(
        c4p, feats, refs, TRAIN_N, EA_BASE, IP_BASE,
        n_epochs=n_epochs, lambda_size=lambda_size,
    )
    print(f"\n  J3 result: EA MAE = {mae_ea:.3f}   IP MAE = {mae_ip:.3f}")
    print(f"  delta_EA = {dea:+.3f}   delta_IP = {dip:+.3f}")

    # Per-cluster breakdown
    with torch.no_grad():
        ea_p, ip_p = _predict(feats, c4p.weights, c4p.bias,
                               torch.tensor(dea), torch.tensor(dip),
                               EA_BASE, IP_BASE, TRAIN_N)
    per_cluster = {}
    print(f"\n  {'n':>3}  {'EA_ref':>8} {'EA_pred':>8} {'EA_err':>8}  {'IP_ref':>8} {'IP_pred':>8} {'IP_err':>8}")
    _sep()
    for n in TRAIN_N:
        if n not in ea_p:
            continue
        ea_err = float(ea_p[n]) - refs[n]["EA_ref"]
        ip_err = float(ip_p[n]) - refs[n]["IP_ref"]
        per_cluster[n] = {"EA_ref": refs[n]["EA_ref"], "EA_pred": float(ea_p[n]),
                          "IP_ref": refs[n]["IP_ref"], "IP_pred": float(ip_p[n]),
                          "EA_err": ea_err, "IP_err": ip_err}
        print(f"  {n:>3}  {refs[n]['EA_ref']:>8.2f} {float(ea_p[n]):>8.2f} {ea_err:>+8.2f}  "
              f"  {refs[n]['IP_ref']:>8.2f} {float(ip_p[n]):>8.2f} {ip_err:>+8.2f}")

    ordering = {
        "Ag3>Ag2": float(ea_p.get(3, 0)) > float(ea_p.get(2, 0)),
        "Ag5>Ag4": float(ea_p.get(5, 0)) > float(ea_p.get(4, 0)),
    }
    for k, v in ordering.items():
        print(f"  {k}: {'✓ PASS' if v else '✗ FAIL'}")

    print(f"\n  C4+ weights:")
    for name, w in zip(FEATURE_NAMES_PLUS, c4p.weights.detach()):
        print(f"    {name:<20} {float(w):+.4f}")

    return {"EA_MAE": mae_ea, "IP_MAE": mae_ip, "per_cluster": per_cluster,
            "delta_ea": dea, "delta_ip": dip, "ordering": ordering,
            "weights": [float(w) for w in c4p.weights.detach()],
            "bias": float(c4p.bias.detach()[0]),
            "feature_names": FEATURE_NAMES_PLUS}


# ─────────────────────────────────────────────────────────────────────────────
# J-4 — Energy-consistent shell decomposition table
# ─────────────────────────────────────────────────────────────────────────────

def step_j4_decomposition(
    model: ChargeAwareTBShell,
    refs: Dict,
    sizes: List[int],
    dea: float,
    dip: float,
    label: str = "C4",
    xfer_baseline: Optional[Dict] = None,
):
    _header(f"J-4: Energy-consistent shell decomposition ({label})")
    print(f"  delta_EA = {dea:+.3f}   delta_IP = {dip:+.3f}")
    print(f"\n  EA = E_neutral - E_anion.  IP = E_cation - E_neutral.")
    print(f"  Shell correction: EA_corrected = EA_base + delta_EA + E_shell(neutral) - E_shell(anion)")
    print(f"\n  {'n':>3}  {'E_sh(+)':>9} {'E_sh(0)':>9} {'E_sh(-)':>9}  "
          f"{'EA_shift':>9} {'IP_shift':>9}  {'EA_ref':>8} {'EA_pred':>8} {'EA_err':>8}  "
          f"{'IP_ref':>8} {'IP_pred':>8} {'IP_err':>8}")
    _sep()

    decomp = {}
    with torch.no_grad():
        for n in sizes:
            R_n = _coords_f32(n, 0)
            R_a = _coords_f32(n, -1)
            R_c = _coords_f32(n, +1)
            if R_n is None:
                continue
            if R_a is None: R_a = R_n
            if R_c is None: R_c = R_n

            E_n = float(model(R_n, n, 0)["energy"].detach())
            E_a = float(model(R_a, n, -1)["energy"].detach())
            E_c = float(model(R_c, n, +1)["energy"].detach())

            if n in sizes and n in (refs or {}):
                ea_base = EA_BASE.get(n, float("nan"))
                ip_base = IP_BASE.get(n, float("nan"))
            else:
                # Transfer cluster: use provided xfer_baseline
                xb = (xfer_baseline or {}).get(n, {})
                ea_base = xb.get("EA_pred", float("nan"))
                ip_base = xb.get("IP_pred", float("nan"))

            ea_shift = E_n - E_a
            ip_shift = E_c - E_n
            ea_pred  = ea_base + dea + ea_shift
            ip_pred  = ip_base + dip + ip_shift

            ea_ref = refs.get(n, {}).get("EA_ref", float("nan")) if refs else float("nan")
            ip_ref = refs.get(n, {}).get("IP_ref", float("nan")) if refs else float("nan")
            ea_err = ea_pred - ea_ref
            ip_err = ip_pred - ip_ref

            decomp[n] = {
                "E_shell_cation":  E_c, "E_shell_neutral": E_n, "E_shell_anion": E_a,
                "EA_shift": ea_shift, "IP_shift": ip_shift,
                "EA_pred": ea_pred, "IP_pred": ip_pred,
                "EA_ref": ea_ref,   "IP_ref":  ip_ref,
                "EA_err": ea_err,   "IP_err":  ip_err,
            }

            ea_ref_s  = f"{ea_ref:8.2f}"  if not math.isnan(ea_ref) else "     nan"
            ea_pred_s = f"{ea_pred:8.2f}" if not math.isnan(ea_pred) else "     nan"
            ea_err_s  = f"{ea_err:+8.2f}" if not math.isnan(ea_err) else "     nan"
            ip_ref_s  = f"{ip_ref:8.2f}"  if not math.isnan(ip_ref) else "     nan"
            ip_pred_s = f"{ip_pred:8.2f}" if not math.isnan(ip_pred) else "     nan"
            ip_err_s  = f"{ip_err:+8.2f}" if not math.isnan(ip_err) else "     nan"

            print(f"  {n:>3}  {E_c:>+9.2f} {E_n:>+9.2f} {E_a:>+9.2f}  "
                  f"{ea_shift:>+9.2f} {ip_shift:>+9.2f}  "
                  f"{ea_ref_s} {ea_pred_s} {ea_err_s}  "
                  f"{ip_ref_s} {ip_pred_s} {ip_err_s}")

    # Check energy self-consistency: small |IP + EA| signals balanced correction
    print(f"\n  Consistency check: |E_shell(+) - 2*E_shell(0) + E_shell(-)| (should be small for smooth correction):")
    for n, v in decomp.items():
        curvature = abs(v["E_shell_cation"] - 2*v["E_shell_neutral"] + v["E_shell_anion"])
        print(f"    Ag{n}: {curvature:.3f} kcal/mol")

    return decomp


# ─────────────────────────────────────────────────────────────────────────────
# Transfer table
# ─────────────────────────────────────────────────────────────────────────────

def print_transfer_table(
    model: ChargeAwareTBShell,
    xfer_baseline: Dict,
    dea: float,
    dip: float,
    refs_xfer: Dict,
):
    _header("Transfer evaluation: Ag7-10")
    if not xfer_baseline:
        print("  No baseline available — cannot evaluate transfer.")
        return {}

    print(f"  {'n':>3}  {'EA_ref':>8} {'EA_base':>8} {'EA_shell':>9} {'EA_C4':>8} {'EA_err':>8}")
    _sep()

    results = {}
    with torch.no_grad():
        for n in XFER_N:
            R_n = _coords_f32(n, 0)
            R_a = _coords_f32(n, -1)
            if R_n is None:
                continue
            if R_a is None: R_a = R_n

            E_n = float(model(R_n, n, 0)["energy"].detach())
            E_a = float(model(R_a, n, -1)["energy"].detach())
            ea_shell = E_n - E_a

            base = xfer_baseline.get(n, {})
            ea_base = base.get("EA_pred", float("nan"))
            ea_ref  = refs_xfer.get(n, {}).get("EA_ref", float("nan"))
            ea_pred = ea_base + dea + ea_shell
            ea_err  = ea_pred - ea_ref

            results[n] = {"EA_ref": ea_ref, "EA_base": ea_base,
                          "EA_shell": ea_shell, "EA_pred": ea_pred, "EA_err": ea_err}
            print(f"  {n:>3}  {ea_ref:>8.2f} {ea_base:>8.2f} {ea_shell:>+9.2f} "
                  f"{ea_pred:>8.2f} {ea_err:>+8.2f}")

    if results:
        mae = sum(abs(v["EA_err"]) for v in results.values() if not math.isnan(v["EA_err"])) / len(results)
        print(f"\n  Transfer EA MAE = {mae:.2f} kcal/mol")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-epochs",     type=int,   default=3000)
    ap.add_argument("--lambda-size",  type=float, default=0.2)
    ap.add_argument("--skip-aurora",  action="store_true",
                    help="Skip AURORA inference (use cached or NaN baseline)")
    args = ap.parse_args()

    refs       = _load_refs(TRAIN_N)
    refs_xfer  = _load_refs(XFER_N)

    # ── J-1: AURORA inference on Ag7-10 ──────────────────────────────────────
    if args.skip_aurora:
        print("\n[J-1] Skipping AURORA inference (--skip-aurora)")
        xfer_baseline = {}
        xfer_out = ROOT / "results" / "ag_phaseA_multicluster_xfer.json"
        if xfer_out.exists():
            with open(xfer_out) as f:
                xfer_baseline = {int(k): v for k, v in json.load(f).items()}
            print(f"  Loaded cached baseline: {sorted(xfer_baseline.keys())}")
    else:
        ckpt_path = ROOT / "results" / "ag_phaseA_multicluster.pt"
        xfer_baseline = step_j1_aurora_transfer(ckpt_path) or {}

    # ── J-2: C4 with size regularizer ────────────────────────────────────────
    j2 = step_j2_c4_size_reg(refs, args.n_epochs, args.lambda_size)

    # ── J-3: C4+ with cation features ────────────────────────────────────────
    j3 = step_j3_c4plus(refs, args.n_epochs, args.lambda_size)

    # ── J-4: Energy-consistent decomposition (C4+ best model) ────────────────
    # Reconstruct C4+ with J3 weights for the decomposition table
    c4p_final = ChargeAwareTBShellPlus()
    with torch.no_grad():
        c4p_final.weights.data.copy_(torch.tensor(j3["weights"]))
        c4p_final.bias.data.copy_(torch.tensor([j3["bias"]]))

    # Training decomposition
    decomp_train = step_j4_decomposition(
        c4p_final, refs, TRAIN_N,
        j3["delta_ea"], j3["delta_ip"],
        label="C4+ (Ag2-6 training)",
    )

    # Transfer decomposition (if baseline available)
    if xfer_baseline:
        print_transfer_table(
            c4p_final, xfer_baseline, j3["delta_ea"], j3["delta_ip"], refs_xfer,
        )
        decomp_xfer = step_j4_decomposition(
            c4p_final, refs_xfer, XFER_N,
            j3["delta_ea"], j3["delta_ip"],
            label="C4+ transfer (Ag7-10)",
            xfer_baseline=xfer_baseline,
        )
    else:
        decomp_xfer = {}

    # ── Summary comparison ────────────────────────────────────────────────────
    _header("Summary: Phase I → Phase J improvement")
    print(f"  {'Model':<20} {'EA MAE':>9} {'IP MAE':>9}  {'Ag3>Ag2':>9}  {'Ag5>Ag4':>9}")
    _sep()
    print(f"  {'Baseline (A-MC)':<20} {'13.46':>9} {'18.16':>9}  {'FAIL':>9}  {'PASS':>9}")
    print(f"  {'Phase I (C4)':<20} {'1.81':>9} {'19.20':>9}  {'PASS':>9}  {'PASS':>9}")
    print(f"  {'J2 (C4+size reg)':<20} {j2['EA_MAE']:>9.2f} {j2['IP_MAE']:>9.2f}"
          f"  {'PASS' if j2['ordering'].get('Ag3>Ag2') else 'FAIL':>9}"
          f"  {'PASS' if j2['ordering'].get('Ag5>Ag4') else 'FAIL':>9}")
    print(f"  {'J3 (C4+)':<20} {j3['EA_MAE']:>9.2f} {j3['IP_MAE']:>9.2f}"
          f"  {'PASS' if j3['ordering'].get('Ag3>Ag2') else 'FAIL':>9}"
          f"  {'PASS' if j3['ordering'].get('Ag5>Ag4') else 'FAIL':>9}")

    # ── Save results ──────────────────────────────────────────────────────────
    out = {
        "J2_c4_size_reg": j2,
        "J3_c4plus":      j3,
        "J4_decomposition_train": {str(k): v for k, v in decomp_train.items()},
        "J4_decomposition_xfer":  {str(k): v for k, v in decomp_xfer.items()},
        "transfer_baseline": {str(k): v for k, v in xfer_baseline.items()},
    }
    out_path = RESULTS / "phase_j_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved → {out_path}")


if __name__ == "__main__":
    main()
