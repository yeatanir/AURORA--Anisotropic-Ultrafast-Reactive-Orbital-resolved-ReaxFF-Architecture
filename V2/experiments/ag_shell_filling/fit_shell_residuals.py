"""Fit shell correction parameters to Phase A-MC baseline residuals.

Strategy:
  1. Try to load Phase A-MC checkpoint from results/ag_phaseA_multicluster.pt
  2. If not found, use FIXTURE_BASELINE
  3. Compute residuals = reference - baseline for EA and IP
  4. Fit Path A (parity), Path B (jellium), Path C (TB) parameters
  5. Save results to experiments/ag_shell_filling/results/

Usage:
    python experiments/ag_shell_filling/fit_shell_residuals.py [--n-epochs 200]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

# ── path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── fixture baseline ─────────────────────────────────────────────────────────
FIXTURE_BASELINE = {
    "source": "Phase A-MC checkpoint, 2026-05-07",
    "ea_pred": {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83},
    "ip_pred": {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67},
}

TRAIN_SIZES = [2, 3, 4, 5, 6]

# Weights for loss
W_EA = 1.0
W_IP = 0.3


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_reference_data(sizes: List[int]) -> Dict[int, Dict]:
    """Load DFT reference data for given cluster sizes."""
    try:
        from ag_clusters_dft import ea_kcal, ip_kcal, COORDS
        refs = {}
        for n in sizes:
            refs[n] = {
                "EA_ref": ea_kcal(n),
                "IP_ref": ip_kcal(n),
                "coords_neutral": COORDS.get((n, 0)),
                "coords_anion":   COORDS.get((n, -1)),
                "coords_cation":  COORDS.get((n, +1)),
            }
        return refs
    except Exception as e:
        print(f"[WARNING] Could not load reference data: {e}")
        return {}


def load_baseline(sizes: List[int], checkpoint_path: Optional[Path] = None
                  ) -> Dict[int, Dict]:
    """Load baseline predictions. Try checkpoint first, fall back to fixture."""
    baseline = {}
    loaded_from_checkpoint = False

    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            # Expect ckpt to have ea_pred, ip_pred dicts
            if "ea_pred" in ckpt and "ip_pred" in ckpt:
                for n in sizes:
                    baseline[n] = {
                        "EA_pred": float(ckpt["ea_pred"].get(n, float("nan"))),
                        "IP_pred": float(ckpt["ip_pred"].get(n, float("nan"))),
                    }
                loaded_from_checkpoint = True
                print(f"[INFO] Loaded baseline from checkpoint: {checkpoint_path}")
        except Exception as e:
            print(f"[WARNING] Could not load checkpoint {checkpoint_path}: {e}")

    if not loaded_from_checkpoint:
        print("[INFO] Using fixture baseline (Phase A-MC report values)")
        for n in sizes:
            baseline[n] = {
                "EA_pred": FIXTURE_BASELINE["ea_pred"].get(n, float("nan")),
                "IP_pred": FIXTURE_BASELINE["ip_pred"].get(n, float("nan")),
            }

    return baseline


def compute_residuals(refs: Dict, baseline: Dict, sizes: List[int]
                      ) -> Dict[int, Dict]:
    """Compute residuals: ref - baseline. Positive = baseline under-predicts."""
    residuals = {}
    for n in sizes:
        ref = refs.get(n, {})
        pred = baseline.get(n, {})
        EA_ref = ref.get("EA_ref", float("nan"))
        IP_ref = ref.get("IP_ref", float("nan"))
        EA_pred = pred.get("EA_pred", float("nan"))
        IP_pred = pred.get("IP_pred", float("nan"))
        residuals[n] = {
            "EA_resid": EA_ref - EA_pred,  # positive → we need to add energy
            "IP_resid": IP_ref - IP_pred,
            "EA_ref": EA_ref,
            "IP_ref": IP_ref,
            "EA_pred": EA_pred,
            "IP_pred": IP_pred,
        }
        print(f"  Ag{n}: EA_resid={residuals[n]['EA_resid']:+.2f}  "
              f"IP_resid={residuals[n]['IP_resid']:+.2f} kcal/mol")
    return residuals


# ─────────────────────────────────────────────────────────────────────────────
# Shell energy evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def coords_to_tensor(coords_list, dtype=torch.float32) -> Optional[torch.Tensor]:
    if coords_list is None:
        return None
    return torch.tensor(coords_list, dtype=dtype)


def eval_shell_ea_ip(model, refs: Dict, sizes: List[int],
                     residual_mode: str = "C1") -> Tuple[torch.Tensor, Dict]:
    """Evaluate shell-corrected EA/IP for all cluster sizes.

    EA_corrected = baseline_EA + [E_shell(neutral) - E_shell(anion)]
    IP_corrected = baseline_IP + [E_shell(cation)  - E_shell(neutral)]

    Returns total loss and per-size dict of predictions.
    """
    from aurora_tb_shell import TBShellCorrection
    from aurora_shell_parity import ParityShellCorrection
    from aurora_shell_jellium import JelliumShellCorrection

    predictions = {}
    losses = []

    for n in sizes:
        ref = refs.get(n, {})
        coords_n = ref.get("coords_neutral")
        coords_a = ref.get("coords_anion")
        coords_c = ref.get("coords_cation")

        if coords_n is None:
            continue

        pos_n = coords_to_tensor(coords_n)
        pos_a = coords_to_tensor(coords_a) if coords_a is not None else pos_n
        pos_c = coords_to_tensor(coords_c) if coords_c is not None else pos_n

        # Forward pass
        try:
            if isinstance(model, TBShellCorrection):
                out_n = model(pos_n, n, 0,  residual_mode=residual_mode)
                out_a = model(pos_a, n, -1, residual_mode=residual_mode)
                out_c = model(pos_c, n, +1, residual_mode=residual_mode)
            else:
                out_n = model(pos_n, n, 0)
                out_a = model(pos_a, n, -1)
                out_c = model(pos_c, n, +1)
        except Exception as e:
            print(f"  [WARNING] Ag{n} forward failed: {e}")
            continue

        E_n = out_n["energy"]
        E_a = out_a["energy"]
        E_c = out_c["energy"]

        # Shell correction to EA and IP
        # EA = E(neutral) - E(anion) + shell contribution
        # Adding shell energy to neutral and subtracting from anion:
        # EA_corr = baseline_EA + (E_shell_neutral - E_shell_anion)
        dEA = E_n - E_a
        dIP = E_c - E_n

        EA_pred_baseline = refs[n].get("EA_pred", float("nan"))
        IP_pred_baseline = refs[n].get("IP_pred", float("nan"))

        # We want to minimize: |EA_pred_baseline + dEA - EA_ref|
        EA_ref_t = torch.tensor(ref.get("EA_ref", 0.0), dtype=torch.float32)
        IP_ref_t = torch.tensor(ref.get("IP_ref", 0.0), dtype=torch.float32)
        EA_base_t = torch.tensor(float(EA_pred_baseline), dtype=torch.float32)
        IP_base_t = torch.tensor(float(IP_pred_baseline), dtype=torch.float32)

        EA_corr = EA_base_t + dEA.float()
        IP_corr = IP_base_t + dIP.float()

        loss_ea = torch.abs(EA_corr - EA_ref_t)
        loss_ip = torch.abs(IP_corr - IP_ref_t)
        losses.append(W_EA * loss_ea + W_IP * loss_ip)

        predictions[n] = {
            "EA_pred": float(EA_corr.detach()),
            "IP_pred": float(IP_corr.detach()),
            "dEA": float(dEA.detach()),
            "dIP": float(dIP.detach()),
        }

    if not losses:
        return torch.tensor(0.0), predictions
    return torch.stack(losses).mean(), predictions


# ─────────────────────────────────────────────────────────────────────────────
# Fitting routines
# ─────────────────────────────────────────────────────────────────────────────

def fit_model(model: nn.Module, refs: Dict, sizes: List[int],
              n_epochs: int = 200, lr: float = 0.05,
              residual_mode: str = "C1",
              regularization: float = 0.01,
              name: str = "model") -> Dict:
    """Fit model parameters using Adam."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_loss = float("inf")
    best_state = None

    print(f"\n[{name}] Fitting {n_epochs} epochs, lr={lr}")
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss, preds = eval_shell_ea_ip(model, refs, sizes, residual_mode=residual_mode)
        # L2 regularization on parameters
        reg = sum(p.pow(2).sum() for p in model.parameters()) * regularization
        total_loss = loss + reg
        total_loss.backward()
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if float(total_loss.detach()) < best_loss:
            best_loss = float(total_loss.detach())
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:3d}: loss={float(loss.detach()):.4f} "
                  f"total={float(total_loss.detach()):.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return preds


def cross_validate(model_factory, refs: Dict, sizes: List[int],
                   n_epochs: int = 100, name: str = "model") -> Dict:
    """Leave-one-size-out cross-validation over sizes."""
    cv_results = {}
    all_ea_errs = []
    all_ip_errs = []

    for held_out in sizes:
        train_sizes = [n for n in sizes if n != held_out]
        model = model_factory()
        train_refs = {n: refs[n] for n in train_sizes}

        try:
            fit_model(model, train_refs, train_sizes, n_epochs=n_epochs, name=f"{name}_cv{held_out}")
        except Exception as e:
            print(f"  [CV] Failed for held_out={held_out}: {e}")
            continue

        # Evaluate on held-out
        with torch.no_grad():
            _, preds = eval_shell_ea_ip(model, refs, [held_out])

        if held_out in preds:
            ea_err = abs(preds[held_out]["EA_pred"] - refs[held_out].get("EA_ref", float("nan")))
            ip_err = abs(preds[held_out]["IP_pred"] - refs[held_out].get("IP_ref", float("nan")))
            cv_results[held_out] = {"EA_err": ea_err, "IP_err": ip_err}
            all_ea_errs.append(ea_err)
            all_ip_errs.append(ip_err)

    mae_ea = sum(all_ea_errs) / len(all_ea_errs) if all_ea_errs else float("nan")
    mae_ip = sum(all_ip_errs) / len(all_ip_errs) if all_ip_errs else float("nan")
    return {"per_size": cv_results, "CV_MAE_EA": mae_ea, "CV_MAE_IP": mae_ip}


def compute_metrics(model: nn.Module, refs: Dict, sizes: List[int],
                    residual_mode: str = "C1") -> Dict:
    """Compute final metrics on all sizes."""
    with torch.no_grad():
        _, preds = eval_shell_ea_ip(model, refs, sizes, residual_mode=residual_mode)

    ea_errs, ip_errs = [], []
    per_cluster = {}
    for n in sizes:
        ref = refs.get(n, {})
        pred = preds.get(n, {})
        ea_ref = ref.get("EA_ref", float("nan"))
        ip_ref = ref.get("IP_ref", float("nan"))
        ea_pred = pred.get("EA_pred", float("nan"))
        ip_pred = pred.get("IP_pred", float("nan"))
        ea_err = abs(ea_pred - ea_ref)
        ip_err = abs(ip_pred - ip_ref)
        ea_errs.append(ea_err)
        ip_errs.append(ip_err)
        per_cluster[str(n)] = {
            "EA_ref": ea_ref, "EA_pred": ea_pred, "EA_err": ea_pred - ea_ref,
            "IP_ref": ip_ref, "IP_pred": ip_pred, "IP_err": ip_pred - ip_ref,
        }

    return {
        "EA_MAE": sum(ea_errs) / len(ea_errs) if ea_errs else float("nan"),
        "IP_MAE": sum(ip_errs) / len(ip_errs) if ip_errs else float("nan"),
        "per_cluster": per_cluster,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fit shell filling residuals")
    parser.add_argument("--n-epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    n_epochs = args.n_epochs
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (
        ROOT / "results" / "ag_phaseA_multicluster.pt"
    )

    print("=" * 60)
    print("Ag Shell-Filling Experiment: Fitting")
    print("=" * 60)

    # Load data
    print("\n[1] Loading reference data...")
    refs = load_reference_data(TRAIN_SIZES)

    print("\n[2] Loading baseline predictions...")
    baseline = load_baseline(TRAIN_SIZES, ckpt_path)
    for n in TRAIN_SIZES:
        if n in baseline and n in refs:
            refs[n]["EA_pred"] = baseline[n]["EA_pred"]
            refs[n]["IP_pred"] = baseline[n]["IP_pred"]

    print("\n[3] Computing residuals...")
    residuals = compute_residuals(refs, baseline, TRAIN_SIZES)

    # Save fixture baseline
    fixture_data = {
        "source": FIXTURE_BASELINE["source"],
        "ea_pred": {str(k): v for k, v in FIXTURE_BASELINE["ea_pred"].items()},
        "ip_pred": {str(k): v for k, v in FIXTURE_BASELINE["ip_pred"].items()},
        "residuals": {str(k): v for k, v in residuals.items()},
    }
    _save_json(fixture_data, RESULTS_DIR / "fixture_baseline_from_report.json")

    # ─── Path A: Parity ────────────────────────────────────────────────────
    print("\n[4] Path A — Parity/Pairing correction")
    from aurora_shell_parity import ParityShellCorrection

    def make_path_a():
        return ParityShellCorrection(Delta0=20.0, N_decay=1.5, alpha=1.0, z0=1.0)

    model_A = make_path_a()
    try:
        fit_model(model_A, refs, TRAIN_SIZES, n_epochs=n_epochs, name="PathA")
        cv_A = cross_validate(make_path_a, refs, TRAIN_SIZES,
                              n_epochs=max(50, n_epochs // 2), name="PathA")
        metrics_A = compute_metrics(model_A, refs, TRAIN_SIZES)
        params_A = {
            "Delta0": float(model_A.Delta0.detach()),
            "N_decay": float(torch.nn.functional.softplus(model_A.N_decay).detach() + 1e-4),
            "alpha":   float(model_A.alpha.detach()),
            "z0":      float(model_A.z0.detach()),
        }
    except Exception as e:
        print(f"  [ERROR] Path A failed: {e}")
        traceback.print_exc()
        params_A = {"error": str(e)}
        metrics_A = {"EA_MAE": float("nan"), "IP_MAE": float("nan")}
        cv_A = {}

    _save_json(params_A, RESULTS_DIR / "path_A_params.json")
    _save_json({**metrics_A, "CV": cv_A}, RESULTS_DIR / "path_A_parity_metrics.json")

    # ─── Path B: Jellium ────────────────────────────────────────────────────
    print("\n[5] Path B — Jellium shell correction")
    from aurora_shell_jellium import JelliumShellCorrection

    def make_path_b():
        return JelliumShellCorrection(w_shell=1.0, Delta_pair=5.0, omega0=0.15)

    model_B = make_path_b()
    try:
        fit_model(model_B, refs, TRAIN_SIZES, n_epochs=n_epochs, name="PathB")
        cv_B = cross_validate(make_path_b, refs, TRAIN_SIZES,
                              n_epochs=max(50, n_epochs // 2), name="PathB")
        metrics_B = compute_metrics(model_B, refs, TRAIN_SIZES)
        params_B = {
            "w_shell":    float(model_B.w_shell.detach()),
            "Delta_pair": float(model_B.Delta_pair.detach()),
            "omega0":     float(model_B.omega0.detach()),
        }
    except Exception as e:
        print(f"  [ERROR] Path B failed: {e}")
        traceback.print_exc()
        params_B = {"error": str(e)}
        metrics_B = {"EA_MAE": float("nan"), "IP_MAE": float("nan")}
        cv_B = {}

    _save_json(params_B, RESULTS_DIR / "path_B_params.json")
    _save_json({**metrics_B, "CV": cv_B}, RESULTS_DIR / "path_B_jellium_metrics.json")

    # ─── Path C: TB shell ───────────────────────────────────────────────────
    print("\n[6] Path C — TB shell residual (C1 mode)")
    from aurora_tb_shell import TBShellCorrection

    def make_path_c():
        return TBShellCorrection(w_tb=1.0)

    model_C = make_path_c()
    try:
        # Fit C1 residual
        fit_model(model_C, refs, TRAIN_SIZES, n_epochs=n_epochs,
                  residual_mode="C1", name="PathC_C1")

        # Fit polynomial coefficients for C2 using C1-fitted model's TB energies
        poly_coeffs = _fit_poly_background(model_C, refs, TRAIN_SIZES)
        model_C.poly_coeffs = poly_coeffs
        print(f"  Poly coeffs (a0,a1,a2,a3) = {poly_coeffs}")

        cv_C = cross_validate(make_path_c, refs, TRAIN_SIZES,
                              n_epochs=max(50, n_epochs // 2), name="PathC")
        metrics_C = compute_metrics(model_C, refs, TRAIN_SIZES, residual_mode="C1")
        params_C = {
            "w_tb": float(model_C.w_tb.detach()),
            "poly_coeffs": poly_coeffs,
        }
    except Exception as e:
        print(f"  [ERROR] Path C failed: {e}")
        traceback.print_exc()
        params_C = {"error": str(e)}
        metrics_C = {"EA_MAE": float("nan"), "IP_MAE": float("nan")}
        cv_C = {}

    _save_json(params_C, RESULTS_DIR / "path_C_params.json")
    _save_json({**metrics_C, "CV": cv_C}, RESULTS_DIR / "path_C_tb_metrics.json")

    # ─── Print summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("FIT SUMMARY")
    print("=" * 60)

    # Baseline metrics
    ea_errs_base = [abs(baseline.get(n, {}).get("EA_pred", float("nan")) -
                        refs.get(n, {}).get("EA_ref", float("nan"))) for n in TRAIN_SIZES]
    ip_errs_base = [abs(baseline.get(n, {}).get("IP_pred", float("nan")) -
                        refs.get(n, {}).get("IP_ref", float("nan"))) for n in TRAIN_SIZES]
    ea_errs_base = [e for e in ea_errs_base if not math.isnan(e)]
    ip_errs_base = [e for e in ip_errs_base if not math.isnan(e)]
    mae_ea_base = sum(ea_errs_base) / len(ea_errs_base) if ea_errs_base else float("nan")
    mae_ip_base = sum(ip_errs_base) / len(ip_errs_base) if ip_errs_base else float("nan")

    print(f"  Baseline: EA_MAE={mae_ea_base:.2f}  IP_MAE={mae_ip_base:.2f} kcal/mol")
    print(f"  Path A:   EA_MAE={metrics_A.get('EA_MAE', float('nan')):.2f}  "
          f"IP_MAE={metrics_A.get('IP_MAE', float('nan')):.2f} kcal/mol")
    print(f"  Path B:   EA_MAE={metrics_B.get('EA_MAE', float('nan')):.2f}  "
          f"IP_MAE={metrics_B.get('IP_MAE', float('nan')):.2f} kcal/mol")
    print(f"  Path C:   EA_MAE={metrics_C.get('EA_MAE', float('nan')):.2f}  "
          f"IP_MAE={metrics_C.get('IP_MAE', float('nan')):.2f} kcal/mol")

    print("\n[Done] Results saved to:", RESULTS_DIR)
    return 0


def _fit_poly_background(model, refs, sizes):
    """Fit polynomial background E_smooth = a0+a1*N_e+a2*N_e^(4/3)+a3*N_e^2."""
    from aurora_tb_shell import TBShellCorrection
    Ne_vals = []
    Eband_vals = []
    for n in sizes:
        ref = refs.get(n, {})
        for charge in (0, -1, +1):
            coords_key = {0: "coords_neutral", -1: "coords_anion", +1: "coords_cation"}[charge]
            coords = ref.get(coords_key)
            if coords is None:
                continue
            pos = torch.tensor(coords, dtype=torch.float32)
            from aurora_shell_common import count_valence_electrons
            N_e = count_valence_electrons(n, charge)
            try:
                with torch.no_grad():
                    H = model.build_hamiltonian(pos)
                    band_info = model.band_energy(H, N_e, zero_T=True)
                    Ne_vals.append(float(N_e))
                    Eband_vals.append(float(band_info["E_band"].detach()))
            except Exception:
                pass

    if len(Ne_vals) < 4:
        return [0.0, 0.0, 0.0, 0.0]

    import numpy as np
    Ne_arr = np.array(Ne_vals)
    Eb_arr = np.array(Eband_vals)
    # Design matrix: 1, N_e, N_e^(4/3), N_e^2
    A = np.column_stack([
        np.ones_like(Ne_arr),
        Ne_arr,
        Ne_arr ** (4.0/3.0),
        Ne_arr ** 2,
    ])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, Eb_arr, rcond=None)
        return [float(c) for c in coeffs]
    except Exception:
        return [0.0, 0.0, 0.0, 0.0]


def _save_json(data: dict, path: Path):
    """Save dict to JSON, converting non-serializable values."""
    def _convert(obj):
        if isinstance(obj, float):
            if math.isnan(obj):
                return None
            return obj
        if isinstance(obj, (int, str, bool, type(None))):
            return obj
        if isinstance(obj, dict):
            return {str(k): _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(x) for x in obj]
        return str(obj)

    with open(path, "w") as f:
        json.dump(_convert(data), f, indent=2)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    sys.exit(main())
