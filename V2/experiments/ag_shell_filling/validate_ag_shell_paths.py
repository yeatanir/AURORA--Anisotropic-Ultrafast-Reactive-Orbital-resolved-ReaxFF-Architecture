"""Validate all shell correction paths on Ag2-Ag10.

Loads fitted parameters, evaluates all paths, writes comparison_table.csv.
Checks phase accuracy (even-odd EA pattern).

Usage:
    python experiments/ag_shell_filling/validate_ag_shell_paths.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

# ── path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
EXPR_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPR_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(EXPR_DIR))

# ─────────────────────────────────────────────────────────────────────────────
# Fixture baseline (used when checkpoint not available)
# ─────────────────────────────────────────────────────────────────────────────
FIXTURE_BASELINE_EA = {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83,
                        7: 16.86, 8: 18.27, 9: 19.75, 10: 18.08}
FIXTURE_BASELINE_IP = {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67}

EVAL_SIZES = list(range(2, 11))  # Ag2-Ag10
TRAIN_SIZES = list(range(2, 7))  # Ag2-Ag6


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def load_params_and_models():
    """Load fitted parameters and build models."""
    from aurora_shell_parity import ParityShellCorrection
    from aurora_shell_jellium import JelliumShellCorrection
    from aurora_tb_shell import TBShellCorrection

    # Path A
    params_A = load_json(RESULTS_DIR / "path_A_params.json")
    model_A = ParityShellCorrection(
        Delta0=params_A.get("Delta0", 20.0),
        N_decay=params_A.get("N_decay", 1.5),
        alpha=params_A.get("alpha", 1.0),
        z0=params_A.get("z0", 1.0),
    )

    # Path B
    params_B = load_json(RESULTS_DIR / "path_B_params.json")
    model_B = JelliumShellCorrection(
        w_shell=params_B.get("w_shell", 1.0),
        Delta_pair=params_B.get("Delta_pair", 5.0),
        omega0=max(params_B.get("omega0", 0.15), 1e-3),
    )

    # Path C
    params_C = load_json(RESULTS_DIR / "path_C_params.json")
    model_C = TBShellCorrection(w_tb=params_C.get("w_tb", 1.0))
    poly_coeffs = params_C.get("poly_coeffs", None)
    if poly_coeffs:
        model_C.poly_coeffs = [float(c) for c in poly_coeffs]

    return model_A, model_B, model_C


def get_coords_tensor(n: int, charge: int) -> Optional[torch.Tensor]:
    try:
        from ag_clusters_dft import COORDS
        coords = COORDS.get((n, charge))
        if coords is None:
            return None
        return torch.tensor(coords, dtype=torch.float32)
    except Exception:
        return None


def get_refs() -> Dict[int, Dict]:
    try:
        from ag_clusters_dft import ea_kcal, ip_kcal
        refs = {}
        for n in EVAL_SIZES:
            try:
                refs[n] = {"EA_ref": ea_kcal(n), "IP_ref": ip_kcal(n)}
            except Exception:
                pass
        return refs
    except Exception:
        return {}


def eval_model_ea_ip(model, n: int, residual_mode: str = "C1") -> Dict:
    """Evaluate model for Agn, return shell energies and EA/IP corrections."""
    from aurora_tb_shell import TBShellCorrection
    result = {"E_n": float("nan"), "E_a": float("nan"), "E_c": float("nan"),
              "dEA": float("nan"), "dIP": float("nan"),
              "tb_HOMO": float("nan"), "tb_LUMO": float("nan"), "tb_gap_eV": float("nan")}

    pos_n = get_coords_tensor(n, 0)
    pos_a = get_coords_tensor(n, -1)
    pos_c = get_coords_tensor(n, +1)

    if pos_n is None:
        return result

    if pos_a is None:
        pos_a = pos_n
    if pos_c is None:
        pos_c = pos_n

    try:
        with torch.no_grad():
            if isinstance(model, TBShellCorrection):
                out_n = model(pos_n, n, 0,  residual_mode=residual_mode)
                out_a = model(pos_a, n, -1, residual_mode=residual_mode)
                out_c = model(pos_c, n, +1, residual_mode=residual_mode)
            else:
                out_n = model(pos_n, n, 0)
                out_a = model(pos_a, n, -1)
                out_c = model(pos_c, n, +1)

        E_n = float(out_n["energy"].detach())
        E_a = float(out_a["energy"].detach())
        E_c = float(out_c["energy"].detach())

        result["E_n"] = E_n
        result["E_a"] = E_a
        result["E_c"] = E_c
        result["dEA"] = E_n - E_a   # positive = correction to EA
        result["dIP"] = E_c - E_n   # positive = correction to IP

        # TB-specific diagnostics
        if isinstance(model, TBShellCorrection):
            diag = out_n["diagnostics"]
            result["tb_HOMO"] = diag.get("homo_e", float("nan"))
            result["tb_LUMO"] = diag.get("lumo_e", float("nan"))
            result["tb_gap_eV"] = diag.get("tb_gap", float("nan"))

    except Exception as e:
        print(f"  [WARNING] Ag{n} model eval failed: {e}")

    return result


def main() -> int:
    print("=" * 60)
    print("Ag Shell-Filling Validation: Ag2-Ag10")
    print("=" * 60)

    refs = get_refs()
    model_A, model_B, model_C = load_params_and_models()

    rows = []
    phase_checks = []

    for n in EVAL_SIZES:
        from aurora_shell_common import count_valence_electrons, parity_projector
        N_e = count_valence_electrons(n, -1)  # anion N_e for parity
        parity = parity_projector(N_e)

        ref = refs.get(n, {})
        EA_ref = ref.get("EA_ref", float("nan"))
        IP_ref = ref.get("IP_ref", float("nan"))

        baseline_EA = FIXTURE_BASELINE_EA.get(n, float("nan"))
        baseline_IP = FIXTURE_BASELINE_IP.get(n, float("nan"))

        # Path A
        res_A = eval_model_ea_ip(model_A, n)
        pathA_EA = baseline_EA + res_A["dEA"] if not math.isnan(res_A["dEA"]) else float("nan")
        pathA_IP = baseline_IP + res_A["dIP"] if not math.isnan(res_A["dIP"]) else float("nan")

        # Path B
        res_B = eval_model_ea_ip(model_B, n)
        pathB_EA = baseline_EA + res_B["dEA"] if not math.isnan(res_B["dEA"]) else float("nan")
        pathB_IP = baseline_IP + res_B["dIP"] if not math.isnan(res_B["dIP"]) else float("nan")

        # Path C
        res_C = eval_model_ea_ip(model_C, n, residual_mode="C1")
        pathC_EA = baseline_EA + res_C["dEA"] if not math.isnan(res_C["dEA"]) else float("nan")
        pathC_IP = baseline_IP + res_C["dIP"] if not math.isnan(res_C["dIP"]) else float("nan")

        def err(pred, ref_val):
            if math.isnan(pred) or math.isnan(ref_val):
                return float("nan")
            return pred - ref_val

        row = {
            "n": n,
            "charge": -1,
            "N_e": N_e,
            "parity": parity,
            "EA_ref": EA_ref,
            "IP_ref": IP_ref,
            "baseline_EA": baseline_EA,
            "baseline_IP": baseline_IP,
            "pathA_EA": pathA_EA,
            "pathA_IP": pathA_IP,
            "pathB_EA": pathB_EA,
            "pathB_IP": pathB_IP,
            "pathC_EA": pathC_EA,
            "pathC_IP": pathC_IP,
            "baseline_EA_err": err(baseline_EA, EA_ref),
            "pathA_EA_err": err(pathA_EA, EA_ref),
            "pathB_EA_err": err(pathB_EA, EA_ref),
            "pathC_EA_err": err(pathC_EA, EA_ref),
            "baseline_IP_err": err(baseline_IP, IP_ref),
            "pathA_IP_err": err(pathA_IP, IP_ref),
            "pathB_IP_err": err(pathB_IP, IP_ref),
            "pathC_IP_err": err(pathC_IP, IP_ref),
            "shell_E_neutral_A": res_A["E_n"],
            "shell_E_anion_A": res_A["E_a"],
            "shell_E_cation_A": res_A["E_c"],
            "shell_E_neutral_C": res_C["E_n"],
            "shell_E_anion_C": res_C["E_a"],
            "shell_E_cation_C": res_C["E_c"],
            "tb_HOMO": res_C["tb_HOMO"],
            "tb_LUMO": res_C["tb_LUMO"],
            "tb_gap_eV": res_C["tb_gap_eV"],
        }
        rows.append(row)

    # Write CSV
    csv_path = RESULTS_DIR / "comparison_table.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved: {csv_path}")

    # Print summary table
    print(f"\n{'n':>3}  {'EA_ref':>8}  {'base_EA':>8}  {'A_EA':>8}  {'B_EA':>8}  {'C_EA':>8}")
    print("-" * 55)
    for row in rows:
        print(f"{row['n']:3d}  {row['EA_ref']:8.2f}  {row['baseline_EA']:8.2f}  "
              f"{row['pathA_EA']:8.2f}  {row['pathB_EA']:8.2f}  {row['pathC_EA']:8.2f}")

    # Phase accuracy checks
    print("\n[Phase accuracy checks]")
    pass_count = 0
    fail_count = 0

    def get_ea(rows_list, n_val, col):
        for r in rows_list:
            if r["n"] == n_val:
                return r[col]
        return float("nan")

    checks = [
        ("Ag3 EA > Ag2 EA (pathA)", "pathA_EA", 3, 2, ">"),
        ("Ag3 EA > Ag4 EA (pathA)", "pathA_EA", 3, 4, ">"),
        ("Ag5 EA > Ag4 EA (pathA)", "pathA_EA", 5, 4, ">"),
        ("Ag5 EA > Ag6 EA (pathA)", "pathA_EA", 5, 6, ">"),
        ("Ag3 EA > Ag2 EA (pathC)", "pathC_EA", 3, 2, ">"),
        ("Ag3 EA > Ag4 EA (pathC)", "pathC_EA", 3, 4, ">"),
        ("Ag5 EA > Ag4 EA (pathC)", "pathC_EA", 5, 4, ">"),
        ("Ag5 EA > Ag6 EA (pathC)", "pathC_EA", 5, 6, ">"),
    ]

    for desc, col, n1, n2, op in checks:
        v1 = get_ea(rows, n1, col)
        v2 = get_ea(rows, n2, col)
        if math.isnan(v1) or math.isnan(v2):
            result = "SKIP"
        elif op == ">" and v1 > v2:
            result = "PASS"
            pass_count += 1
        else:
            result = "FAIL"
            fail_count += 1
        print(f"  [{result}] {desc}: {v1:.2f} vs {v2:.2f}")

    print(f"\nPhase checks: {pass_count} PASS, {fail_count} FAIL")

    return 0


if __name__ == "__main__":
    sys.exit(main())
