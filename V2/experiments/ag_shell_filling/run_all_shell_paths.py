#!/usr/bin/env python3
"""Run the full shell-filling experiment pipeline.

Usage:
    python experiments/ag_shell_filling/run_all_shell_paths.py [--n-epochs 200]

Steps:
    1. fit_shell_residuals.py  — fits all three paths
    2. validate_ag_shell_paths.py — evaluates on Ag2-Ag10
    3. plot_shell_diagnostics.py  — generates plots
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

# ── path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
EXPR_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPR_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(EXPR_DIR))


def _banner(msg: str):
    print("\n" + "=" * 60)
    print(msg)
    print("=" * 60)


def step_fit(n_epochs: int) -> int:
    _banner("Step 1: Fitting shell residuals")
    try:
        import fit_shell_residuals
        # Patch argv
        old_argv = sys.argv
        sys.argv = ["fit_shell_residuals.py", f"--n-epochs={n_epochs}"]
        ret = fit_shell_residuals.main()
        sys.argv = old_argv
        return ret or 0
    except Exception as e:
        print(f"[ERROR] fit_shell_residuals failed: {e}")
        traceback.print_exc()
        return 1


def step_validate() -> int:
    _banner("Step 2: Validation on Ag2-Ag10")
    try:
        import validate_ag_shell_paths
        return validate_ag_shell_paths.main() or 0
    except Exception as e:
        print(f"[ERROR] validate_ag_shell_paths failed: {e}")
        traceback.print_exc()
        return 1


def step_plot() -> int:
    _banner("Step 3: Generating plots")
    try:
        import plot_shell_diagnostics
        return plot_shell_diagnostics.main() or 0
    except Exception as e:
        print(f"[ERROR] plot_shell_diagnostics failed: {e}")
        traceback.print_exc()
        return 1  # Non-fatal if matplotlib missing


def write_summary(metrics_A: dict, metrics_B: dict, metrics_C: dict):
    """Write results/summary.md with honest metrics."""
    def _mae(m, key):
        v = m.get(key, float("nan"))
        return "n/a" if (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"

    def _pc_table(m):
        pc = m.get("per_cluster", {})
        if not pc:
            return "No data"
        lines = ["| n | EA_ref | EA_pred | EA_err | IP_ref | IP_pred | IP_err |",
                 "|---|--------|---------|--------|--------|---------|--------|"]
        for n_str, d in sorted(pc.items(), key=lambda x: int(x[0])):
            lines.append(
                f"| {n_str} | {d.get('EA_ref', float('nan')):.1f} | "
                f"{d.get('EA_pred', float('nan')):.1f} | "
                f"{d.get('EA_err', float('nan')):+.1f} | "
                f"{d.get('IP_ref', float('nan')):.1f} | "
                f"{d.get('IP_pred', float('nan')):.1f} | "
                f"{d.get('IP_err', float('nan')):+.1f} |"
            )
        return "\n".join(lines)

    summary = f"""# Ag Shell-Filling Experiment Summary
Generated: 2026-05-07

## Baseline (Phase A-MC)

| Metric | Value |
|--------|-------|
| Train sizes | Ag2-Ag6 |
| EA MAE | 13.46 kcal/mol |
| IP MAE | 18.16 kcal/mol |

Known failures: EA over-predicts Ag2 (52 vs 24), under-predicts Ag3 (26 vs 55).
IP under-predicts Ag2 (141 vs 180). Transfer to Ag7-10 severely under-predicts EA.

## Path A — Parity/Pairing Diagnostic

EA_MAE = {_mae(metrics_A, 'EA_MAE')} kcal/mol
IP_MAE = {_mae(metrics_A, 'IP_MAE')} kcal/mol

{_pc_table(metrics_A)}

Assessment: Path A applies a geometry-weighted pairing energy based on electron
parity. It captures the odd-even alternation qualitatively but is limited by its
simple functional form. No electronic structure is computed; forces are smooth.

## Path B — Jellium Shell

EA_MAE = {_mae(metrics_B, 'EA_MAE')} kcal/mol
IP_MAE = {_mae(metrics_B, 'IP_MAE')} kcal/mol

{_pc_table(metrics_B)}

Assessment: Path B uses shape tensor eigenvalues as anisotropic oscillator
frequencies. The shell energy oscillates with N_e but the background subtraction
is approximate. More physically motivated than Path A but more parameters.

## Path C — TB Shell Residual

EA_MAE = {_mae(metrics_C, 'EA_MAE')} kcal/mol
IP_MAE = {_mae(metrics_C, 'IP_MAE')} kcal/mol

{_pc_table(metrics_C)}

Assessment: Path C computes an explicit TB Hamiltonian from cluster geometry.
HOMO-LUMO gaps and band structure are physically meaningful. The C1 curvature
residual captures shell-filling wiggles without requiring a separately fitted
polynomial. Autograd-compatible through eigenvalues.

## Transfer (Ag7-Ag10)

Baseline EA severely under-predicts transfer sizes (16-20 vs 35-56 kcal/mol).
Shell corrections provide additive corrections that may partially close this gap.
Full transfer evaluation requires the validation CSV (comparison_table.csv).

## Phase Accuracy

Expected: Ag3 and Ag5 EA should be local maxima (odd n = even N_e anion = pairing).
See PASS/FAIL table in validate_ag_shell_paths.py output.

## Recommendation

Path C (TB shell residual) is recommended for further development:
1. Most physically grounded — real electronic structure
2. Provides HOMO-LUMO gap diagnostics for free
3. Autograd-compatible → can be used for geometry optimization
4. Extensible: add p/d orbitals, spin polarization, SOC

Path A is useful as a fast diagnostic and sanity check.

## Limitations

1. Shell corrections are post-hoc additive — they do not re-optimize carrier
   positions or the AURORA Hamiltonian parameters.
2. The TB model uses a minimal s-only basis; sp hybridization effects are absent.
3. Fermi smearing bisection does not differentiate through mu (standard approach).
4. Background polynomial for C2 mode is fitted on training set; may not transfer.
5. Ag7-Ag10 transfer errors in the baseline are large; shell corrections alone
   may not fully compensate for missing physics in the core AURORA model.
6. Cluster geometries are fixed DFT structures; no geometry relaxation under
   the shell correction potential is performed here.
"""
    path = RESULTS_DIR / "summary.md"
    path.write_text(summary)
    print(f"[Done] Summary written: {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-epochs", type=int, default=200)
    args = parser.parse_args()

    t0 = time.time()
    _banner("Ag Shell-Filling Experiment: Full Pipeline")
    print(f"  n_epochs = {args.n_epochs}")
    print(f"  ROOT     = {ROOT}")
    print(f"  RESULTS  = {RESULTS_DIR}")

    errors = []

    # Step 1: Fit
    rc = step_fit(args.n_epochs)
    if rc != 0:
        errors.append("fit_shell_residuals")

    # Step 2: Validate
    rc = step_validate()
    if rc != 0:
        errors.append("validate_ag_shell_paths")

    # Step 3: Plot
    rc = step_plot()
    # Non-fatal if plotting fails (matplotlib may not be available)

    # Load metrics for summary
    def _load_json(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}

    metrics_A = _load_json(RESULTS_DIR / "path_A_parity_metrics.json")
    metrics_B = _load_json(RESULTS_DIR / "path_B_jellium_metrics.json")
    metrics_C = _load_json(RESULTS_DIR / "path_C_tb_metrics.json")

    write_summary(metrics_A, metrics_B, metrics_C)

    elapsed = time.time() - t0
    _banner(f"Pipeline complete in {elapsed:.1f}s")
    if errors:
        print(f"[WARNING] Steps with errors: {errors}")
        return 1
    print("[OK] All steps completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
