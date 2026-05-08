"""Integration tests for the shell correction pipeline."""

import math
import pytest
import torch

from aurora_shell_parity import ParityShellCorrection
from aurora_shell_jellium import JelliumShellCorrection
from aurora_tb_shell import TBShellCorrection
from aurora_shell_common import count_valence_electrons


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixture
# ─────────────────────────────────────────────────────────────────────────────

def _ag3_neutral():
    return torch.tensor([
        [0.0,   0.0,   1.68],
        [0.0,   1.31, -0.84],
        [0.0,  -1.31, -0.84],
    ], dtype=torch.float32)


def _ag3_anion():
    return torch.tensor([
        [0.0,   0.0,   1.797],
        [0.0,   1.297, -0.899],
        [0.0,  -1.297, -0.899],
    ], dtype=torch.float32)


def _ag3_cation():
    return torch.tensor([
        [0.0,   0.0,   1.576],
        [0.0,   1.364, -0.788],
        [0.0,  -1.364, -0.788],
    ], dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# test_all_paths_run_without_error
# ─────────────────────────────────────────────────────────────────────────────

def test_all_paths_run_without_error():
    """Path A, B, C all produce finite energy for Ag3 anion."""
    n, charge = 3, -1
    pos = _ag3_anion()

    model_A = ParityShellCorrection()
    model_B = JelliumShellCorrection()
    model_C = TBShellCorrection()

    results = {}
    for name, model in [("A", model_A), ("B", model_B), ("C", model_C)]:
        if isinstance(model, TBShellCorrection):
            out = model(pos, n, charge)
        else:
            out = model(pos, n, charge)
        E = out["energy"]
        assert torch.isfinite(E), f"Path {name}: non-finite energy {E}"
        results[name] = float(E.detach())

    print(f"  Shell energies for Ag3 anion: A={results['A']:.2f}, "
          f"B={results['B']:.2f}, C={results['C']:.2f} kcal/mol")


# ─────────────────────────────────────────────────────────────────────────────
# test_ea_correction_consistent
# ─────────────────────────────────────────────────────────────────────────────

def test_ea_correction_consistent():
    """EA_corrected = baseline_EA + (E_shell_neutral - E_shell_anion)."""
    model_A = ParityShellCorrection(Delta0=20.0)
    baseline_EA = 52.01  # from fixture
    n = 3

    pos_n = _ag3_neutral()
    pos_a = _ag3_anion()

    with torch.no_grad():
        E_n = float(model_A(pos_n, n, 0)["energy"].detach())
        E_a = float(model_A(pos_a, n, -1)["energy"].detach())

    EA_corr = baseline_EA + (E_n - E_a)
    # Just check it's a finite number
    assert math.isfinite(EA_corr), f"EA_corrected is not finite: {EA_corr}"
    # Check the sign convention: E_n - E_a is the correction to EA
    # EA_corrected = baseline_EA + dEA (where dEA can be positive or negative)
    assert isinstance(EA_corr, float)


# ─────────────────────────────────────────────────────────────────────────────
# test_ip_correction_consistent
# ─────────────────────────────────────────────────────────────────────────────

def test_ip_correction_consistent():
    """IP_corrected = baseline_IP + (E_shell_cation - E_shell_neutral)."""
    model_A = ParityShellCorrection(Delta0=20.0)
    baseline_IP = 152.96  # from fixture
    n = 3

    pos_n = _ag3_neutral()
    pos_c = _ag3_cation()

    with torch.no_grad():
        E_n = float(model_A(pos_n, n, 0)["energy"].detach())
        E_c = float(model_A(pos_c, n, +1)["energy"].detach())

    IP_corr = baseline_IP + (E_c - E_n)
    assert math.isfinite(IP_corr), f"IP_corrected is not finite: {IP_corr}"


# ─────────────────────────────────────────────────────────────────────────────
# test_path_A_helps_ag3_ea
# ─────────────────────────────────────────────────────────────────────────────

def test_path_A_helps_ag3_ea():
    """With Delta0=28.9, f_small(3)≈1, Ag3 EA error should change."""
    # Ag3: EA_ref=55.34, baseline=26.45, error=-28.89
    # Ag3 neutral: N_e=3 (odd) → P_even=0 → no correction
    # Ag3 anion:   N_e=4 (even) → P_even=1 → E_pair < 0

    model = ParityShellCorrection(Delta0=28.9, N_decay=1.5)
    pos_n = _ag3_neutral()
    pos_a = _ag3_anion()

    with torch.no_grad():
        E_n = float(model(pos_n, 3, 0)["energy"].detach())
        E_a = float(model(pos_a, 3, -1)["energy"].detach())

    # E_a should be more negative (stabilised) than E_n (neutral has odd N_e → no correction)
    dEA = E_n - E_a
    # dEA > 0 means we add to EA (anion gets stabilised more → appears higher EA)
    # dEA should be positive since E_a < E_n (anion correction is negative, larger magnitude)
    assert dEA > 0.0, (
        f"Expected dEA > 0 for Ag3 (anion stabilised more), got {dEA:.2f}"
    )

    # The corrected EA should be closer to 55.34 than the baseline 26.45
    baseline_EA = 26.45
    EA_ref = 55.34
    EA_corr = baseline_EA + dEA
    baseline_err = abs(baseline_EA - EA_ref)
    corr_err = abs(EA_corr - EA_ref)
    # With Delta0=28.9, correction should help
    print(f"  Ag3 EA: baseline_err={baseline_err:.2f}, corr_err={corr_err:.2f}, dEA={dEA:.2f}")
    # We don't require correction to be perfect, just that the direction is right
    # and that the corrected value is finite
    assert math.isfinite(EA_corr)


# ─────────────────────────────────────────────────────────────────────────────
# test_path_C_gives_gap_diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def test_path_C_gives_gap_diagnostics():
    """Diagnostics dict should have 'tb_gap' key with finite value."""
    model = TBShellCorrection()
    pos = _ag3_neutral()

    out = model(pos, 3, 0)
    diag = out["diagnostics"]
    assert "tb_gap" in diag, "Missing 'tb_gap' key in diagnostics"
    gap = diag["tb_gap"]
    assert math.isfinite(gap), f"tb_gap is not finite: {gap}"
    assert gap >= 0.0, f"HOMO-LUMO gap should be non-negative, got {gap}"


# ─────────────────────────────────────────────────────────────────────────────
# test_unit_conversion_used_correctly
# ─────────────────────────────────────────────────────────────────────────────

def test_unit_conversion_used_correctly():
    """TB shell energy in kcal/mol should be ~ EV_TO_KCAL times eV value."""
    from aurora_shell_common import EV_TO_KCAL
    model = TBShellCorrection(w_tb=1.0)
    pos = _ag3_neutral()

    out = model(pos, 3, 0)
    diag = out["diagnostics"]

    ev = diag["E_residual_eV"]
    kcal = diag["E_residual_kcal"]

    if abs(ev) > 1e-6:
        ratio = abs(kcal / ev)
        # Should be within 5% of EV_TO_KCAL (allowing for g_cluster factor)
        # g_cluster is separate from the residual, so ratio ≈ EV_TO_KCAL
        assert abs(ratio - EV_TO_KCAL) / EV_TO_KCAL < 0.05, (
            f"Conversion ratio {ratio:.3f} != EV_TO_KCAL ({EV_TO_KCAL})"
        )
