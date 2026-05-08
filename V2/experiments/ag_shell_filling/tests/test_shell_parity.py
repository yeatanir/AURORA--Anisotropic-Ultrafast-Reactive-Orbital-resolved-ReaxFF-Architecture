"""Tests for Path A: ParityShellCorrection."""

import math
import pytest
import torch

from aurora_shell_parity import ParityShellCorrection
from aurora_shell_common import count_valence_electrons, parity_projector


def _ag3_pos():
    return torch.tensor([
        [0.0,   0.0,   1.68],
        [0.0,   1.31, -0.84],
        [0.0,  -1.31, -0.84],
    ], dtype=torch.float32)


def _ag2_pos():
    return torch.tensor([
        [0.0, 0.0,  1.295],
        [0.0, 0.0, -1.295],
    ], dtype=torch.float32)


def _ag4_pos():
    return torch.tensor([
        [ 0.0, 0.0,  2.44],
        [ 0.0, 1.33, 0.0],
        [ 0.0,-1.33, 0.0],
        [ 0.0, 0.0, -2.44],
    ], dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Basic correctness
# ─────────────────────────────────────────────────────────────────────────────

def test_ag3_anion_gets_correction():
    """Ag3 anion: N_e=4 (even), P_even=1 → non-zero correction."""
    model = ParityShellCorrection(Delta0=20.0)
    pos = _ag3_pos()
    out = model(pos, 3, -1)
    E = out["energy"]
    diag = out["diagnostics"]
    assert diag["N_e"] == 4
    assert diag["P_even"] == 1
    # With Delta0>0 and P_even=1, correction should be negative (stabilising)
    assert float(E.detach()) < 0.0, f"Expected negative E_pair, got {float(E.detach())}"


def test_ag2_anion_no_even_correction():
    """Ag2 anion: N_e=3 (odd), P_even=0 → zero pairing correction."""
    model = ParityShellCorrection(Delta0=20.0)
    pos = _ag2_pos()
    out = model(pos, 2, -1)
    diag = out["diagnostics"]
    assert diag["N_e"] == 3
    assert diag["P_even"] == 0
    assert diag["E_pair"] == 0.0, f"Expected E_pair=0 for odd N_e, got {diag['E_pair']}"


def test_neutral_cation_consistency():
    """Check that correction depends only on N_e parity, not specifically on charge label."""
    model = ParityShellCorrection(Delta0=20.0)
    pos = _ag4_pos()

    # Ag4 neutral: N_e=4 (even) → correction
    out_n = model(pos, 4, 0)
    # Ag4 cation: N_e=3 (odd) → no correction
    out_c = model(pos, 4, +1)
    # Ag4 anion: N_e=5 (odd) → no correction
    out_a = model(pos, 4, -1)

    assert out_n["diagnostics"]["P_even"] == 1
    assert out_c["diagnostics"]["P_even"] == 0
    assert out_a["diagnostics"]["P_even"] == 0

    # Neutral should have non-zero correction, cation/anion zero
    assert abs(float(out_n["energy"].detach())) > 0.0
    assert abs(float(out_c["energy"].detach())) < 1e-9
    assert abs(float(out_a["energy"].detach())) < 1e-9


def test_energy_finite():
    """Energy should not be NaN."""
    model = ParityShellCorrection(Delta0=20.0)
    pos = _ag3_pos()
    out = model(pos, 3, -1)
    assert torch.isfinite(out["energy"]), "Energy is NaN or Inf"


# ─────────────────────────────────────────────────────────────────────────────
# Autograd
# ─────────────────────────────────────────────────────────────────────────────

def test_forces_finite():
    """torch.autograd.grad(E, positions) should be finite."""
    model = ParityShellCorrection(Delta0=20.0)
    pos = _ag3_pos().requires_grad_(True)
    out = model(pos, 3, -1)
    E = out["energy"]
    grads = torch.autograd.grad(E, pos)[0]
    assert torch.isfinite(grads).all(), f"Forces not finite: {grads}"


def test_forces_cation_ag3():
    """For odd N_e (Ag3 cation, N_e=2) P_even=1, correction exists."""
    model = ParityShellCorrection(Delta0=20.0)
    # Ag3 cation: N_e = 3 - 1 = 2 (even) → correction
    pos = _ag3_pos().requires_grad_(True)
    out = model(pos, 3, +1)
    diag = out["diagnostics"]
    assert diag["N_e"] == 2
    assert diag["P_even"] == 1
    E = out["energy"]
    grads = torch.autograd.grad(E, pos)[0]
    assert torch.isfinite(grads).all()
