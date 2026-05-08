"""Tests for aurora_shell_common utilities."""

import math
import pytest
import torch

from aurora_shell_common import (
    EV_TO_KCAL,
    count_valence_electrons,
    parity_projector,
    smooth_coordination,
    radius_of_gyration,
    shape_tensor,
    principal_shape_values,
    cluster_gate,
)


# ─────────────────────────────────────────────────────────────────────────────
# Unit conversion
# ─────────────────────────────────────────────────────────────────────────────

def test_unit_conversion():
    """EV_TO_KCAL must be exactly 23.0605."""
    assert EV_TO_KCAL == 23.0605


# ─────────────────────────────────────────────────────────────────────────────
# count_valence_electrons
# ─────────────────────────────────────────────────────────────────────────────

def test_count_valence_Ag3_anion():
    """Ag3 anion (charge=-1): N_e = 3*1 - (-1) = 4"""
    assert count_valence_electrons(3, -1) == 4


def test_count_valence_Ag2_neutral():
    assert count_valence_electrons(2, 0) == 2


def test_count_valence_Ag2_cation():
    """Ag2 cation (charge=+1): N_e = 2 - 1 = 1"""
    assert count_valence_electrons(2, +1) == 1


def test_count_valence_Ag6_anion():
    assert count_valence_electrons(6, -1) == 7


# ─────────────────────────────────────────────────────────────────────────────
# parity_projector
# ─────────────────────────────────────────────────────────────────────────────

def test_parity_Ag3_anion():
    """N_e=4 (even) → P_even=1"""
    N_e = count_valence_electrons(3, -1)
    assert N_e == 4
    assert parity_projector(N_e) == 1


def test_parity_Ag2_anion():
    """N_e=3 (odd) → P_even=0"""
    N_e = count_valence_electrons(2, -1)
    assert N_e == 3
    assert parity_projector(N_e) == 0


def test_parity_returns_int():
    """parity_projector must return a Python int, not a tensor."""
    result = parity_projector(4)
    assert isinstance(result, int)


# ─────────────────────────────────────────────────────────────────────────────
# smooth_coordination
# ─────────────────────────────────────────────────────────────────────────────

def _ag3_triangle():
    """Equilateral triangle of Ag3, side ~2.9 Å."""
    return torch.tensor([
        [0.0,        0.0,       1.68],
        [0.0,        1.31,     -0.84],
        [0.0,       -1.31,     -0.84],
    ], dtype=torch.float32)


def test_smooth_coordination_finite():
    """No NaN for Ag3 triangle."""
    pos = _ag3_triangle()
    z_bar = smooth_coordination(pos)
    assert torch.isfinite(z_bar), f"z_bar is not finite: {z_bar}"


def test_smooth_coordination_positive():
    pos = _ag3_triangle()
    z_bar = smooth_coordination(pos)
    assert float(z_bar) > 0.0


def test_smooth_coordination_single_atom():
    """Single atom: z_bar = 0."""
    pos = torch.zeros(1, 3)
    z_bar = smooth_coordination(pos)
    assert float(z_bar) == 0.0


def test_smooth_coordination_translation_invariant():
    """z_bar should be unchanged by rigid translation."""
    pos = _ag3_triangle()
    shift = torch.tensor([10.0, -5.0, 3.0])
    z1 = smooth_coordination(pos)
    z2 = smooth_coordination(pos + shift)
    assert abs(float(z1) - float(z2)) < 1e-5


# ─────────────────────────────────────────────────────────────────────────────
# radius_of_gyration
# ─────────────────────────────────────────────────────────────────────────────

def test_radius_of_gyration_positive():
    pos = _ag3_triangle()
    Rg = radius_of_gyration(pos)
    assert float(Rg) > 0.0


def test_translation_invariance_Rg():
    """Rg unchanged after shift."""
    pos = _ag3_triangle()
    shift = torch.tensor([100.0, -50.0, 20.0])
    Rg1 = radius_of_gyration(pos)
    Rg2 = radius_of_gyration(pos + shift)
    assert abs(float(Rg1) - float(Rg2)) < 1e-4


# ─────────────────────────────────────────────────────────────────────────────
# shape_tensor
# ─────────────────────────────────────────────────────────────────────────────

def test_shape_tensor_symmetric():
    """S == S.T (symmetric)."""
    pos = _ag3_triangle()
    S = shape_tensor(pos)
    assert S.shape == (3, 3)
    assert torch.allclose(S, S.T, atol=1e-6), "Shape tensor is not symmetric"


def test_shape_tensor_psd():
    """Eigenvalues should be non-negative (positive semi-definite)."""
    pos = _ag3_triangle()
    S = shape_tensor(pos)
    eigvals = torch.linalg.eigh(S.double())[0]
    assert (eigvals >= -1e-6).all(), f"Negative eigenvalue: {eigvals}"


# ─────────────────────────────────────────────────────────────────────────────
# principal_shape_values
# ─────────────────────────────────────────────────────────────────────────────

def test_principal_shape_values_sorted():
    """Eigenvalues are sorted ascending."""
    pos = _ag3_triangle()
    vals = principal_shape_values(pos)
    assert vals.shape == (3,)
    assert float(vals[0]) <= float(vals[1]) <= float(vals[2])


def test_principal_shape_values_finite():
    pos = _ag3_triangle()
    vals = principal_shape_values(pos)
    assert torch.isfinite(vals).all()


# ─────────────────────────────────────────────────────────────────────────────
# cluster_gate
# ─────────────────────────────────────────────────────────────────────────────

def test_cluster_gate_small_cluster_near_one():
    """Small cluster (z_bar << z_bulk=8) → gate near 1."""
    pos = _ag3_triangle()
    g = cluster_gate(pos, z_bulk=8.0)
    assert float(g) > 0.8, f"Gate too small for Ag3: {float(g)}"


def test_cluster_gate_bounded():
    pos = _ag3_triangle()
    g = cluster_gate(pos)
    assert 0.0 < float(g) <= 1.0
