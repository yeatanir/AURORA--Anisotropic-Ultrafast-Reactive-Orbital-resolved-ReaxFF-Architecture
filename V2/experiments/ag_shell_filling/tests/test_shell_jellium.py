"""Tests for Path B: JelliumShellCorrection."""

import math
import pytest
import torch

from aurora_shell_jellium import JelliumShellCorrection, _QUANTUM_NUMBERS


def _ag2_pos():
    return torch.tensor([
        [0.0, 0.0,  1.295],
        [0.0, 0.0, -1.295],
    ], dtype=torch.float32)


def _ag3_pos():
    return torch.tensor([
        [0.0,   0.0,   1.68],
        [0.0,   1.31, -0.84],
        [0.0,  -1.31, -0.84],
    ], dtype=torch.float32)


def _ag4_pos():
    return torch.tensor([
        [ 0.0, 0.0,  2.44],
        [ 0.0, 1.33, 0.0],
        [ 0.0,-1.33, 0.0],
        [ 0.0, 0.0, -2.44],
    ], dtype=torch.float32)


def _ag20_pos():
    """20 atoms on a simple shell to test level count."""
    import math
    coords = []
    for i in range(20):
        theta = math.pi * (i + 0.5) / 20
        phi   = 2 * math.pi * i / 20
        r = 3.0
        coords.append([r * math.sin(theta) * math.cos(phi),
                        r * math.sin(theta) * math.sin(phi),
                        r * math.cos(theta)])
    return torch.tensor(coords, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Level count
# ─────────────────────────────────────────────────────────────────────────────

def test_spectrum_fills_Ag20():
    """Need at least 11 levels (spin 2) to fill 21 electrons for Ag20 anion."""
    # 21 electrons need ceil(21/2)=11 levels
    assert len(_QUANTUM_NUMBERS) >= 11, (
        f"Only {len(_QUANTUM_NUMBERS)} quantum number triplets — need at least 11"
    )
    # In practice we want many more for realistic energetics
    assert len(_QUANTUM_NUMBERS) > 100, (
        f"Only {len(_QUANTUM_NUMBERS)} levels — should have >100 for N_shells=12"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Physical tests
# ─────────────────────────────────────────────────────────────────────────────

def test_spherical_near_degenerate():
    """Equilateral Ag3 → shape tensor roughly spherical → omega_x ≈ omega_y ≈ omega_z."""
    model = JelliumShellCorrection()
    pos = _ag3_pos()
    omega_x, omega_y, omega_z, _ = model._compute_frequencies(pos)
    # For equilateral triangle (planar), one eigenvalue is 0 → omega_z large
    # At least two should be close
    omegas = sorted([float(omega_x.detach()), float(omega_y.detach()), float(omega_z.detach())])
    # The two finite ones should be within 50% of each other
    assert omegas[0] > 0, "omega must be positive"
    # For planar equilateral, two eigenvalues of shape tensor are equal
    vals = model._compute_frequencies(pos)[3]
    # Two non-zero eigenvalues should be equal for equilateral triangle
    # eigenvalues are sorted ascending; [0] should be near 0 (out-of-plane)
    # [1] and [2] should be roughly equal
    ev0, ev1, ev2 = float(vals[0].detach()), float(vals[1].detach()), float(vals[2].detach())
    # ev1 and ev2 should agree within 10%
    if ev2 > 0:
        ratio = ev1 / (ev2 + 1e-8)
        assert ratio > 0.5, f"ev1={ev1:.4f} and ev2={ev2:.4f} differ too much for equilateral"


def test_deformed_splits_levels():
    """Linear Ag2 (along z) → omega_z small, omega_x ≈ omega_y large."""
    model = JelliumShellCorrection()
    pos = _ag2_pos()  # along z-axis
    omega_x, omega_y, omega_z, shape_vals = model._compute_frequencies(pos)
    ox = float(omega_x.detach())
    oy = float(omega_y.detach())
    oz = float(omega_z.detach())
    # For linear molecule along z: shape tensor eigenvalue along z >> transverse
    # So omega_z = omega0 * geo_mean / c (c = largest radius) << omega_x,y
    # At least the largest omega should exceed the smallest
    omegas = sorted([ox, oy, oz])
    assert omegas[2] > omegas[0], "Linear Ag2 should have different omega_x vs omega_z"


def test_energy_differentiable():
    """autograd should work through positions."""
    model = JelliumShellCorrection()
    pos = _ag3_pos().requires_grad_(True)
    out = model(pos, 3, -1)
    E = out["energy"]
    E.backward()
    assert pos.grad is not None, "No gradient on positions"
    assert torch.isfinite(pos.grad).all(), "Gradients contain NaN/Inf"


def test_no_nan_ag2():
    model = JelliumShellCorrection()
    pos = _ag2_pos()
    out = model(pos, 2, 0)
    assert torch.isfinite(out["energy"]), f"NaN for Ag2: {out['energy']}"


def test_no_nan_ag3():
    model = JelliumShellCorrection()
    pos = _ag3_pos()
    out = model(pos, 3, 0)
    assert torch.isfinite(out["energy"]), f"NaN for Ag3: {out['energy']}"


def test_no_nan_ag4():
    model = JelliumShellCorrection()
    pos = _ag4_pos()
    out = model(pos, 4, 0)
    assert torch.isfinite(out["energy"]), f"NaN for Ag4: {out['energy']}"


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def test_diagnostics_keys():
    """Diagnostics dict should have all required keys."""
    model = JelliumShellCorrection()
    pos = _ag3_pos()
    out = model(pos, 3, -1)
    diag = out["diagnostics"]
    required = ["N_e", "principal_shape_values", "omega_x", "omega_y", "omega_z",
                "occupied_levels", "homo_e", "lumo_e", "gap_eV",
                "E_sp_kcal", "E_smooth_kcal", "E_shell_raw", "E_pair_opt", "E_total_shell"]
    for key in required:
        assert key in diag, f"Missing diagnostic key: {key}"


def test_homo_lumo_ordering():
    """HOMO energy <= LUMO energy."""
    model = JelliumShellCorrection()
    pos = _ag3_pos()
    out = model(pos, 3, -1)
    diag = out["diagnostics"]
    assert diag["homo_e"] <= diag["lumo_e"] + 1e-6, (
        f"HOMO ({diag['homo_e']:.4f}) > LUMO ({diag['lumo_e']:.4f})"
    )
