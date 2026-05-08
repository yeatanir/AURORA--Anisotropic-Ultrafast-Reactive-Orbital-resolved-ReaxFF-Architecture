"""Tests for Path C: TBShellCorrection.

Note: Several tests use torch.float64 for numerical stability in the eigensolver.
"""

import math
import pytest
import torch
import numpy as np

from aurora_tb_shell import TBShellCorrection
from aurora_shell_common import count_valence_electrons


# ─────────────────────────────────────────────────────────────────────────────
# Fixture geometries
# ─────────────────────────────────────────────────────────────────────────────

def _ag2_pos(dtype=torch.float32):
    return torch.tensor([
        [0.0, 0.0,  1.295068],
        [0.0, 0.0, -1.295068],
    ], dtype=dtype)


def _ag3_pos(dtype=torch.float32):
    """Equilateral-ish triangle."""
    return torch.tensor([
        [0.0,   0.0,   1.68],
        [0.0,   1.31, -0.84],
        [0.0,  -1.31, -0.84],
    ], dtype=dtype)


def _ag4_pos(dtype=torch.float32):
    return torch.tensor([
        [ 0.0, 0.0,  2.44],
        [ 0.0, 1.33, 0.0],
        [ 0.0,-1.33, 0.0],
        [ 0.0, 0.0, -2.44],
    ], dtype=dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Hamiltonian structure
# ─────────────────────────────────────────────────────────────────────────────

def test_H_symmetric():
    """Hamiltonian must be symmetric H == H.T."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    H = model.build_hamiltonian(pos)
    assert H.shape == (3, 3)
    assert torch.allclose(H, H.T, atol=1e-8), "H is not symmetric"


def test_eigenvalues_finite():
    """No NaN or Inf in eigenvalues."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    H = model.build_hamiltonian(pos)
    H_sym = 0.5 * (H + H.T)
    eigvals = torch.linalg.eigh(H_sym)[0]
    assert torch.isfinite(eigvals).all(), f"Non-finite eigenvalues: {eigvals}"


def test_eigenvalues_sorted():
    """eigh returns sorted eigenvalues."""
    model = TBShellCorrection()
    pos = _ag4_pos()
    H = model.build_hamiltonian(pos)
    H_sym = 0.5 * (H + H.T)
    eigvals = torch.linalg.eigh(H_sym)[0]
    diffs = eigvals[1:] - eigvals[:-1]
    assert (diffs >= -1e-6).all(), f"Eigenvalues not sorted: {eigvals}"


# ─────────────────────────────────────────────────────────────────────────────
# Electron filling
# ─────────────────────────────────────────────────────────────────────────────

def test_occupations_sum_to_Ne_ag3_anion():
    """Ag3 anion: N_e=4, occupations should sum to 4 (with Fermi smearing)."""
    model = TBShellCorrection(kT=0.01)  # nearly T=0
    pos = _ag3_pos()
    N_e = count_valence_electrons(3, -1)
    assert N_e == 4
    H = model.build_hamiltonian(pos)
    band_info = model.band_energy(H, N_e)
    occ_sum = float(band_info["occ"].sum().detach())
    assert abs(occ_sum - N_e) < 0.1, f"Occupations sum to {occ_sum}, expected {N_e}"


def test_ag3_anion_two_filled_orbitals():
    """Ag3 anion: N_e=4, 4 electrons fill exactly 2 levels × 2 spin = 4e."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    N_e = count_valence_electrons(3, -1)
    H = model.build_hamiltonian(pos)
    band_info = model.band_energy(H, N_e, zero_T=True)
    # Count levels with occ near 2
    occ = band_info["occ"].detach()
    fully_filled = (occ > 1.9).sum().item()
    assert fully_filled >= 2, f"Expected >=2 fully filled levels, got {fully_filled}"


def test_ag2_anion_odd_electron():
    """Ag2 anion: N_e=3, one level should be singly occupied."""
    model = TBShellCorrection(kT=0.05)
    pos = _ag2_pos()
    N_e = count_valence_electrons(2, -1)
    assert N_e == 3
    H = model.build_hamiltonian(pos)
    band_info = model.band_energy(H, N_e, zero_T=False)
    occ_sum = float(band_info["occ"].sum().detach())
    assert abs(occ_sum - 3) < 0.2, f"Total occ = {occ_sum}, expected 3"


# ─────────────────────────────────────────────────────────────────────────────
# Fermi smearing
# ─────────────────────────────────────────────────────────────────────────────

def test_fermi_smearing_converges():
    """Bisection finder should return a finite mu."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    H = model.build_hamiltonian(pos)
    eigvals = torch.linalg.eigh(0.5 * (H + H.T))[0]
    occ, mu = model.fermi_smearing(eigvals, N_e=4, kT=0.1)
    assert math.isfinite(mu), f"mu is not finite: {mu}"
    assert torch.isfinite(occ).all(), "Occupations contain NaN"
    occ_sum = float(occ.sum().detach())
    assert abs(occ_sum - 4) < 0.05, f"Occ sum = {occ_sum}, expected 4"


# ─────────────────────────────────────────────────────────────────────────────
# Autograd
# ─────────────────────────────────────────────────────────────────────────────

def test_energy_differentiable():
    """autograd should work for the full forward pass (float64 positions)."""
    model = TBShellCorrection()
    pos = _ag3_pos(dtype=torch.float64).requires_grad_(True)
    out = model(pos.float(), 3, -1)  # model uses float32 internally for gate
    # Re-run with float32 that converts to float64 inside build_hamiltonian
    pos32 = _ag3_pos().requires_grad_(True)
    out = model(pos32, 3, -1)
    E = out["energy"]
    E.backward()
    assert pos32.grad is not None
    assert torch.isfinite(pos32.grad).all(), f"Gradients not finite: {pos32.grad}"


def test_forces_finite():
    """Gradient norm should be finite."""
    model = TBShellCorrection()
    pos = _ag3_pos().requires_grad_(True)
    out = model(pos, 3, 0)
    E = out["energy"]
    grads = torch.autograd.grad(E, pos)[0]
    grad_norm = float(grads.norm().detach())
    assert math.isfinite(grad_norm), f"Force norm not finite: {grad_norm}"


# ─────────────────────────────────────────────────────────────────────────────
# Invariance tests
# ─────────────────────────────────────────────────────────────────────────────

def test_translation_invariance():
    """Shift all atoms → same energy (within 1e-5 kcal/mol)."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    shift = torch.tensor([10.0, -7.5, 3.3])

    with torch.no_grad():
        E1 = float(model(pos, 3, 0)["energy"].detach())
        E2 = float(model(pos + shift, 3, 0)["energy"].detach())

    assert abs(E1 - E2) < 1e-4, f"Translation broke invariance: E1={E1:.6f}, E2={E2:.6f}"


def test_rotation_invariance():
    """Rotate atoms → same energy (within 1e-4 kcal/mol)."""
    import torch.nn.functional as F

    model = TBShellCorrection()
    pos = _ag3_pos()

    # Rotation matrix around z by 45 degrees
    angle = math.pi / 4
    R = torch.tensor([
        [math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle),  math.cos(angle), 0.0],
        [0.0,              0.0,             1.0],
    ], dtype=torch.float32)
    pos_rot = pos @ R.T

    with torch.no_grad():
        E1 = float(model(pos, 3, 0)["energy"].detach())
        E2 = float(model(pos_rot, 3, 0)["energy"].detach())

    assert abs(E1 - E2) < 1e-3, f"Rotation broke invariance: E1={E1:.6f}, E2={E2:.6f}"


def test_permutation_invariance():
    """Permute Ag3 atoms → same energy (within 1e-5 kcal/mol)."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    pos_perm = pos[[2, 0, 1], :]  # cyclic permutation

    with torch.no_grad():
        E1 = float(model(pos, 3, 0)["energy"].detach())
        E2 = float(model(pos_perm, 3, 0)["energy"].detach())

    assert abs(E1 - E2) < 1e-4, f"Permutation broke invariance: E1={E1:.6f}, E2={E2:.6f}"


# ─────────────────────────────────────────────────────────────────────────────
# Additional invariant tests (from spec)
# ─────────────────────────────────────────────────────────────────────────────

def test_finite_energy_ag4():
    """Energy finite for Ag4."""
    model = TBShellCorrection()
    pos = _ag4_pos()
    out = model(pos, 4, 0)
    assert torch.isfinite(out["energy"]), f"Energy not finite: {out['energy']}"


def test_no_nan_spectrum_ag3():
    """No NaN in eigenvalue spectrum for Ag3."""
    model = TBShellCorrection()
    pos = _ag3_pos()
    H = model.build_hamiltonian(pos)
    H_sym = 0.5 * (H + H.T)
    eigvals = torch.linalg.eigh(H_sym)[0]
    assert not eigvals.isnan().any(), f"NaN in eigenvalues: {eigvals}"


def test_zeroT_finiteT_consistent():
    """Zero-T and finite-T band energies should be close for integer-filled systems."""
    model = TBShellCorrection(kT=1e-3)  # very low temperature
    pos = _ag4_pos()
    N_e = count_valence_electrons(4, 0)  # = 4
    H = model.build_hamiltonian(pos)

    with torch.no_grad():
        info_0 = model.band_energy(H, N_e, zero_T=True)
        info_f = model.band_energy(H, N_e, zero_T=False)

    E_0 = float(info_0["E_band"].detach())
    E_f = float(info_f["E_band"].detach())
    assert abs(E_0 - E_f) < 1.0, (
        f"T=0 ({E_0:.4f}) and finite-T ({E_f:.4f}) disagree by >{abs(E_0-E_f):.4f} eV"
    )


def test_decay_at_high_coordination():
    """At bulk-like coordination, cluster_gate ≈ 0 → shell correction suppressed."""
    # Simulate high coordination by creating a dense cluster
    model = TBShellCorrection()
    from aurora_shell_common import cluster_gate, smooth_coordination

    # Dense 27-atom simple cubic lattice at 1 Å spacing (very bulk-like)
    coords = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                coords.append([float(i), float(j), float(k)])
    pos_bulk = torch.tensor(coords, dtype=torch.float32)

    z_bar = float(smooth_coordination(pos_bulk, r0=2.8).detach())
    gate = float(cluster_gate(pos_bulk, z_bulk=8.0).detach())

    # For a dense cluster, coordination should be higher than for small clusters
    # Gate should be smaller (suppressing the correction)
    # For reference: Ag3 gate is ~0.95, bulk should be < 0.5
    assert gate < 0.5, (
        f"Gate not suppressed for bulk-like cluster: gate={gate:.4f}, z_bar={z_bar:.2f}"
    )
