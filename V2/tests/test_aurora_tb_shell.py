"""Tests for the V2_TB_Shell source module and AuroraNet integration.

Run from V2/:
    python -m pytest tests/test_aurora_tb_shell.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aurora_active_space import initialize_carriers
from aurora_net import AuroraNet
from aurora_tb_shell import AuroraTBShell, count_ag_valence_electrons, seventh_order_taper

DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _ag2():
    return torch.tensor([[0.0, 0.0, -1.30], [0.0, 0.0, 1.30]], device=DEVICE)


def _ag3():
    return torch.tensor([
        [0.0, 0.0, 1.68],
        [0.0, 1.31, -0.84],
        [0.0, -1.31, -0.84],
    ], device=DEVICE)


def test_count_ag_valence_electrons():
    assert count_ag_valence_electrons(3, -1) == 4
    assert count_ag_valence_electrons(3, 0) == 3
    assert count_ag_valence_electrons(3, +1) == 2


def test_hamiltonian_is_symmetric_and_spectrum_finite():
    tb = AuroraTBShell(device=DEVICE)
    H = tb.build_hamiltonian(_ag3())
    assert H.shape == (3, 3)
    assert torch.allclose(H, H.T, atol=1e-10)
    evals = torch.linalg.eigh(H)[0]
    assert torch.isfinite(evals).all()


def test_seventh_order_taper_vanishes_smoothly_at_cutoff():
    r = torch.tensor([6.0], device=DEVICE, requires_grad=True)
    y = seventh_order_taper(r, r_on=4.0, r_cut=6.0).sum()
    y.backward()
    assert float(y.detach()) == pytest.approx(0.0, abs=1e-8)
    assert r.grad is not None
    assert float(r.grad.abs().detach()) == pytest.approx(0.0, abs=1e-8)


def test_hopping_is_dead_at_cutoff():
    tb = AuroraTBShell(device=DEVICE)
    R = torch.tensor([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], device=DEVICE)
    H = tb.build_hamiltonian(R)
    assert float(H[0, 1].abs().detach()) == pytest.approx(0.0, abs=1e-10)


def test_bo_detached_mode_blocks_bo_gradients():
    tb = AuroraTBShell(device=DEVICE)
    bo_raw = torch.full((3, 3), 0.5, device=DEVICE, requires_grad=True)
    bo = bo_raw - torch.diag(torch.diag(bo_raw))
    R = _ag3().clone().requires_grad_(True)
    H = tb.build_hamiltonian(R, bo_full=bo, bo_mode="detached")
    E = tb.band_energy(H, n_electrons=3)["E_band_eV"]
    E.backward()
    assert R.grad is not None
    assert bo_raw.grad is None


def test_bo_full_mode_allows_bo_gradients():
    tb = AuroraTBShell(device=DEVICE)
    bo_raw = torch.full((3, 3), 0.5, device=DEVICE, requires_grad=True)
    bo = bo_raw - torch.diag(torch.diag(bo_raw))
    H = tb.build_hamiltonian(_ag3(), bo_full=bo, bo_mode="full")
    E = tb.band_energy(H, n_electrons=3)["E_band_eV"]
    E.backward()
    assert bo_raw.grad is not None
    assert bo_raw.grad.abs().max().item() > 1e-8


def test_qeff_detached_mode_blocks_qeff_gradients():
    tb = AuroraTBShell(device=DEVICE)
    with torch.no_grad():
        tb.lambda_qeff.fill_(0.25)
    Q = torch.tensor([0.1, -0.2, 0.1], device=DEVICE, requires_grad=True)
    R = _ag3().clone().requires_grad_(True)
    H = tb.build_hamiltonian(R, Q_eff=Q, qeff_mode="detached")
    E = tb.band_energy(H, n_electrons=3)["E_band_eV"]
    E.backward()
    assert R.grad is not None
    assert Q.grad is None


def test_bo_mode_changes_spectrum_without_shape_errors():
    tb = AuroraTBShell(device=DEVICE)
    bo = torch.zeros(3, 3, device=DEVICE)
    bo[0, 1] = bo[1, 0] = 1.0
    H_off = tb.build_hamiltonian(_ag3(), bo_mode="off")
    H_bo = tb.build_hamiltonian(_ag3(), bo_full=bo, bo_mode="detached")
    assert H_off.shape == H_bo.shape
    assert float((H_off - H_bo).abs().max().detach()) > 1e-6


def test_zero_bo_does_not_delete_spatial_hopping():
    tb = AuroraTBShell(device=DEVICE)
    bo = torch.zeros(3, 3, device=DEVICE)
    H_off = tb.build_hamiltonian(_ag3(), bo_mode="off")
    H_bo = tb.build_hamiltonian(_ag3(), bo_full=bo, bo_mode="detached")
    assert torch.allclose(H_off, H_bo, atol=1e-10)


def test_ag3_anion_occupations_sum_to_four():
    tb = AuroraTBShell(device=DEVICE)
    H = tb.build_hamiltonian(_ag3())
    band = tb.band_energy(H, n_electrons=4)
    assert abs(float(band["occ"].sum().detach()) - 4.0) < 0.05


def test_band_energy_reports_ipr_and_dos_proxy():
    tb = AuroraTBShell(device=DEVICE)
    H = tb.build_hamiltonian(_ag3())
    band = tb.band_energy(H, n_electrons=4)
    assert "frontier_ipr" in band
    assert "dos_proxy" in band
    assert 0.0 < float(band["frontier_ipr"].detach()) <= 1.0
    assert float(band["dos_proxy"].detach()) > 0.0


def test_features_distinguish_same_electron_count_states():
    tb = AuroraTBShell(device=DEVICE)
    f_ag3_anion, info_a = tb.features(_ag3(), charge=-1)
    R4 = torch.cat([_ag3(), torch.tensor([[2.6, 0.0, 0.0]], device=DEVICE)], dim=0)
    f_ag4_neutral, info_n = tb.features(R4, charge=0)

    assert info_a["N_e"] == info_n["N_e"] == 4.0
    # q, q*P_even, NAg*P_even distinguish Ag3- from Ag4 neutral.
    assert float(f_ag3_anion[3]) == -1.0
    assert float(f_ag4_neutral[3]) == 0.0
    assert float(f_ag3_anion[5]) != float(f_ag4_neutral[5])


def test_tb_shell_energy_is_differentiable_when_weights_nonzero():
    tb = AuroraTBShell(device=DEVICE)
    with torch.no_grad():
        tb.weights[0] = 1.0
        tb.weights[1] = 0.5
    R = _ag3().clone().requires_grad_(True)
    E = tb(R, charge=-1)["E_tb_shell"]
    E.backward()
    assert R.grad is not None
    assert torch.isfinite(R.grad).all()


def test_invariance_translation_rotation_permutation():
    tb = AuroraTBShell(device=DEVICE)
    with torch.no_grad():
        tb.weights[0] = 1.0
        tb.weights[1] = 0.5
        tb.weights[5] = -0.1
    R = _ag3()
    shift = torch.tensor([3.0, -2.0, 0.7], device=DEVICE)
    angle = math.pi / 5.0
    Q = torch.tensor([
        [math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle), math.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ], device=DEVICE)
    E0 = tb(R, charge=0)["E_tb_shell"]
    Es = tb(R + shift, charge=0)["E_tb_shell"]
    Er = tb(R @ Q.T, charge=0)["E_tb_shell"]
    Ep = tb(R[[2, 0, 1]], charge=0)["E_tb_shell"]
    assert float((E0 - Es).abs().detach()) < 1e-5
    assert float((E0 - Er).abs().detach()) < 1e-5
    assert float((E0 - Ep).abs().detach()) < 1e-5


def test_aurora_net_tb_shell_default_is_frozen_and_noop():
    R = _ag2()
    elements = ["Ag", "Ag"]
    init = initialize_carriers(elements, R, mode="metal-explicit", deterministic=True)
    model = AuroraNet(elements, init, cluster_charge=0).to(DEVICE)

    assert model.tb_shell.weights.requires_grad is False
    assert model.tb_shell.bias.requires_grad is False
    with torch.no_grad():
        E_default, info_default = model(R)
        E_enabled, info_enabled = model(R, enable_tb_shell=True)

    assert float(info_default["breakdown"]["E_tb_shell"].detach()) == pytest.approx(0.0, abs=1e-8)
    assert float(info_enabled["breakdown"]["E_tb_shell"].detach()) == pytest.approx(0.0, abs=1e-8)
    assert float((E_enabled - E_default).abs().detach()) == pytest.approx(0.0, abs=1e-8)


def test_aurora_net_tb_shell_enabled_contributes_when_weights_nonzero():
    R = _ag2()
    elements = ["Ag", "Ag"]
    init = initialize_carriers(elements, R, mode="metal-explicit", deterministic=True)
    model = AuroraNet(elements, init, cluster_charge=0).to(DEVICE)
    with torch.no_grad():
        model.tb_shell.weights.zero_()
        model.tb_shell.weights[2] = 3.0  # P_even for Ag2 neutral is 1
        E_disabled, _ = model(R, enable_tb_shell=False)
        E_enabled, info = model(R, enable_tb_shell=True)

    reported = info["breakdown"]["E_tb_shell"]
    assert float(reported.detach()) == pytest.approx(3.0, abs=1e-5)
    assert float((E_enabled - E_disabled - reported).abs().detach()) < 1e-5


def test_aurora_net_accepts_tb_coupling_modes():
    R = _ag2()
    elements = ["Ag", "Ag"]
    init = initialize_carriers(elements, R, mode="metal-explicit", deterministic=True)
    model = AuroraNet(elements, init, cluster_charge=0).to(DEVICE)
    with torch.no_grad():
        model.tb_shell.weights[0] = 1.0
        E, info = model(R, enable_tb_shell=True, tb_bo_mode="detached", tb_qeff_mode="detached")
    assert torch.isfinite(E)
    assert info["tb_shell"]["bo_mode"] == "detached"
    assert info["tb_shell"]["qeff_mode"] == "detached"


def test_dense_eigensolver_warning_threshold():
    tb = AuroraTBShell(device=DEVICE, dense_warn_n=2)
    with pytest.warns(RuntimeWarning, match="dense diagonalization"):
        tb.build_hamiltonian(_ag3())
