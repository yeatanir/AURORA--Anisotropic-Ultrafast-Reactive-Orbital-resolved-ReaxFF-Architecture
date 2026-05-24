"""Tests for V2_TB_Charging trial module."""

from __future__ import annotations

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
from aurora_tb_charging import AuroraTBCharging

DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _ag3():
    return torch.tensor([
        [0.0, 0.0, 1.68],
        [0.0, 1.31, -0.84],
        [0.0, -1.31, -0.84],
    ], device=DEVICE)


def _ag2():
    return torch.tensor([[0.0, 0.0, -1.3], [0.0, 0.0, 1.3]], device=DEVICE)


def test_feature_names_have_no_explicit_size_feature():
    m = AuroraTBCharging(device=DEVICE)
    forbidden = {"N", "NAg", "size", "n_atoms"}
    joined = " ".join(m.feature_names)
    assert not any(tok in joined for tok in forbidden)


def test_neutral_has_zero_charge_features_except_bias():
    m = AuroraTBCharging(device=DEVICE)
    f, _ = m.features(_ag3(), charge=0)
    assert torch.allclose(f, torch.zeros_like(f), atol=1e-8)


def test_charged_features_are_finite_and_distinguish_sign():
    m = AuroraTBCharging(device=DEVICE)
    f_an, info_an = m.features(_ag3(), charge=-1)
    f_cat, info_cat = m.features(_ag3(), charge=+1)
    assert torch.isfinite(f_an).all()
    assert torch.isfinite(f_cat).all()
    assert float(f_an[0]) == -1.0
    assert float(f_cat[0]) == +1.0
    assert float(f_an[1]) == pytest.approx(1.0)
    assert float(f_cat[1]) == pytest.approx(1.0)
    assert info_an["DOS_proxy"] > 0.0


def test_tb_charging_energy_is_differentiable_when_weights_nonzero():
    m = AuroraTBCharging(device=DEVICE)
    with torch.no_grad():
        m.weights[2] = 1.0
        m.weights[4] = 0.5
    R = _ag3().clone().requires_grad_(True)
    E = m(R, charge=-1)["E_tb_charging"]
    E.backward()
    assert R.grad is not None
    assert torch.isfinite(R.grad).all()


def test_aurora_net_tb_charging_default_is_frozen_and_noop():
    R = _ag2()
    elements = ["Ag", "Ag"]
    init = initialize_carriers(elements, R, mode="metal-explicit", deterministic=True)
    model = AuroraNet(elements, init, cluster_charge=-1, allow_net_charge=True).to(DEVICE)

    assert model.tb_charging.weights.requires_grad is False
    assert model.tb_charging.bias.requires_grad is False
    with torch.no_grad():
        E_default, info_default = model(R)
        E_enabled, info_enabled = model(R, enable_tb_charging=True)

    assert float(info_default["breakdown"]["E_tb_charging"].detach()) == pytest.approx(0.0, abs=1e-8)
    assert float(info_enabled["breakdown"]["E_tb_charging"].detach()) == pytest.approx(0.0, abs=1e-8)
    assert float((E_enabled - E_default).abs().detach()) == pytest.approx(0.0, abs=1e-8)


def test_aurora_net_tb_charging_enabled_contributes_when_weights_nonzero():
    R = _ag2()
    elements = ["Ag", "Ag"]
    init = initialize_carriers(elements, R, mode="metal-explicit", deterministic=True)
    model = AuroraNet(elements, init, cluster_charge=-1, allow_net_charge=True).to(DEVICE)
    with torch.no_grad():
        model.tb_charging.weights.zero_()
        model.tb_charging.weights[1] = 4.0  # q^2
        E_disabled, _ = model(R, enable_tb_charging=False)
        E_enabled, info = model(R, enable_tb_charging=True)

    reported = info["breakdown"]["E_tb_charging"]
    assert float(reported.detach()) == pytest.approx(4.0, abs=1e-5)
    assert float((E_enabled - E_disabled - reported).abs().detach()) < 1e-5
