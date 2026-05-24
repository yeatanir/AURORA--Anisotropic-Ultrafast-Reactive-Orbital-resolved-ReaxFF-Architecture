"""Tests for the isolated V2_Spline basis and Ne correction.

Run from V2/:
    cd src && python -m pytest ../tests/test_aurora_spline.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aurora_carrier_offset import CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE
from aurora_active_space import initialize_carriers
from aurora_net import AuroraNet
from aurora_spline import AuroraNESplineCorrection, CubicBSplineBasis

DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def test_cubic_basis_partition_of_unity_inside_domain():
    basis = CubicBSplineBasis(r_min=0.0, r_max=6.0, n_basis=12).to(DEVICE)
    r = torch.linspace(0.05, 5.95, 37, device=DEVICE)
    B = basis(r)
    assert B.shape == (37, 12)
    assert torch.all(B >= -1e-7)
    assert torch.allclose(B.sum(dim=-1), torch.ones_like(r), atol=1e-5)


def test_cubic_basis_has_finite_gradients():
    basis = CubicBSplineBasis(r_min=0.0, r_max=6.0, n_basis=12).to(DEVICE)
    r = torch.tensor([0.7, 1.4, 2.8, 4.2], device=DEVICE, requires_grad=True)
    y = (basis(r) ** 2).sum()
    y.backward()
    assert r.grad is not None
    assert torch.isfinite(r.grad).all()


def test_ne_spline_zero_init_is_exact_zero():
    m = AuroraNESplineCorrection(n_basis=10, device=DEVICE)
    R = torch.tensor([[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], device=DEVICE)
    x = torch.tensor([[1.0, 0.0, 0.0]], device=DEVICE)
    c0 = torch.ones(1, device=DEVICE)
    c1 = torch.zeros(1, 3, device=DEVICE)
    C2 = torch.zeros(1, 3, 3, device=DEVICE)
    ct = torch.tensor([CARRIER_TYPE_INJECTED_ELECTRON], device=DEVICE)
    out = m(R, x, c0, c1, C2, ct)
    assert float(out["E_ne_spline"].detach()) == pytest.approx(0.0, abs=1e-8)


def test_ne_spline_carrier_type_selects_coefficients():
    m = AuroraNESplineCorrection(n_basis=8, device=DEVICE)
    with torch.no_grad():
        m.coeff.zero_()
        m.coeff[CARRIER_TYPE_INJECTED_ELECTRON, 0, :] = 1.0
        m.coeff[CARRIER_TYPE_INJECTED_HOLE, 0, :] = 2.0

    R = torch.tensor([[0.0, 0.0, 0.0]], device=DEVICE)
    x = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=DEVICE)
    c0 = torch.ones(2, device=DEVICE)
    c1 = torch.zeros(2, 3, device=DEVICE)
    C2 = torch.zeros(2, 3, 3, device=DEVICE)
    ct = torch.tensor([CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE],
                      device=DEVICE)
    E = m(R, x, c0, c1, C2, ct)["E_ne_spline"]
    assert float(E.detach()) == pytest.approx(3.0, abs=1e-5)


def test_ne_spline_gradients_flow_to_position_and_coefficients():
    m = AuroraNESplineCorrection(n_basis=10, device=DEVICE)
    with torch.no_grad():
        vals = torch.linspace(-1.0, 1.0, 10, device=DEVICE)
        m.coeff[CARRIER_TYPE_INJECTED_ELECTRON, 0, :] = vals

    R = torch.tensor([[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], device=DEVICE)
    x = torch.tensor([[1.1, 0.2, 0.0]], device=DEVICE, requires_grad=True)
    c0 = torch.ones(1, device=DEVICE)
    c1 = torch.zeros(1, 3, device=DEVICE)
    C2 = torch.zeros(1, 3, 3, device=DEVICE)
    ct = torch.tensor([CARRIER_TYPE_INJECTED_ELECTRON], device=DEVICE)

    E = m(R, x, c0, c1, C2, ct)["E_ne_spline"]
    E.backward()

    assert x.grad is not None
    assert x.grad.abs().max().item() > 1e-8
    assert m.coeff.grad is not None
    assert m.coeff.grad[CARRIER_TYPE_INJECTED_ELECTRON].abs().max().item() > 1e-8


def test_aurora_net_ne_spline_default_is_frozen_and_noop():
    R = torch.tensor([[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], device=DEVICE)
    elements = ["Ag", "Ag"]
    init = initialize_carriers(elements, R, mode="metal-explicit", deterministic=True)
    model = AuroraNet(elements, init).to(DEVICE)

    assert model.ne_spline.coeff.requires_grad is False
    with torch.no_grad():
        E_default, info_default = model(R)
        E_enabled, info_enabled = model(R, enable_ne_spline=True)

    assert float(info_default["breakdown"]["E_ne_spline"].detach()) == pytest.approx(0.0, abs=1e-8)
    assert float(info_enabled["breakdown"]["E_ne_spline"].detach()) == pytest.approx(0.0, abs=1e-8)
    assert float((E_enabled - E_default).abs().detach()) == pytest.approx(0.0, abs=1e-8)


def test_aurora_net_ne_spline_enabled_contributes_when_coefficients_nonzero():
    R = torch.tensor([[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], device=DEVICE)
    elements = ["Ag", "Ag"]
    init = initialize_carriers(
        elements,
        R,
        mode="metal-explicit",
        injected_electrons=1,
        deterministic=True,
    )
    model = AuroraNet(elements, init, allow_net_charge=True).to(DEVICE)
    with torch.no_grad():
        model.ne_spline.coeff.zero_()
        model.ne_spline.coeff[CARRIER_TYPE_INJECTED_ELECTRON, 0, :] = 0.5
        E_disabled, _ = model(R, enable_ne_spline=False)
        E_enabled, info = model(R, enable_ne_spline=True)

    delta = E_enabled - E_disabled
    reported = info["breakdown"]["E_ne_spline"]
    assert float(reported.detach()) > 0.0
    assert float((delta - reported).abs().detach()) < 1e-5
