"""Smoke tests for AURORA V2 correction invariants.

Run from the repo root:
    cd V2/src && python -m pytest ../tests/test_aurora_v2.py -v
"""

from __future__ import annotations

import io
import sys
import unittest.mock as mock
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import initialize_carriers
from aurora_net import AuroraNet
from aurora_parameter_groups import (
    compatible_load_trainable_state,
    make_parameter_groups,
    remap_element_vector,
    remap_element_matrix,
)
from ReaxFF_lite import AuroraHostLattice
from train_aurora_clusters import build_model_for_item, phase_loss


# ─── Helpers ─────────────────────────────────────────────────────────────────

def chain(n: int, el: str = "Au", sep: float = 2.7):
    els = [el] * n
    R = torch.zeros(n, 3)
    for i in range(n):
        R[i, 0] = i * sep
    return els, R


def make_host(elements, R):
    uniq = sorted(set(elements))
    at = torch.tensor([uniq.index(e) for e in elements], dtype=torch.long)
    n = len(uniq)
    return AuroraHostLattice(
        n, at,
        torch.zeros(n, n, dtype=torch.bool),
        torch.zeros(n, n, dtype=torch.bool),
        element_symbols=uniq,
    )


def make_model(elements, R, mode="auto-mobile"):
    init = initialize_carriers(elements, R, mode=mode)
    return AuroraNet(elements, init, host=make_host(elements, R))


def fake_item(n: int, dE: float, charge: int = 0):
    els, R = chain(n)
    return {
        "atoms": els, "charge": charge, "R": R,
        "E_kcal": torch.tensor(float(-n * 100 + dE)),
        "F_kcal_A": torch.zeros(n, 3),
        "dE_family_kcal": torch.tensor(float(dE)),
        "element": "Au", "n": n, "family": "neutral", "id": f"Au{n}_test",
    }


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_spin_values_are_plus_minus_one():
    els, R = chain(3)
    init = initialize_carriers(els, R, mode="metal-explicit")
    assert hasattr(init, "spin"), "spin missing from CarrierInitialization"
    vals = set(init.spin.tolist())
    assert vals <= {1, -1}, f"spin values not ±1: {vals}"


def test_single_raw_s_core_in_state_dict():
    els, R = chain(2)
    model = make_model(els, R)
    keys = [k for k in model.state_dict() if "raw_s_core" in k]
    assert len(keys) == 1, f"expected 1 raw_s_core, found: {keys}"


def test_forward_is_finite():
    els, R = chain(3)
    model = make_model(els, R)
    E, info = model(R)
    assert torch.isfinite(E)


def test_forces_finite_and_correct_shape():
    els, R = chain(2)
    model = make_model(els, R)
    Rg = R.clone().requires_grad_(True)
    E, _ = model(Rg)
    F = -torch.autograd.grad(E, Rg, create_graph=True)[0]
    assert F.shape == R.shape
    assert torch.isfinite(F).all()


def test_empty_carrier_path():
    els = ["C", "C"]
    R = torch.zeros(2, 3); R[1, 0] = 1.5
    init = initialize_carriers(els, R, mode="auto-mobile")
    model = AuroraNet(els, init, host=make_host(els, R), allow_net_charge=True)
    E, info = model(R)
    assert torch.isfinite(E)


def test_loss_rele_is_nonzero_for_nonref_item():
    item = fake_item(3, dE=5.0)
    model, _ = build_model_for_item(item, 2, torch.device("cpu"))
    ref_E = float(item["E_kcal"]) - 5.0 + 1.0  # off by 1 → loss=1
    parts = phase_loss(model, item, 2, torch.device("cpu"), ref_E_pred=ref_E, create_graph=False)
    assert float(parts["loss_relE"]) > 0.0


def test_phase_loss_raises_without_ref_e_pred():
    item = fake_item(3, dE=5.0)
    model, _ = build_model_for_item(item, 2, torch.device("cpu"))
    with pytest.raises(ValueError, match="ref_E_pred"):
        phase_loss(model, item, 2, torch.device("cpu"), ref_E_pred=None, create_graph=False)


def test_no_mean_broadcast_in_checkpoint_loading():
    els_au, R_au = chain(2, "Au")
    els_auag = ["Au", "Ag"]
    R_auag = R_au.clone()

    model_au = make_model(els_au, R_au)
    make_parameter_groups(model_au, 2)
    state_au = {k: v.detach().clone() for k, v in model_au.named_parameters() if v.requires_grad}

    model_auag = make_model(els_auag, R_auag)
    make_parameter_groups(model_auag, 2)

    buf = io.StringIO()
    with redirect_stdout(buf):
        compatible_load_trainable_state(model_auag, state_au, old_elements=["Au"])
    assert "mean" not in buf.getvalue().lower()


def test_remap_element_vector():
    src = torch.tensor([10.0])
    tgt = torch.tensor([0.0, 0.0])
    out = remap_element_vector(src, tgt, ["Au"], ["Ag", "Au"])
    assert out[0].item() == 0.0   # Ag keeps default
    assert out[1].item() == 10.0  # Au copied


def test_remap_element_matrix():
    src = torch.tensor([[7.0]])
    tgt = torch.zeros(2, 2)
    out = remap_element_matrix(src, tgt, ["Au"], ["Ag", "Au"])
    assert out[1, 1].item() == 7.0
    assert out[0, 0].item() == 0.0


def test_validate_charge_policy_not_called_in_forward():
    els, R = chain(2)
    model = make_model(els, R)
    model.validate_charge_policy = mock.MagicMock(side_effect=RuntimeError("called in forward!"))
    E, _ = model(R)  # must not raise


def test_enable_ovcor_vdw_flags():
    at = torch.zeros(2, dtype=torch.long)
    pi = torch.zeros(1, 1, dtype=torch.bool)
    R = torch.zeros(2, 3); R[1, 0] = 2.7

    h_off = AuroraHostLattice(1, at, pi, pi, element_symbols=["Au"],
                               enable_ovcor=False, enable_vdw=False)
    h_on = AuroraHostLattice(1, at, pi, pi, element_symbols=["Au"],
                              enable_ovcor=True, enable_vdw=True)
    _, i_off = h_off.forward_lite(R)
    _, i_on = h_on.forward_lite(R)
    assert i_off["active_terms"] == {"ovcor": False, "vdw": False}
    assert i_on["active_terms"] == {"ovcor": True, "vdw": True}
