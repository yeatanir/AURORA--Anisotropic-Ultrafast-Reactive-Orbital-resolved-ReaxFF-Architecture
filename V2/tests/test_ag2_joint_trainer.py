"""Tests for run_phase_dft_joint correctness.

Run from V2/:
    python -m pytest tests/test_ag2_joint_trainer.py -v
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from datasets.ag_dataset_loader import build_ag2_phaseA_records
from train_ag2_sanity import (
    build_ag2,
    build_ag2_triplet,
    evaluate_ag2_physics,
    guard_loss,
    make_sanity_groups,
    relax_triplet,
    run_phase_dft_joint,
    W_EA,
    W_IP,
)
from aurora_active_space import default_device
from aurora_dynamics import relax_electrons
from aurora_parameter_groups import trainable_state_dict, compatible_load_trainable_state
from aurora_net import tensor_breakdown_to_float

DEVICE = default_device("auto")
RECORDS = build_ag2_phaseA_records()
PHASE = "A"


def _fresh_state() -> dict:
    """Return a default trainable state from a fresh neutral model."""
    m, _ = build_ag2(2.590136, 0, DEVICE)
    make_sanity_groups(m, PHASE)
    return trainable_state_dict(m)


# ─── Test 1: same-state EA/IP ─────────────────────────────────────────────────

def test_same_state_ea_ip_deterministic():
    """evaluate_ag2_physics returns identical EA/IP for the same state."""
    state = _fresh_state()
    r1 = evaluate_ag2_physics(state, PHASE, DEVICE, RECORDS, relax_steps=20, lr_relax=5e-3)
    r2 = evaluate_ag2_physics(state, PHASE, DEVICE, RECORDS, relax_steps=20, lr_relax=5e-3)
    assert abs(r1["EA"] - r2["EA"]) < 1e-2, (
        f"EA not reproducible: {r1['EA']:.4f} vs {r2['EA']:.4f}"
    )
    assert abs(r1["IP"] - r2["IP"]) < 1e-2, (
        f"IP not reproducible: {r1['IP']:.4f} vs {r2['IP']:.4f}"
    )


# ─── Test 2: no stale neutral reference ───────────────────────────────────────

def test_no_stale_reference_in_joint_trainer():
    """run_phase_dft_joint must not contain stale-reference patterns."""
    src = inspect.getsource(run_phase_dft_joint)
    forbidden = [
        "E0_ref = float(",
        "E_an_target = E0_ref",
        "E_cat_target = E0_ref",
    ]
    for pattern in forbidden:
        assert pattern not in src, (
            f"Stale-reference pattern found in run_phase_dft_joint: {pattern!r}"
        )


# ─── Test 3: joint loss nonzero with fresh state ──────────────────────────────

def test_joint_loss_nonzero():
    """loss_ea and loss_ip are both nonzero for default fresh parameters."""
    state = _fresh_state()
    EA_target = RECORDS[0]["target_EA_kcal"]
    IP_target = RECORDS[0]["target_IP_kcal"]

    triplet = build_ag2_triplet(RECORDS, PHASE, DEVICE, state)
    relax_triplet(triplet, relax_steps=20, lr_relax=5e-3, phase=PHASE)

    model0,   R0,   _ = triplet[0]
    model_an, R_an, _ = triplet[-1]
    model_cat, R_cat, _ = triplet[+1]

    E0,   _ = model0(R0)
    Ean,  _ = model_an(R_an)
    Ecat, _ = model_cat(R_cat)

    EA = E0 - Ean
    IP = Ecat - E0

    loss_ea = W_EA * (EA - EA_target).pow(2)
    loss_ip = W_IP * (IP - IP_target).pow(2)

    assert float(loss_ea.detach()) > 0, "loss_ea is zero for fresh parameters"
    assert float(loss_ip.detach()) > 0, "loss_ip is zero for fresh parameters"


# ─── Test 4: one epoch changes trainable state ────────────────────────────────

def test_one_epoch_changes_state():
    """After one epoch of run_phase_dft_joint at least one parameter must change."""
    state_before = _fresh_state()
    state_after = run_phase_dft_joint(
        PHASE, RECORDS, DEVICE, n_epochs=1,
        relax_steps=20, lr_relax=5e-3,
        carried_state={k: v.clone() for k, v in state_before.items()},
        checkpoint=None, log_path=None,
    )
    changed = any(
        not torch.allclose(state_before[k], state_after[k], atol=1e-9)
        for k in state_before
        if k in state_after
    )
    assert changed, "No trainable parameter changed after one epoch"


# ─── Test 5: physical eval after one epoch returns finite values ───────────────

def test_physical_eval_finite_after_one_epoch():
    """evaluate_ag2_physics returns finite EA, IP, E0, Ean, Ecat after one training epoch."""
    state = _fresh_state()
    state_after = run_phase_dft_joint(
        PHASE, RECORDS, DEVICE, n_epochs=1,
        relax_steps=20, lr_relax=5e-3,
        carried_state=state,
        checkpoint=None, log_path=None,
    )
    phys = evaluate_ag2_physics(state_after, PHASE, DEVICE, RECORDS,
                                 relax_steps=20, lr_relax=5e-3)
    for key in ("EA", "IP", "E0", "Ean", "Ecat"):
        val = phys[key]
        assert isinstance(val, float) and not (val != val), (
            f"{key} is not finite after one epoch: {val}"
        )


# ─── Test 6: no per-charge optimizer in joint trainer ────────────────────────

def test_no_per_charge_optimizers():
    """run_phase_dft_joint must not create opt_an, opt_cat, or opt0."""
    src = inspect.getsource(run_phase_dft_joint)
    forbidden_vars = ["opt_an", "opt_cat", "opt0"]
    for var in forbidden_vars:
        # Check for assignment or use — allow substring match in full source
        assert var not in src, (
            f"Per-charge optimizer variable {var!r} found in run_phase_dft_joint"
        )
