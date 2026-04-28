"""Tests for diagnose_ag2_parameter_sensitivity.

Run from V2/:
    python -m pytest tests/test_ag2_parameter_sensitivity.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CKPT = ROOT / "results" / "sanity" / "ag2_phaseA_locked.pt"


# ─── Test 1: script imports cleanly ──────────────────────────────────────────

def test_imports():
    """All public symbols import without error."""
    from diagnose_ag2_parameter_sensitivity import (
        softplus_inv,
        perturb_state,
        build_full_state,
        run_sensitivity,
        PARAMS_TO_SCAN,
        RAW_SOFTPLUS_PARAMS,
    )
    assert len(PARAMS_TO_SCAN) >= 5
    assert "coulomb.raw_gamma_ee" in RAW_SOFTPLUS_PARAMS


# ─── Test 2: softplus_inv is correct inverse ─────────────────────────────────

def test_softplus_inv_roundtrip():
    """`inv_softplus(softplus(x)) ≈ x` for a range of raw values."""
    from diagnose_ag2_parameter_sensitivity import softplus_inv

    test_values = [-3.0, -1.5, -0.97, 0.0, 0.5, 1.0, 2.5, 5.0]
    for x in test_values:
        y = float(F.softplus(torch.tensor(x, dtype=torch.float64)))
        x_back = softplus_inv(y)
        assert abs(x_back - x) < 1e-5, (
            f"softplus_inv(softplus({x})) = {x_back:.8f}, expected {x:.8f}"
        )


def test_softplus_inv_rejects_non_positive():
    """softplus_inv must raise ValueError for y ≤ 0."""
    from diagnose_ag2_parameter_sensitivity import softplus_inv

    with pytest.raises(ValueError):
        softplus_inv(0.0)
    with pytest.raises(ValueError):
        softplus_inv(-1.0)


# ─── Test 3: perturb_state does not mutate original ──────────────────────────

def test_perturb_does_not_mutate_original():
    """Perturbing a copied state must leave the original state dict unchanged."""
    from diagnose_ag2_parameter_sensitivity import perturb_state

    base = {
        "overlap.A_same":       torch.tensor(1.234),
        "coulomb.raw_gamma_ee": torch.tensor(-0.9752),
        "overlap.w_s":          torch.tensor(0.5),
    }
    original_vals = {k: float(v) for k, v in base.items()}

    _ = perturb_state(base, "overlap.A_same",       sign=+1.0, pct=0.01)
    _ = perturb_state(base, "coulomb.raw_gamma_ee", sign=-1.0, pct=0.01)

    for k, orig in original_vals.items():
        assert abs(float(base[k]) - orig) < 1e-9, (
            f"base_state[{k!r}] was mutated: {float(base[k])} != {orig}"
        )


def test_perturb_multiplicative_raw_softplus():
    """For a raw softplus param, perturbed physical value is ×(1 ± pct)."""
    from diagnose_ag2_parameter_sensitivity import perturb_state

    raw_val = -0.9752
    base = {"coulomb.raw_gamma_ee": torch.tensor(raw_val)}
    phys_orig = float(F.softplus(torch.tensor(raw_val)))

    state_plus = perturb_state(base, "coulomb.raw_gamma_ee", sign=+1.0, pct=0.01)
    phys_plus  = float(F.softplus(state_plus["coulomb.raw_gamma_ee"].float()))
    assert abs(phys_plus / phys_orig - 1.01) < 1e-5, (
        f"Expected phys ×1.01, got ratio {phys_plus / phys_orig:.6f}"
    )


# ─── Test 4: dry-run writes CSV ───────────────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase A checkpoint not available")
def test_dry_run_writes_csv(tmp_path):
    """--dry-run evaluates 3 params and writes a valid CSV."""
    from aurora_active_space import default_device
    from datasets.ag_dataset_loader import build_ag2_phaseA_records
    from diagnose_ag2_parameter_sensitivity import run_sensitivity

    device = default_device("auto")
    records = build_ag2_phaseA_records()
    out_csv = tmp_path / "sens_test.csv"

    run_sensitivity(
        ckpt_path   = CKPT,
        out_csv     = out_csv,
        device      = device,
        records     = records,
        pct         = 0.01,
        relax_steps = 20,
        lr_relax    = 5e-3,
        dry_run     = True,
    )

    assert out_csv.exists(), "CSV was not written"
    lines = out_csv.read_text().strip().splitlines()
    assert len(lines) >= 2, "CSV has fewer than 2 lines (header + at least 1 row)"


# ─── Test 5: at least one known parameter is evaluated ───────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase A checkpoint not available")
def test_at_least_one_param_evaluated(tmp_path):
    """Dry-run must evaluate at least 1 parameter and return a non-empty row list."""
    from aurora_active_space import default_device
    from datasets.ag_dataset_loader import build_ag2_phaseA_records
    from diagnose_ag2_parameter_sensitivity import run_sensitivity

    device  = default_device("auto")
    records = build_ag2_phaseA_records()
    rows    = run_sensitivity(
        ckpt_path   = CKPT,
        out_csv     = tmp_path / "s.csv",
        device      = device,
        records     = records,
        pct         = 0.01,
        relax_steps = 20,
        lr_relax    = 5e-3,
        dry_run     = True,
    )
    evaluated = [r for r in rows if r["status"] not in ("MISSING", "SKIP")]
    assert len(evaluated) >= 1, (
        f"No parameters were evaluated. Rows: {[r['param'] for r in rows]}"
    )


# ─── Test 6: output contains baseline EA/IP ──────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase A checkpoint not available")
def test_baseline_ea_ip_in_output(tmp_path):
    """Every returned row must contain the baseline EA and IP values."""
    from aurora_active_space import default_device
    from datasets.ag_dataset_loader import build_ag2_phaseA_records
    from diagnose_ag2_parameter_sensitivity import run_sensitivity

    device  = default_device("auto")
    records = build_ag2_phaseA_records()
    rows    = run_sensitivity(
        ckpt_path   = CKPT,
        out_csv     = tmp_path / "s.csv",
        device      = device,
        records     = records,
        pct         = 0.01,
        relax_steps = 20,
        lr_relax    = 5e-3,
        dry_run     = True,
    )
    for r in rows:
        assert math.isfinite(r["EA_base"]), f"EA_base not finite in row {r['param']}"
        assert math.isfinite(r["IP_base"]), f"IP_base not finite in row {r['param']}"
        # Phase A result should be close to target
        assert 10.0 < r["EA_base"] < 40.0, (
            f"EA_base={r['EA_base']:.2f} looks wrong (expected ~24.8)"
        )
        assert 150.0 < r["IP_base"] < 220.0, (
            f"IP_base={r['IP_base']:.2f} looks wrong (expected ~185.4)"
        )
