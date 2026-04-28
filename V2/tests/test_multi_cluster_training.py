"""Tests for Phase E multi-cluster training infrastructure.

Run from V2/:
    python -m pytest tests/test_multi_cluster_training.py -q
"""

from __future__ import annotations

import csv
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

CKPT = ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt"
DEVICE = "cpu"


# ─── Test 1: dry-run smoke test ──────────────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_dry_run_completes(tmp_path):
    """Two-epoch dry run must complete without exception."""
    from train_ag_multi_cluster import run_phase_E

    master = run_phase_E(
        ckpt_path        = CKPT,
        out_ckpt         = tmp_path / "phaseE_dryrun.pt",
        device           = DEVICE,
        n_epochs         = 2,
        relax_steps      = 5,
        lr_relax         = 5e-3,
        eval_every       = 2,
        eval_relax_steps = 5,
        dry_run          = True,
    )
    assert master is not None, "run_phase_E returned None"
    assert isinstance(master, dict), "master state must be a dict"


# ─── Test 2: parameters change after training ────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_parameters_change_after_training(tmp_path):
    """At least one trainable parameter must change during training."""
    from train_ag_multi_cluster import run_phase_E, _init_master_state

    master_before = _init_master_state(CKPT, DEVICE)
    before_vals = {k: v.item() for k, v in master_before.items()
                   if v.numel() == 1}

    master_after = run_phase_E(
        ckpt_path        = CKPT,
        out_ckpt         = tmp_path / "phaseE_param_test.pt",
        device           = DEVICE,
        n_epochs         = 2,
        relax_steps      = 5,
        lr_relax         = 5e-3,
        eval_every       = 100,   # skip periodic eval
        eval_relax_steps = 5,
        dry_run          = True,
    )

    changed = [k for k in before_vals
               if k in master_after
               and abs(before_vals[k] - master_after[k].item()) > 1e-8]
    assert len(changed) > 0, (
        f"No parameters changed after 2 epochs. "
        f"Gradient not flowing through model parameters."
    )


# ─── Test 3: per-atom broadcasting is correct ────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_per_atom_broadcast():
    """raw_wall_A must be broadcast correctly: all n atoms get the same value."""
    from train_ag_multi_cluster import _init_master_state, _load_state_into_model, build_agn
    import torch.nn.functional as F

    master = _init_master_state(CKPT, DEVICE)

    # Build Ag3 model and load master state
    from datasets.ag_dataset_loader import build_cluster_records
    recs = {(r["n"], r["charge"]): r for r in build_cluster_records(n_min=3, n_max=3)
            if r["coords"] is not None}
    if (3, 0) not in recs:
        pytest.skip("Ag3 geometry not in dataset")

    coords = recs[(3, 0)]["coords"]
    m, _ = build_agn(coords, 0, DEVICE)
    _load_state_into_model(m, master)

    # All atoms must have the same wall_A value
    wall_A = F.softplus(m.coulomb.raw_wall_A).detach()
    assert wall_A.shape == (3,), f"Expected (3,), got {wall_A.shape}"
    assert torch.allclose(wall_A, wall_A[0].expand(3)), (
        f"Atoms have different wall_A values: {wall_A.tolist()}"
    )

    # The broadcast value must match the checkpoint mean
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    ckpt_wall_A_phys = F.softplus(ckpt["trainable_state"]["coulomb.raw_wall_A"].float()).mean()
    assert abs(wall_A[0].item() - ckpt_wall_A_phys.item()) < 1e-4, (
        f"Broadcast value {wall_A[0]:.4f} != checkpoint mean {ckpt_wall_A_phys:.4f}"
    )


# ─── Test 4: no NaNs in EA/IP predictions ────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_no_nans_in_predictions():
    """EA and IP must be finite for all training clusters after master state load."""
    import math
    from train_ag_multi_cluster import (_init_master_state, eval_cluster,
                                        TRAIN_SIZES)
    from datasets.ag_dataset_loader import build_cluster_records

    master = _init_master_state(CKPT, DEVICE)
    recs = {(r["n"], r["charge"]): r for r in build_cluster_records(n_min=2, n_max=6)
            if r["coords"] is not None}

    for n in TRAIN_SIZES[:2]:   # check Ag2 and Ag3 (fast)
        if not all((n, ch) in recs for ch in [0, -1, +1]):
            continue
        result = eval_cluster(n, recs, master, DEVICE,
                              relax_steps=5, lr_relax=5e-3)
        if result is None:
            continue
        assert math.isfinite(result["EA_pred"]), (
            f"Ag{n} EA_pred is NaN/inf: {result['EA_pred']}"
        )
        assert math.isfinite(result["IP_pred"]), (
            f"Ag{n} IP_pred is NaN/inf: {result['IP_pred']}"
        )


# ─── Test 5: transfer CSV is written ─────────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_transfer_csv_written(tmp_path):
    """Transfer evaluation must write a CSV with required columns."""
    from evaluate_ag_multi_transfer import run_transfer

    csv_path = tmp_path / "transfer.csv"
    rows = run_transfer(
        ckpt_path         = CKPT,
        out_csv           = csv_path,
        device            = DEVICE,
        phase             = "A",
        n_eval_min        = 2,
        n_eval_max        = 4,   # small range for speed
        relax_steps       = 5,
        lr_relax          = 5e-3,
        broadcast_per_atom= True,
    )

    assert csv_path.exists(), "Transfer CSV was not written"
    assert len(rows) > 0, "Transfer evaluation returned no rows"

    header = csv_path.read_text().splitlines()[0]
    for col in ["n", "EA_ref", "EA_pred", "EA_error", "IP_ref", "IP_pred", "IP_error"]:
        assert col in header, f"Column '{col}' missing from transfer CSV header"
