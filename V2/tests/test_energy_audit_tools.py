"""Tests for Phase F0 energy audit diagnostic tools.

Run from V2/:
    python -m pytest tests/test_energy_audit_tools.py -q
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

CKPT   = ROOT / "results" / "sanity" / "ag2_phaseD_offset.pt"
DEVICE = "cpu"

REQUIRED_CHANNEL_KEYS = [
    "E_total", "E_host", "E_coul", "E_NN", "E_Ne", "E_ee",
    "E_wall_Ne", "E_wall_d", "E_exchange", "E_corr",
    "E_signed_bonding", "E_aniso_ne", "E_kin_width",
    "E_carrier_offset",
]


# ─── Test 1: audit runs and writes CSV ───────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_audit_csv_written(tmp_path):
    """Audit must write a CSV containing all channel keys for Ag2..Ag3."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from audit_ag_energy_channels import run_audit

    csv_path = tmp_path / "channels.csv"
    rows = run_audit(CKPT, csv_path, DEVICE,
                     n_min=2, n_max=3, relax_steps=5)

    assert csv_path.exists(), "Audit CSV was not written"
    assert len(rows) > 0, "Audit returned no rows"

    header = csv_path.read_text().splitlines()[0]
    for col in REQUIRED_CHANNEL_KEYS:
        assert col in header, f"Column '{col}' missing from audit CSV"


# ─── Test 2: all breakdown values are finite ─────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_audit_all_finite(tmp_path):
    """All energy channels must be finite for Ag2 (both charges)."""
    import math
    sys.path.insert(0, str(ROOT / "analysis"))
    from audit_ag_energy_channels import run_audit

    csv_path = tmp_path / "channels.csv"
    rows = run_audit(CKPT, csv_path, DEVICE,
                     n_min=2, n_max=2, relax_steps=5)

    for row in rows:
        for k in REQUIRED_CHANNEL_KEYS:
            v = row.get(k, None)
            if v is None:
                continue
            assert math.isfinite(v), f"Ag2 charge={row['charge']}: {k}={v} is not finite"


# ─── Test 3: E_total ≈ sum of components ─────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_audit_energy_consistency(tmp_path):
    """E_coul = E_NN + E_Ne + E_ee + E_wall_Ne (E_wall_d/mobile/injected are sub-breakdowns)."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from audit_ag_energy_channels import run_audit

    csv_path = tmp_path / "channels.csv"
    rows = run_audit(CKPT, csv_path, DEVICE,
                     n_min=2, n_max=2, relax_steps=5)

    for row in rows:
        if row["charge"] != 0:
            continue
        # E_coul = E_NN + E_Ne + E_ee + E_wall_Ne  (aurora_coulomb.py line 166)
        sub = (row.get("E_NN", 0) + row.get("E_Ne", 0) + row.get("E_ee", 0)
               + row.get("E_wall_Ne", 0))
        coul = row.get("E_coul", 0)
        assert abs(sub - coul) < 0.1, (
            f"E_NN+E_Ne+E_ee+E_wall_Ne ({sub:.4f}) does not equal E_coul ({coul:.4f})"
        )
        # E_wall_d + E_wall_mobile + E_wall_injected should sum to E_wall_Ne (mask partition)
        wall_sub = (row.get("E_wall_d", 0) + row.get("E_wall_mobile", 0)
                    + row.get("E_wall_injected", 0))
        wall_ne = row.get("E_wall_Ne", 0)
        assert abs(wall_sub - wall_ne) < 0.1, (
            f"E_wall sub-terms ({wall_sub:.4f}) do not sum to E_wall_Ne ({wall_ne:.4f})"
        )


# ─── Test 4: diagnosis script runs without exception ─────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_diagnosis_runs(tmp_path):
    """Ag5 diagnosis must run without exception (Ag5 only for speed)."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from diagnose_ag5_failure import run_diagnosis

    run_diagnosis(CKPT, tmp_path, DEVICE, relax_steps=5)

    # At minimum one CSV should exist
    csvs = list(tmp_path.glob("*.csv"))
    assert len(csvs) > 0, "Diagnosis wrote no CSV files"


# ─── Test 5: generalised cluster visualizer smoke test ───────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_visualizer_smoke(tmp_path):
    """Cluster visualizer must run for Ag2 neutral without exception."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from visualize_ag_cluster_aurora import evaluate_and_visualise
    from datasets.ag_dataset_loader import build_cluster_records
    from train_ag_multi_cluster import _init_master_state

    recs = {r["charge"]: r for r in build_cluster_records(n_min=2, n_max=2)
            if r["coords"] is not None}
    if 0 not in recs:
        pytest.skip("Ag2 neutral geometry not in dataset")

    state = _init_master_state(CKPT, DEVICE)
    result = evaluate_and_visualise(
        n=2, charge=0, coords=recs[0]["coords"],
        state=state, device=DEVICE,
        out_dir=tmp_path, relax_steps=5, make_png=False,
    )

    assert "E_total" in result, "evaluate_and_visualise must return E_total"
    assert (tmp_path / "carriers_ag2_neutral.csv").exists(), "Carrier CSV not written"
    assert (tmp_path / "ag2_neutral.xyz").exists(), "XYZ not written"
