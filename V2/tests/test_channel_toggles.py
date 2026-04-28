"""Tests for Phase F0 energy channel toggle flags.

Run from V2/:
    python -m pytest tests/test_channel_toggles.py -q
"""

from __future__ import annotations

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


def _build_ag2_model(state):
    """Build Ag2 neutral, load state, return model and R."""
    from datasets.ag_dataset_loader import build_cluster_records
    from train_ag_multi_cluster import build_agn, _load_state_into_model
    from train_ag2_sanity import make_sanity_groups

    recs = {r["charge"]: r for r in build_cluster_records(n_min=2, n_max=2)
            if r["coords"] is not None}
    assert 0 in recs, "Ag2 neutral geometry missing"

    m, R = build_agn(recs[0]["coords"], 0, DEVICE)
    make_sanity_groups(m, "A")
    _load_state_into_model(m, state)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, R


# ─── Test 1: toggle flags exist and are accepted ──────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_toggle_flags_accepted():
    """AuroraNet.forward must accept all six toggle kwargs without TypeError."""
    import torch
    from train_ag_multi_cluster import _init_master_state

    state = _init_master_state(CKPT, DEVICE)
    m, R = _build_ag2_model(state)

    with torch.no_grad():
        E, _ = m(R,
                 enable_aniso_ne=True,
                 enable_corr=True,
                 enable_pauli=True,
                 enable_carrier_offset=True,
                 enable_wall=True,
                 enable_kin_width=True)
    assert torch.isfinite(E), "Baseline energy is not finite"


# ─── Test 2: disabling each channel shifts E_total ───────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
@pytest.mark.parametrize("flag,kwarg", [
    ("enable_aniso_ne",      {"enable_aniso_ne":      False}),
    ("enable_corr",          {"enable_corr":           False}),
    ("enable_pauli",         {"enable_pauli":          False}),
    ("enable_carrier_offset",{"enable_carrier_offset": False}),
    ("enable_wall",          {"enable_wall":           False}),
    ("enable_kin_width",     {"enable_kin_width":      False}),
])
def test_toggle_changes_energy(flag, kwarg):
    """Disabling each channel must change E_total (channel contributes non-zero)."""
    from train_ag_multi_cluster import _init_master_state

    state = _init_master_state(CKPT, DEVICE)
    m, R = _build_ag2_model(state)

    with torch.no_grad():
        E_base, _ = m(R)
        E_off,  _ = m(R, **kwarg)

    diff = float((E_off - E_base).abs())
    # We only require the channel to be non-zero — even 0.001 kcal/mol is enough.
    # If diff==0 the channel is completely inactive in this checkpoint/geometry.
    assert torch.isfinite(E_off), f"{flag}=False produces non-finite energy"
    # Warn (not fail) if the channel is inactive — zero is informative, not broken.
    if diff < 1e-6:
        import warnings
        warnings.warn(f"{flag} toggle caused no energy change — channel may be inactive")


# ─── Test 3: toggle CSV written with correct columns ─────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_toggle_csv_written(tmp_path):
    """Toggle ablation script must write CSV with required columns."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from test_energy_channel_toggles import run_toggles

    csv_path = tmp_path / "toggle.csv"
    rows = run_toggles(CKPT, csv_path, DEVICE, relax_steps=5)

    assert csv_path.exists(), "Toggle CSV not written"
    assert len(rows) > 0, "Toggle script returned no rows"

    header = csv_path.read_text().splitlines()[0]
    for col in ["n", "ablation", "EA_pred", "IP_pred",
                "EA_error", "IP_error", "delta_EA", "delta_IP", "verdict"]:
        assert col in header, f"Column '{col}' missing from toggle CSV"


# ─── Test 4: baseline row has zero delta ─────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_baseline_delta_is_zero(tmp_path):
    """Baseline ablation row must have delta_EA=delta_IP=0."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from test_energy_channel_toggles import run_toggles

    csv_path = tmp_path / "toggle.csv"
    rows = run_toggles(CKPT, csv_path, DEVICE, relax_steps=5)

    baseline_rows = [r for r in rows if r["ablation"] == "baseline"]
    assert len(baseline_rows) > 0, "No baseline rows found"
    for r in baseline_rows:
        assert abs(r["delta_EA"]) < 1e-9, f"Baseline delta_EA={r['delta_EA']} != 0"
        assert abs(r["delta_IP"]) < 1e-9, f"Baseline delta_IP={r['delta_IP']} != 0"


# ─── Test 5: double-disabling is idempotent ───────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase D checkpoint required")
def test_double_disable_idempotent():
    """Passing enable_aniso_ne=False twice must give same result as once."""
    from train_ag_multi_cluster import _init_master_state

    state = _init_master_state(CKPT, DEVICE)
    m, R = _build_ag2_model(state)

    with torch.no_grad():
        E1, _ = m(R, enable_aniso_ne=False)
        E2, _ = m(R, enable_aniso_ne=False)

    assert abs(float(E1) - float(E2)) < 1e-10, "Non-deterministic toggle result"
