"""Tests for AuroraCarrierOffset and the carrier_type_id pipeline.

Run from V2/:
    python -m pytest tests/test_carrier_offset.py -q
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

CKPT = ROOT / "results" / "sanity" / "ag2_phaseA_locked.pt"
DEVICE = "cpu"  # tests run on CPU for speed


# ─── Test 1: neutral Ag2 offset = 0 ─────────────────────────────────────────

def test_neutral_ag2_offset_zero():
    """Neutral Ag2 has no injected carriers → E_carrier_offset must be 0."""
    from train_ag2_sanity import build_ag2, make_sanity_groups
    from aurora_dynamics import relax_electrons

    m, R = build_ag2(2.590, 0, DEVICE)
    # Confirm both eps are at init value of 0
    assert float(m.carrier_offset.eps_injected_electron) == 0.0
    assert float(m.carrier_offset.eps_injected_hole)     == 0.0

    make_sanity_groups(m, "A")
    relax_electrons(m, R, n_inner=5, lr=5e-3)
    with torch.no_grad():
        _, info = m(R)
    E_offset = float(info["breakdown"]["E_carrier_offset"])
    assert abs(E_offset) < 1e-9, (
        f"Neutral Ag2 E_carrier_offset = {E_offset:.6g}, expected 0"
    )


# ─── Test 2: anion offset changes with eps_e ─────────────────────────────────

def test_anion_offset_changes_with_eps_e():
    """Ag2- offset changes when eps_injected_electron changes."""
    from train_ag2_sanity import build_ag2, make_sanity_groups
    from aurora_dynamics import relax_electrons

    m, R = build_ag2(2.745, -1, DEVICE)
    make_sanity_groups(m, "A")
    relax_electrons(m, R, n_inner=5, lr=5e-3)

    with torch.no_grad():
        _, info0 = m(R)
    E0 = float(info0["breakdown"]["E_carrier_offset"])

    # Set eps_e = 5.0 kcal/mol (arbitrary non-zero value)
    with torch.no_grad():
        m.carrier_offset.eps_injected_electron.fill_(5.0)

    with torch.no_grad():
        _, info1 = m(R)
    E1 = float(info1["breakdown"]["E_carrier_offset"])

    assert abs(E1 - E0 - 5.0) < 1e-4, (
        f"Expected E_offset to increase by 5.0 kcal/mol, got ΔE = {E1 - E0:.4f}"
    )


# ─── Test 3: cation offset changes with eps_h ────────────────────────────────

def test_cation_offset_changes_with_eps_h():
    """Ag2+ offset changes when eps_injected_hole changes."""
    from train_ag2_sanity import build_ag2, make_sanity_groups
    from aurora_dynamics import relax_electrons

    m, R = build_ag2(2.764, +1, DEVICE)
    make_sanity_groups(m, "A")
    relax_electrons(m, R, n_inner=5, lr=5e-3)

    with torch.no_grad():
        _, info0 = m(R)
    E0 = float(info0["breakdown"]["E_carrier_offset"])

    with torch.no_grad():
        m.carrier_offset.eps_injected_hole.fill_(-3.0)

    with torch.no_grad():
        _, info1 = m(R)
    E1 = float(info1["breakdown"]["E_carrier_offset"])

    assert abs(E1 - E0 - (-3.0)) < 1e-4, (
        f"Expected E_offset to decrease by 3.0 kcal/mol, got ΔE = {E1 - E0:.4f}"
    )


# ─── Test 4: eps_e changes EA but not IP ─────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase A checkpoint not available")
def test_eps_e_changes_ea_not_ip():
    """Changing eps_injected_electron changes EA but leaves IP unchanged."""
    from datasets.ag_dataset_loader import build_ag2_phaseA_records
    from train_ag2_sanity import evaluate_ag2_physics, build_ag2, make_sanity_groups
    from aurora_parameter_groups import compatible_load_trainable_state, trainable_state_dict

    device = DEVICE
    records = build_ag2_phaseA_records()
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    base_state = dict(ckpt["trainable_state"])

    # Baseline (eps_e = 0)
    base_state["carrier_offset.eps_injected_electron"] = torch.tensor(0.0)
    base_state["carrier_offset.eps_injected_hole"]     = torch.tensor(0.0)
    p0 = evaluate_ag2_physics(base_state, "A", device, records, relax_steps=10)

    # Perturbed (eps_e = +3.0)
    state_e = dict(base_state)
    state_e["carrier_offset.eps_injected_electron"] = torch.tensor(3.0)
    p1 = evaluate_ag2_physics(state_e, "A", device, records, relax_steps=10)

    dEA = p1["EA"] - p0["EA"]
    dIP = p1["IP"] - p0["IP"]
    # EA should change by ≈ -3.0 (eps_e = 3.0 → EA = EA0 - 3.0)
    # IP should NOT change (cation has no injected electrons)
    assert abs(dEA - (-3.0)) < 0.05, (
        f"Expected dEA ≈ -3.0 when eps_e=3.0, got dEA={dEA:.4f}"
    )
    assert abs(dIP) < 0.05, (
        f"Expected dIP ≈ 0 when eps_e changes, got dIP={dIP:.4f}"
    )


# ─── Test 5: eps_h changes IP but not EA ─────────────────────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase A checkpoint not available")
def test_eps_h_changes_ip_not_ea():
    """Changing eps_injected_hole changes IP but leaves EA unchanged."""
    from datasets.ag_dataset_loader import build_ag2_phaseA_records
    from train_ag2_sanity import evaluate_ag2_physics

    device = DEVICE
    records = build_ag2_phaseA_records()
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    base_state = dict(ckpt["trainable_state"])
    base_state["carrier_offset.eps_injected_electron"] = torch.tensor(0.0)
    base_state["carrier_offset.eps_injected_hole"]     = torch.tensor(0.0)

    p0 = evaluate_ag2_physics(base_state, "A", device, records, relax_steps=10)

    state_h = dict(base_state)
    state_h["carrier_offset.eps_injected_hole"] = torch.tensor(-4.0)
    p1 = evaluate_ag2_physics(state_h, "A", device, records, relax_steps=10)

    dEA = p1["EA"] - p0["EA"]
    dIP = p1["IP"] - p0["IP"]
    # IP should change by ≈ -4.0 (eps_h = -4.0 → IP = IP0 + (-4.0) = IP0 - 4.0)
    # EA should NOT change (anion has no injected holes)
    assert abs(dIP - (-4.0)) < 0.05, (
        f"Expected dIP ≈ -4.0 when eps_h=-4.0, got dIP={dIP:.4f}"
    )
    assert abs(dEA) < 0.05, (
        f"Expected dEA ≈ 0 when eps_h changes, got dEA={dEA:.4f}"
    )


# ─── Test 6: no "if total_charge" in offset module ───────────────────────────

def test_no_total_charge_in_offset_module():
    """The offset module must not contain 'if total_charge' logic."""
    import aurora_carrier_offset
    src = inspect.getsource(aurora_carrier_offset)
    forbidden = ["if total_charge", "total_charge ==", "charge_state =="]
    for pat in forbidden:
        assert pat not in src, (
            f"Forbidden pattern {pat!r} found in aurora_carrier_offset source"
        )


# ─── Test 7: carrier_type_id exists and distinguishes types ──────────────────

def test_carrier_type_id_distinguishes_injected():
    """carrier_type_id buffer must correctly distinguish injected electron/hole."""
    from aurora_carrier_offset import (
        CARRIER_TYPE_INJECTED_ELECTRON, CARRIER_TYPE_INJECTED_HOLE,
        CARRIER_TYPE_D_BAND, CARRIER_TYPE_CONDUCTION,
    )
    from train_ag2_sanity import build_ag2

    # Anion: should have exactly one INJECTED_ELECTRON
    m_an, _ = build_ag2(2.745, -1, DEVICE)
    type_ids = m_an.active.carrier_type_id.tolist()
    assert CARRIER_TYPE_INJECTED_ELECTRON in type_ids, (
        "Anion should have an INJECTED_ELECTRON carrier type ID"
    )
    assert CARRIER_TYPE_INJECTED_HOLE not in type_ids, (
        "Anion should NOT have an INJECTED_HOLE carrier type ID"
    )
    # Ensure the ID came from names, not wall_scale
    # (If it came from wall_scale, the injected carrier would be misclassified
    # because it has wall_scale=0.25 which is in the 'injected' range — but
    # wall_scale is not used here; the name "injected_electron_1" is.)
    inj_idx = [i for i, t in enumerate(type_ids) if t == CARRIER_TYPE_INJECTED_ELECTRON]
    assert len(inj_idx) == 1, f"Expected 1 injected electron, got {len(inj_idx)}"
    assert m_an.active.names[inj_idx[0]].startswith("injected_electron"), (
        "Carrier classified as injected_electron but name doesn't match"
    )

    # Cation: should have exactly one INJECTED_HOLE
    m_cat, _ = build_ag2(2.764, +1, DEVICE)
    type_ids_cat = m_cat.active.carrier_type_id.tolist()
    assert CARRIER_TYPE_INJECTED_HOLE in type_ids_cat
    assert CARRIER_TYPE_INJECTED_ELECTRON not in type_ids_cat

    # Neutral: no injected carriers
    m0, _ = build_ag2(2.590, 0, DEVICE)
    type_ids_0 = m0.active.carrier_type_id.tolist()
    assert CARRIER_TYPE_INJECTED_ELECTRON not in type_ids_0
    assert CARRIER_TYPE_INJECTED_HOLE not in type_ids_0
    assert CARRIER_TYPE_D_BAND in type_ids_0
    assert CARRIER_TYPE_CONDUCTION in type_ids_0


# ─── Test 8: visualization smoke test writes carrier CSV ─────────────────────

@pytest.mark.skipif(not CKPT.exists(), reason="Phase A checkpoint not available")
def test_visualization_smoke(tmp_path):
    """Visualization smoke mode builds model, relaxes, and writes a carrier CSV."""
    import subprocess, sys as _sys
    viz_script = ROOT / "analysis" / "visualize_ag2_aurora.py"
    if not viz_script.exists():
        pytest.skip("visualize_ag2_aurora.py not found")

    result = subprocess.run(
        [_sys.executable, str(viz_script),
         "--checkpoint", str(CKPT),
         "--smoke",
         "--outdir", str(tmp_path)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, (
        f"Visualization smoke failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    csv_files = list(tmp_path.glob("carriers_ag2_*.csv"))
    assert len(csv_files) >= 1, (
        f"No carrier CSV written to {tmp_path}. Files: {list(tmp_path.iterdir())}"
    )
    # CSV must have the required header
    header = csv_files[0].read_text().splitlines()[0]
    for col in ["carrier_id", "carrier_type", "q", "x", "y", "z", "s", "mobile"]:
        assert col in header, f"Column {col!r} missing from carrier CSV header"
