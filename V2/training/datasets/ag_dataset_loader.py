"""Ag cluster DFT dataset loader.

Wraps V2/data/ag_clusters_dft.py and provides curriculum-ready record sets:

  validate_ag_dataset()         — assert dataset integrity
  write_xyz_files(out_dir)      — write one .xyz per (n, charge)
  build_ag2_phaseA_records()    — Ag2-only records for Phase A sanity training
  build_cluster_records(...)    — general record builder
  split_train_validation()      — train=Ag2-Ag10, val=Ag11-Ag22
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Dict, Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
if str(DATA) not in sys.path:
    sys.path.insert(0, str(DATA))

from ag_clusters_dft import ENERGIES, COORDS, ea_kcal, ip_kcal, _HA2KCAL

# ──────────────────────────────────────────────────────────────────────────────
# 1. Validate
# ──────────────────────────────────────────────────────────────────────────────

def validate_ag_dataset() -> None:
    """Raise AssertionError on any integrity failure; print summary on success."""
    assert len(ENERGIES) == 66, f"Expected 66 ENERGIES entries, got {len(ENERGIES)}"
    assert len(COORDS)   == 63, f"Expected 63 COORDS entries, got {len(COORDS)}"

    for (n, q), coords in COORDS.items():
        assert len(coords) == n, (
            f"COORDS[({n},{q:+d})] has {len(coords)} atoms, expected {n}"
        )

    for n in range(1, 23):
        ea = ea_kcal(n)
        ip = ip_kcal(n)
        assert ea > 0, f"Ag{n} EA = {ea:.2f} kcal/mol — expected positive (bound anion)"
        assert ip > 0, f"Ag{n} IP = {ip:.2f} kcal/mol — expected positive"

    print(
        f"validate_ag_dataset: OK — "
        f"{len(ENERGIES)} energies, {len(COORDS)} coord sets, "
        f"all atom counts correct, all EA/IP positive"
    )


# ──────────────────────────────────────────────────────────────────────────────
# 2. XYZ export
# ──────────────────────────────────────────────────────────────────────────────

_CHARGE_SUFFIX = {0: "0", +1: "plus", -1: "minus"}


def write_xyz_files(out_dir: str | Path) -> int:
    """Write one .xyz file per available (n, charge) entry in COORDS.

    Returns number of files written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for (n, q), coords in sorted(COORDS.items()):
        suffix = _CHARGE_SUFFIX[q]
        fname = out_dir / f"Ag{n}_{suffix}.xyz"
        E_ha  = ENERGIES.get((n, q))
        comment = f"Ag{n} charge={q:+d} E={E_ha:.6f} Ha  (McKee&Samokhvalov 2017 M06/SDD)"
        lines = [str(n), comment]
        for xyz in coords:
            lines.append(f"Ag  {xyz[0]:12.6f}  {xyz[1]:12.6f}  {xyz[2]:12.6f}")
        fname.write_text("\n".join(lines) + "\n")
        written += 1
    print(f"write_xyz_files: {written} files written to {out_dir}")
    return written


# ──────────────────────────────────────────────────────────────────────────────
# 3. Record builder (internal)
# ──────────────────────────────────────────────────────────────────────────────

def _make_record(n: int, q: int) -> Dict[str, Any] | None:
    """Build a training record for (n, q); returns None if energies missing."""
    E_ha = ENERGIES.get((n, q))
    if E_ha is None:
        return None
    coords = COORDS.get((n, q))
    charge_str = {0: "0", +1: "plus", -1: "minus"}[q]
    rec: Dict[str, Any] = {
        "n":         n,
        "charge":    q,
        "E_hartree": E_ha,
        "E_kcal":    E_ha * _HA2KCAL,
        "coords":    coords,               # list[[x,y,z]] or None
        "group_key": f"Ag{n}_{charge_str}",
    }
    # Append EA / IP for this n (same value regardless of q)
    try:
        rec["EA_kcal"] = ea_kcal(n)
        rec["IP_kcal"] = ip_kcal(n)
    except KeyError:
        rec["EA_kcal"] = None
        rec["IP_kcal"] = None
    return rec


# ──────────────────────────────────────────────────────────────────────────────
# 4. Ag2 Phase-A records
# ──────────────────────────────────────────────────────────────────────────────

_AG2_TARGETS = {
    "bond_neutral_ang": 2.590136,
    "bond_anion_ang":   2.744710,
    "bond_cation_ang":  2.763564,
    "EA_kcal":          24.46,
    "IP_kcal":          179.65,
}


def build_ag2_phaseA_records() -> List[Dict[str, Any]]:
    """Return records for Ag2 (charge 0, +1, −1) augmented with Phase-A targets.

    Each record has:
        n, charge, E_hartree, E_kcal, coords, group_key,
        EA_kcal, IP_kcal,
        target_bond_ang       — DFT equilibrium bond length for this charge state
        phase_A_params        — which params Phase A is allowed to touch
    """
    phase_A_params = ["gamma_ne", "gamma_ee", "wall_A",
                      "wall_scale_mobile", "wall_scale_injected", "B_ne"]
    records = []
    bond_target = {
        0:  _AG2_TARGETS["bond_neutral_ang"],
        +1: _AG2_TARGETS["bond_cation_ang"],
        -1: _AG2_TARGETS["bond_anion_ang"],
    }
    for q in (0, +1, -1):
        rec = _make_record(2, q)
        if rec is None:
            continue
        rec["target_bond_ang"] = bond_target[q]
        rec["target_EA_kcal"]  = _AG2_TARGETS["EA_kcal"]
        rec["target_IP_kcal"]  = _AG2_TARGETS["IP_kcal"]
        rec["phase_A_params"]  = phase_A_params
        records.append(rec)
    return records


# ──────────────────────────────────────────────────────────────────────────────
# 5. General cluster records
# ──────────────────────────────────────────────────────────────────────────────

def build_cluster_records(
    n_min: int = 2,
    n_max: int = 22,
    charges: tuple = (0, +1, -1),
) -> List[Dict[str, Any]]:
    """Return records for all (n, q) in [n_min, n_max] × charges with coords available."""
    records = []
    for n in range(n_min, n_max + 1):
        for q in charges:
            if (n, q) not in COORDS:
                continue
            rec = _make_record(n, q)
            if rec is not None:
                records.append(rec)
    return records


# ──────────────────────────────────────────────────────────────────────────────
# 6. Train / validation split
# ──────────────────────────────────────────────────────────────────────────────

def split_train_validation(charges: tuple = (0, +1, -1)):
    """Return (train_records, val_records).

    Train : Ag2–Ag10  (small-cluster calibration set)
    Val   : Ag11–Ag22 (held-out — not used in training)
    """
    train = build_cluster_records(n_min=2,  n_max=10,  charges=charges)
    val   = build_cluster_records(n_min=11, n_max=22,  charges=charges)
    print(
        f"split_train_validation: "
        f"{len(train)} train records (Ag2–Ag10), "
        f"{len(val)} val records (Ag11–Ag22)"
    )
    return train, val


# ──────────────────────────────────────────────────────────────────────────────
# CLI self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate",    action="store_true")
    parser.add_argument("--write-xyz",   metavar="DIR")
    parser.add_argument("--show-ag2",    action="store_true")
    parser.add_argument("--show-split",  action="store_true")
    args = parser.parse_args()

    if args.validate or not any(vars(args).values()):
        validate_ag_dataset()

    if args.write_xyz:
        write_xyz_files(args.write_xyz)

    if args.show_ag2:
        recs = build_ag2_phaseA_records()
        print(f"\nAg2 Phase-A records ({len(recs)}):")
        for r in recs:
            print(
                f"  charge={r['charge']:+d}  E={r['E_kcal']:+.1f} kcal/mol"
                f"  bond_target={r['target_bond_ang']:.3f} Å"
                f"  EA={r['EA_kcal']:.2f}  IP={r['IP_kcal']:.2f} kcal/mol"
                f"  coords={'yes' if r['coords'] else 'no'}"
            )

    if args.show_split:
        train, val = split_train_validation()
        print(f"\nTrain group_keys: {[r['group_key'] for r in train]}")
        print(f"Val   group_keys: {[r['group_key'] for r in val]}")
