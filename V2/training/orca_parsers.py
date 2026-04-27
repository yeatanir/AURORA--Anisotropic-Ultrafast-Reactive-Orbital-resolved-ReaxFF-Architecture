"""ORCA parsers for AURORA Au/Ag training data."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

HARTREE_TO_KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903


def parse_engrad(path):
    text = Path(path).read_text().splitlines()
    natoms = None
    energy = None
    gradients: list[float] = []

    i = 0
    while i < len(text):
        line = text[i].strip().lower()
        if "number of atoms" in line:
            j = i + 1
            while j < len(text):
                try:
                    natoms = int(text[j].strip())
                    break
                except ValueError:
                    j += 1
        elif "current total energy" in line:
            j = i + 1
            while j < len(text):
                try:
                    energy = float(text[j].strip())
                    break
                except ValueError:
                    j += 1
        elif "current gradient" in line:
            if natoms is None:
                raise ValueError(f"gradient appears before atom count in {path}")
            vals = []
            j = i + 1
            while j < len(text) and len(vals) < 3 * natoms:
                try:
                    vals.append(float(text[j].strip()))
                except ValueError:
                    pass
                j += 1
            gradients = vals
        i += 1

    if natoms is None or energy is None or len(gradients) != 3 * natoms:
        raise ValueError(f"could not parse ORCA engrad file: {path}")

    grad_h_bohr = np.array(gradients, dtype=float).reshape(natoms, 3)
    return {
        "E_kcal": float(energy * HARTREE_TO_KCAL),
        "F_kcal_A": -grad_h_bohr * HARTREE_TO_KCAL / BOHR_TO_ANG,
    }


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].strip())
    atoms = []
    coords = []
    for line in lines[2:2 + n]:
        parts = line.split()
        atoms.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    return atoms, np.array(coords, dtype=float)


def parse_xyz_from_input(path):
    atoms = []
    coords = []
    in_xyz = False
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("* xyz"):
            in_xyz = True
            continue
        if in_xyz and stripped == "*":
            break
        if in_xyz and stripped:
            parts = stripped.split()
            atoms.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not atoms:
        raise ValueError(f"no xyz block in {path}")
    return atoms, np.array(coords, dtype=float)


def parse_charge_mult_from_input(path):
    for line in Path(path).read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 4 and parts[0] == "*" and parts[1].lower() == "xyz":
            return int(parts[2]), int(parts[3])
    raise ValueError(f"no xyz charge/multiplicity line in {path}")


def parse_job_id(path):
    name = Path(path).name
    m = re.match(r"(?P<element>Ag|Au)(?P<n>\d+)_(?P<family>neutral|anion)_(?P<rest>.+)", name)
    if not m:
        return {"id": name, "element": None, "n": None, "family": None}
    return {"id": name, "element": m.group("element"), "n": int(m.group("n")), "family": m.group("family")}


def find_geometry(job_dir: Path):
    xyzs = sorted(job_dir.glob("*.xyz"))
    if xyzs:
        return read_xyz(xyzs[0])
    return parse_xyz_from_input(job_dir / "job.inp")


def parse_orca_job(job_dir: Path):
    job_dir = Path(job_dir)
    inp = job_dir / "job.inp"
    engrad = job_dir / "job.engrad"
    if not engrad.exists():
        engrad_matches = sorted(job_dir.glob("*.engrad"))
        if engrad_matches:
            engrad = engrad_matches[0]
    if not inp.exists() or not engrad.exists():
        return None

    atoms, coords = find_geometry(job_dir)
    charge, mult = parse_charge_mult_from_input(inp)
    parsed = parse_engrad(engrad)
    meta = parse_job_id(job_dir)
    item = {
        **meta,
        "charge": charge,
        "multiplicity": mult,
        "atoms": atoms,
        "R": coords,
        "E_kcal": parsed["E_kcal"],
        "F_kcal_A": parsed["F_kcal_A"],
        "source": str(job_dir),
    }
    return item


def parse_orca_tree(root: Path):
    root = Path(root)
    items = []
    for inp in sorted(root.glob("**/job.inp")):
        item = parse_orca_job(inp.parent)
        if item is not None:
            items.append(item)
    return items
