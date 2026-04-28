#!/usr/bin/env python3
"""Generate ORCA EnGrad input files for the Ag2 minimal sanity dataset.

Creates job directories under data/AMS/:
  Ag2_neutral_R<d>/    7 points, charge=0, mult=1
  Ag2_anion_R<d>/      7 points, charge=-1, mult=2
  Ag2_cation_R<d>/     5 points, charge=+1, mult=2

Total: 19 DFT single-point jobs.

Run from the repo root:
    python scripts/gen_ag2_orca_inputs.py
Then submit each job directory with:
    cd data/AMS/Ag2_neutral_R2.7 && orca job.inp > job.out
"""

from __future__ import annotations
from pathlib import Path

# Bond lengths in Angstrom
BOND_LENGTHS_FULL = [2.2, 2.5, 2.7, 2.9, 3.2, 3.6, 4.2]
BOND_LENGTHS_CATION = [2.4, 2.6, 2.8, 3.1, 3.6]

ORCA_HEADER = """\
! PBE D3BJ def2-TZVP def2/J RIJCOSX TightSCF EnGrad

%pal nprocs 4 end

%scf
  MaxIter 500
  SlowConv true
end
"""

SYSTEMS = [
    # (label_prefix, charge, mult, bond_lengths)
    ("Ag2_neutral", 0,  1, BOND_LENGTHS_FULL),
    ("Ag2_anion",  -1,  2, BOND_LENGTHS_FULL),
    ("Ag2_cation", +1,  2, BOND_LENGTHS_CATION),
]

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data" / "AMS"


def write_job(directory: Path, charge: int, mult: int, r: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    inp = directory / "job.inp"
    xyz_block = (
        f"* xyz {charge} {mult}\n"
        f"Ag  0.000000  0.000000  0.000000\n"
        f"Ag  0.000000  0.000000  {r:.6f}\n"
        f"*\n"
    )
    inp.write_text(ORCA_HEADER + "\n" + xyz_block)


def main():
    jobs_written = 0
    for prefix, charge, mult, bond_lengths in SYSTEMS:
        for r in bond_lengths:
            label = f"{prefix}_R{r:.1f}".replace(".", "p")
            job_dir = OUT_ROOT / label
            write_job(job_dir, charge, mult, r)
            print(f"  wrote {job_dir.relative_to(ROOT)}/job.inp")
            jobs_written += 1

    print(f"\n{jobs_written} job directories created under data/AMS/")
    print("Run each with:  orca <job_dir>/job.inp > <job_dir>/job.out")


if __name__ == "__main__":
    main()
