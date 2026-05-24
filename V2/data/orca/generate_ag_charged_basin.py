#!/usr/bin/env python3
"""Generate focused ORCA jobs for Ag charged-basin force data.

The generator starts from the optimized McKee/Samokhvalov Ag geometries already
stored in ``data/ag_clusters_dft.py``.  For each requested size and charge it
writes:

- an optimization anchor at the chosen DFT level;
- thermal-kick single-point gradient jobs from the optimized geometry;
- interpolation single-point gradients between the neutral and charged minima.

This is intentionally small and force-focused, not AIMD.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
if str(DATA) not in sys.path:
    sys.path.insert(0, str(DATA))

from ag_clusters_dft import COORDS

CHARGES = {"neutral": 0, "cation": +1, "anion": -1}


def multiplicity(n: int, charge: int) -> int:
    return 1 if (n - charge) % 2 == 0 else 2


def method_line(functional: str, basis: str, task: str) -> str:
    pieces = [
        "UKS",
        functional,
        basis,
        "def2-ECP",
        "RIJCOSX",
        "def2/J",
        "TightSCF",
    ]
    if task == "opt":
        pieces.append("Opt")
    elif task == "engrad":
        pieces.append("EnGrad")
    else:
        raise ValueError(f"unknown ORCA task {task!r}")
    return " ".join(pieces)


def write_orca(path: Path, method: str, coords: np.ndarray, charge: int, mult: int,
               nprocs: int, maxcore: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"! {method}",
        "",
        f"%pal nprocs {nprocs} end",
        f"%maxcore {maxcore}",
        "",
        "%scf",
        "  MaxIter 500",
        "end",
        "",
        f"* xyz {charge} {mult}",
    ]
    for r in coords:
        lines.append(f"Ag {r[0]: .10f} {r[1]: .10f} {r[2]: .10f}")
    lines.append("*")
    path.write_text("\n".join(lines) + "\n")


def thermal_kick(coords: np.ndarray, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    disp = rng.normal(0.0, scale, size=coords.shape)
    disp -= disp.mean(axis=0, keepdims=True)
    return coords + disp


def write_submit_script(root: Path, orca_path: str):
    script = root / "run_pending.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"ORCA=${{ORCA:-{orca_path}}}\n"
        "ROOT=$(cd \"$(dirname \"$0\")\" && pwd)\n"
        "tmp=$(mktemp)\n"
        "trap 'rm -f \"$tmp\"' EXIT\n"
        "find \"$ROOT\" -name job.inp | sort > \"$tmp\"\n"
        "while IFS= read -r inp; do\n"
        "  dir=$(dirname \"$inp\")\n"
        "  if [ -f \"$dir/job.out\" ] && grep -q \"ORCA TERMINATED NORMALLY\" \"$dir/job.out\"; then\n"
        "    echo \"skip $dir\"\n"
        "    continue\n"
        "  fi\n"
        "  echo \"run $dir\"\n"
        "  (cd \"$dir\" && \"$ORCA\" job.inp > job.out 2>&1 < /dev/null)\n"
        "done < \"$tmp\"\n"
    )
    script.chmod(0o755)


def generate(args):
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    opt_method = method_line(args.functional, args.basis, "opt")
    grad_method = method_line(args.functional, args.basis, "engrad")
    sizes = range(args.n_min, args.n_max + 1)
    charge_items = [(name, CHARGES[name]) for name in args.charges.split(",")]
    written = 0

    for n in sizes:
        for charge_name, charge in charge_items:
            coords0 = COORDS.get((n, charge))
            if coords0 is None:
                continue
            coords = np.asarray(coords0, dtype=float)
            mult = multiplicity(n, charge)
            base = root / f"Ag{n}_{charge_name}"

            write_orca(base / "opt" / "job.inp", opt_method, coords, charge, mult, args.nprocs, args.maxcore)
            written += 1

            for k in range(args.n_thermal):
                scale = args.thermal_scale * (1.0 + 0.25 * k)
                kicked = thermal_kick(coords, scale=scale, seed=args.seed + 1000 * n + 100 * charge + k)
                write_orca(base / f"thermal_{k:02d}" / "job.inp", grad_method, kicked, charge, mult,
                           args.nprocs, args.maxcore)
                written += 1

        neutral = COORDS.get((n, 0))
        if neutral is None:
            continue
        neutral = np.asarray(neutral, dtype=float)
        for charge_name, charge in charge_items:
            if charge == 0:
                continue
            charged = COORDS.get((n, charge))
            if charged is None:
                continue
            charged = np.asarray(charged, dtype=float)
            if charged.shape != neutral.shape:
                continue
            mult = multiplicity(n, charge)
            for k in range(1, args.n_interp + 1):
                alpha = k / (args.n_interp + 1)
                coords = (1.0 - alpha) * neutral + alpha * charged
                out = root / f"Ag{n}_{charge_name}" / f"interp_from_neutral_{k:02d}"
                write_orca(out / "job.inp", grad_method, coords, charge, mult, args.nprocs, args.maxcore)
                written += 1

    write_submit_script(root, args.orca)
    (root / "README.md").write_text(
        "# Ag Charged-Basin ORCA Jobs\n\n"
        f"- functional: `{args.functional}`\n"
        f"- basis: `{args.basis}`\n"
        "- ECP: `def2-ECP`\n"
        "- acceleration: `RIJCOSX def2/J`\n"
        f"- n range: Ag{args.n_min}-Ag{args.n_max}\n"
        f"- charges: `{args.charges}`\n"
        f"- jobs written: {written}\n\n"
        "Run pending jobs with:\n\n"
        "```bash\n"
        "./run_pending.sh\n"
        "```\n"
    )
    return written


def main():
    ap = argparse.ArgumentParser(description="Generate Ag charged-basin ORCA input set")
    ap.add_argument("--root", type=Path, default=ROOT / "data/orca/ag_charged_basin_wb97xd3")
    ap.add_argument("--n-min", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=6)
    ap.add_argument("--charges", default="neutral,cation,anion")
    ap.add_argument("--functional", default="wB97X-D3")
    ap.add_argument("--basis", default="def2-SVP")
    ap.add_argument("--n-thermal", type=int, default=3)
    ap.add_argument("--n-interp", type=int, default=3)
    ap.add_argument("--thermal-scale", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=20260524)
    ap.add_argument("--nprocs", type=int, default=8)
    ap.add_argument("--maxcore", type=int, default=4000)
    ap.add_argument("--orca", default="/Users/yeatanir/PhD/Orca/orca_6_1_1_macosx_arm64_openmpi411/orca")
    args = ap.parse_args()
    written = generate(args)
    print(f"wrote {written} ORCA jobs under {args.root}")


if __name__ == "__main__":
    main()
