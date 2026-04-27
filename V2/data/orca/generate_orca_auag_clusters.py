#!/usr/bin/env python3
"""Generate ORCA input folders for Au/Ag cluster training data.

This script writes inputs only. It does not run ORCA.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ELEMENTS = ("Ag", "Au")
METHOD_OPT = "UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF Opt Grid5 FinalGrid6"
METHOD_GRAD = "UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF EnGrad Grid5 FinalGrid6"
METHOD_PROP = "UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF Grid5 FinalGrid6"


def multiplicities(n: int, charge: int) -> list[int]:
    ne = 11 * n - charge
    return [1, 3] if ne % 2 == 0 else [2, 4]


def write_orca(path, method, atoms, coords, charge, mult, nprocs=8, maxcore=4000, field=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"! {method}\n\n")
        f.write(f"%pal nprocs {nprocs} end\n")
        f.write(f"%maxcore {maxcore}\n")
        if field is not None:
            fx, fy, fz = field
            f.write("%elprop\n")
            f.write(f"  EField {fx:.8f}, {fy:.8f}, {fz:.8f}\n")
            f.write("end\n")
        f.write("\n")
        f.write(f"* xyz {charge} {mult}\n")
        for atom, r in zip(atoms, coords):
            f.write(f"{atom:2s} {r[0]: .10f} {r[1]: .10f} {r[2]: .10f}\n")
        f.write("*\n")


def linear_cluster(element, n, d):
    atoms = [element] * n
    coords = np.zeros((n, 3))
    coords[:, 0] = d * (np.arange(n) - (n - 1) / 2.0)
    return atoms, coords


def planar_seed(element, n, d):
    atoms = [element] * n
    coords = np.zeros((n, 3))
    if n == 2:
        coords[:, 0] = [-d / 2.0, d / 2.0]
    else:
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radius = d / (2 * np.sin(np.pi / n))
        coords[:, 0] = radius * np.cos(angles)
        coords[:, 1] = radius * np.sin(angles)
    return atoms, coords


def compact_seed(element, n, d, seed=0):
    atoms = [element] * n
    rng = np.random.default_rng(seed)
    coords = rng.normal(0.0, 1.0, size=(n, 3))
    coords -= coords.mean(axis=0)
    nn_scale = np.mean(np.linalg.norm(coords - coords[0], axis=1)[1:])
    coords *= d / max(1e-8, nn_scale)
    return atoms, coords


def distort(coords, scale, seed):
    rng = np.random.default_rng(seed)
    disp = rng.normal(0.0, scale, coords.shape)
    disp -= disp.mean(axis=0)
    return coords + disp


def generate(root: Path, n_min=2, n_max=8, n_distortions=20, nprocs=8, maxcore=4000, minimal=False):
    root.mkdir(parents=True, exist_ok=True)
    elements = ELEMENTS
    ns = range(n_min, n_max + 1)
    for element in elements:
        d0 = 2.55 if element == "Ag" else 2.65
        for n in ns:
            seeds = [
                ("linear",) + linear_cluster(element, n, d0),
                ("planar",) + planar_seed(element, n, d0),
            ]
            if n >= 4 and not minimal:
                seeds.append(("compact",) + compact_seed(element, n, d0, seed=100 + n))

            for seed_name, atoms, coords in seeds:
                for charge, label in [(0, "neutral"), (-1, "anion")]:
                    for mult in multiplicities(n, charge):
                        out = root / f"{element}{n}_{label}_{seed_name}_m{mult}_opt"
                        write_orca(out / "job.inp", METHOD_OPT, atoms, coords, charge, mult, nprocs, maxcore)

                    for k in range(n_distortions):
                        mult = multiplicities(n, charge)[0]
                        out = root / f"{element}{n}_{label}_{seed_name}_dist{k:03d}"
                        c2 = distort(coords, scale=0.02 + 0.003 * k, seed=10000 + n * 100 + k)
                        write_orca(out / "job.inp", METHOD_GRAD, atoms, c2, charge, mult, nprocs, maxcore)

                    if not minimal:
                        for axis, field in [("x", (0.001, 0, 0)), ("y", (0, 0.001, 0)), ("z", (0, 0, 0.001))]:
                            mult = multiplicities(n, charge)[0]
                            out = root / f"{element}{n}_{label}_{seed_name}_field_{axis}"
                            write_orca(out / "job.inp", METHOD_PROP, atoms, coords, charge, mult, nprocs, maxcore, field=field)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/orca/orca_auag_dataset")
    parser.add_argument("--n-min", type=int, default=2)
    parser.add_argument("--n-max", type=int, default=8)
    parser.add_argument("--n-distortions", type=int, default=20)
    parser.add_argument("--nprocs", type=int, default=8)
    parser.add_argument("--maxcore", type=int, default=4000)
    parser.add_argument("--minimal-debug-set", action="store_true", help="Generate n=2..3 with fewer geometry families.")
    args = parser.parse_args()
    if args.minimal_debug_set:
        args.n_min = 2
        args.n_max = 3
    generate(Path(args.root), args.n_min, args.n_max, args.n_distortions, args.nprocs, args.maxcore, args.minimal_debug_set)
    print(f"wrote ORCA inputs under {args.root}")


if __name__ == "__main__":
    main()
