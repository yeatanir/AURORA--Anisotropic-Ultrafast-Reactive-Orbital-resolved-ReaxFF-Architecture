#!/usr/bin/env python3
"""Test 3: Electron localization symmetry check for Ag2⁻.

For a perfectly symmetric Ag2⁻ dimer, the excess carrier should be shared
equally: Q_eff[0] ≈ Q_eff[1].  Asymmetry > 0.3e signals a bias in the
ownership / Coulomb coupling.

Usage (no DFT needed — runs AURORA on a model geometry):
    python scripts/test3_electron_localization.py

Or with DFT data (after ORCA runs):
    python scripts/test3_electron_localization.py --orca-root data/AMS
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import initialize_carriers
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet
from ReaxFF_lite import AuroraHostLattice


def build_ag2_model(r: float, charge: int):
    elements = ["Ag", "Ag"]
    R = torch.zeros(2, 3)
    R[1, 2] = r
    injected = max(0, -charge)
    # deterministic=True: no jitter so symmetric dimer starts with symmetric carriers.
    init = initialize_carriers(elements, R, mode="metal-explicit",
                               injected_electrons=injected, deterministic=True)
    at = torch.zeros(2, dtype=torch.long)
    host = AuroraHostLattice(
        1, at,
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.bool),
        element_symbols=["Ag"],
    )
    return AuroraNet(elements, init, host=host,
                     strict_neutrality=(charge == 0),
                     allow_net_charge=(charge != 0)), R


PASS_THRESHOLD = 0.3  # max allowed |Q1 - Q2| for symmetric dimer


def check_localization(r: float, charge: int, relax_steps: int = 60):
    model, R = build_ag2_model(r, charge)
    relax_electrons(model, R, n_inner=relax_steps, lr=5e-3)
    with torch.no_grad():
        E, info = model(R)
    Q_eff = info["Q_eff"].detach().cpu()
    asymmetry = abs(float(Q_eff[0]) - float(Q_eff[1]))
    status = "PASS" if asymmetry < PASS_THRESHOLD else "FAIL"
    print(f"  R={r:.2f}Å  Q_eff=[{float(Q_eff[0]):+.3f}, {float(Q_eff[1]):+.3f}]"
          f"  |ΔQ|={asymmetry:.3f}  [{status}]")
    return asymmetry < PASS_THRESHOLD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relax-steps", type=int, default=60)
    args = parser.parse_args()

    print("Test 3: Electron localization symmetry in Ag2⁻")
    print(f"  Threshold: |Q_eff[0] - Q_eff[1]| < {PASS_THRESHOLD}e")
    print()

    bond_lengths = [2.5, 2.7, 2.9, 3.2]
    results = []
    for r in bond_lengths:
        ok = check_localization(r, charge=-1, relax_steps=args.relax_steps)
        results.append(ok)

    print()
    n_pass = sum(results)
    print(f"Result: {n_pass}/{len(results)} geometries pass symmetry check")
    if n_pass == len(results):
        print("PASS: ownership model distributes excess carrier symmetrically")
    else:
        print("FAIL: asymmetric carrier localization — check ownership/Coulomb coupling")
        sys.exit(1)


if __name__ == "__main__":
    main()
