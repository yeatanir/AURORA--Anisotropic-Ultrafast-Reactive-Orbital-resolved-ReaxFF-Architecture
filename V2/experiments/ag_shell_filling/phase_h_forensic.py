#!/usr/bin/env python3
"""Phase H — forensic shell-correction diagnostic.

Four independent checks before any joint refit:

  1. Ungated parity scan
     E_pair = -Delta * P_even(N_e)   (no geometry gates, no regularisation)
     Scan Delta 0→40 kcal/mol.  Ag2/Ag3 ordering must flip at Delta > 12.75.
     If it doesn't, there is a bug in electron count / EA sign / insertion.

  2. Shell-energy decomposition table
     For each cluster and charge state, print E_shell(neutral), E_shell(anion),
     E_shell(cation), EA_shift = E_shell_n - E_shell_a, IP_shift = E_shell_c - E_shell_n.
     Run for the fitted parameters from fit_shell_residuals.py results.

  3. Ungated TB scan
     Set g_cluster = 1 (disable gate).
     Scan w_TB across [-5, +5] in steps of 1 kcal/mol.
     For each w_TB, print EA/IP for Ag2-Ag6 and whether Ag3 > Ag2.
     Also try raw E_band (no C1 subtraction) to check if C1 is
     inadvertently cancelling the effect.

  4. Sign-convention verification
     Explicitly verify for each cluster:
       - Stabilising the anion (lower E_shell_anion) raises EA.
       - Stabilising the cation (lower E_shell_cation) raises IP.
     Print PASS/FAIL for each.

Usage:
    python experiments/ag_shell_filling/phase_h_forensic.py
    python experiments/ag_shell_filling/phase_h_forensic.py --section 1
    python experiments/ag_shell_filling/phase_h_forensic.py --section 3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT       = SCRIPT_DIR.parent.parent
DATA       = ROOT / "data"
TRAINING   = ROOT / "training"
RESULTS    = SCRIPT_DIR / "results"

for p in (str(SCRIPT_DIR), str(ROOT / "src"), str(TRAINING), str(DATA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from aurora_shell_common import (
    count_valence_electrons, parity_projector, EV_TO_KCAL,
)
from aurora_tb_shell import TBShellCorrection
from ag_clusters_dft import COORDS, ea_kcal, ip_kcal

# ── fixture baseline (Phase A-MC) ─────────────────────────────────────────────
EA_BASE = {2: 52.01, 3: 26.45, 4: 42.20, 5: 42.24, 6: 31.83}
IP_BASE = {2: 141.25, 3: 152.96, 4: 168.66, 5: 160.30, 6: 155.67}

TRAIN_N = [2, 3, 4, 5, 6]

# ── helpers ───────────────────────────────────────────────────────────────────

def _coords_tensor(n: int, charge: int) -> torch.Tensor | None:
    c = COORDS.get((n, charge))
    if c is None:
        return None
    return torch.tensor(c, dtype=torch.float32)


def _sep(char="─", width=80):
    print(char * width)


def _header(title: str):
    _sep("═")
    print(f"  {title}")
    _sep("═")


# ═════════════════════════════════════════════════════════════════════════════
# Section 1 — Ungated parity scan
# ═════════════════════════════════════════════════════════════════════════════

def section1_parity_scan():
    _header("SECTION 1 — Ungated parity scan: E_pair = -Delta * P_even(N_e)")

    print("""
  Physics:
    Ag2 neutral  N_e=2 (even) → E_shell = -Delta
    Ag2 anion    N_e=3 (odd)  → E_shell =  0
    EA_shift(Ag2) = -Delta - 0 = -Delta          (EA decreases)

    Ag3 neutral  N_e=3 (odd)  → E_shell =  0
    Ag3 anion    N_e=4 (even) → E_shell = -Delta
    EA_shift(Ag3) = 0 - (-Delta) = +Delta        (EA increases)

  Expected flip:  EA_Ag3_new > EA_Ag2_new  ⟺  Delta > 12.75 kcal/mol
""")

    # Pre-compute N_e parity for all (n, charge) in training set
    parity = {}
    for n in TRAIN_N:
        for q in [0, -1, +1]:
            Ne = count_valence_electrons(n, q)
            parity[(n, q)] = parity_projector(Ne)

    print(f"  Electron-count parity table:")
    print(f"  {'Cluster':>8} {'q':>4} {'N_e':>5} {'P_even':>7}")
    _sep()
    for n in TRAIN_N:
        for q in [0, -1, +1]:
            Ne = count_valence_electrons(n, q)
            Pe = parity_projector(Ne)
            lbl = {0: "neutral", -1: "anion  ", +1: "cation "}[q]
            print(f"  Ag{n:d} {lbl}  q={q:+d}  N_e={Ne:2d}  P_even={Pe}")
    print()

    print(f"  {'Delta':>7}  " + "  ".join(f"{'Ag'+str(n)+' EA':>9}" for n in TRAIN_N)
          + f"  {'Ag3>Ag2?':>10}  {'Ag5>Ag4?':>10}")
    _sep()

    flip_delta = None
    for delta_int in range(0, 45, 5):
        delta = float(delta_int)
        ea = {}
        for n in TRAIN_N:
            # E_shell for neutral, anion, cation
            def eshell(n, q, delta):
                Ne = count_valence_electrons(n, q)
                Pe = parity_projector(Ne)
                return -delta * Pe

            Es_n = eshell(n,  0, delta)
            Es_a = eshell(n, -1, delta)
            Es_c = eshell(n, +1, delta)

            ea[n] = EA_BASE[n] + (Es_n - Es_a)

        ag3_gt_ag2 = "✓ PASS" if ea[3] > ea[2] else "✗ FAIL"
        ag5_gt_ag4 = "✓ PASS" if ea[5] > ea[4] else "✗ FAIL"

        row = f"  {delta:7.1f}  " + "  ".join(f"{ea[n]:9.2f}" for n in TRAIN_N)
        row += f"  {ag3_gt_ag2:>10}  {ag5_gt_ag4:>10}"
        print(row)

        if ea[3] > ea[2] and flip_delta is None:
            flip_delta = delta

    print()
    if flip_delta is not None:
        print(f"  ✓ Ag2/Ag3 ordering flips at Delta = {flip_delta:.1f} kcal/mol")
        print(f"    (analytic prediction: 12.75 kcal/mol)")
    else:
        print("  ✗ Ag2/Ag3 ordering DID NOT FLIP — BUG IN SIGN/PARITY")

    print()
    print("  Required Delta to match reference Ag2/Ag3 gap:")
    print(f"    EA_ref(Ag3) - EA_ref(Ag2) = {ea_kcal(3):.2f} - {ea_kcal(2):.2f} = {ea_kcal(3)-ea_kcal(2):.2f} kcal/mol")
    print(f"    Baseline gap:               {EA_BASE[3]:.2f} - {EA_BASE[2]:.2f} = {EA_BASE[3]-EA_BASE[2]:.2f} kcal/mol")
    print(f"    Required 2*Delta:           ~{ea_kcal(3)-ea_kcal(2) - (EA_BASE[3]-EA_BASE[2]):.1f} kcal/mol")
    req = abs(ea_kcal(3) - ea_kcal(2) - (EA_BASE[3] - EA_BASE[2])) / 2.0
    print(f"    Required Delta:             ~{req:.1f} kcal/mol")


# ═════════════════════════════════════════════════════════════════════════════
# Section 2 — Shell-energy decomposition from fitted parameters
# ═════════════════════════════════════════════════════════════════════════════

def section2_decomposition():
    _header("SECTION 2 — Shell-energy decomposition (fitted params)")

    # Try to load fitted params
    def load_params(path, default=None):
        p = RESULTS / path
        if p.exists():
            return json.loads(p.read_text())
        return default

    pathA_params = load_params("path_A_params.json")
    pathB_params = load_params("path_B_params.json")
    pathC_params = load_params("path_C_params.json")

    if pathA_params is None and pathB_params is None and pathC_params is None:
        print("  No fitted params found in results/. Run fit_shell_residuals.py first.")
        return

    print(f"\n  {'Cluster':>8} {'charge':>7} {'N_e':>5} {'P_even':>7} "
          f"{'E_shell_A':>11} {'E_shell_B':>11} {'E_shell_C':>11}")
    _sep()

    # Load corrections — re-instantiate with fitted params
    from aurora_shell_parity  import ParityShellCorrection
    from aurora_shell_jellium import JelliumShellCorrection

    corrA = corrB = corrC = None
    if pathA_params:
        corrA = ParityShellCorrection(
            Delta0   = pathA_params.get("Delta0",    20.0),
            N_decay  = pathA_params.get("N_decay",    1.5),
            alpha    = pathA_params.get("alpha",      1.0),
            z0       = pathA_params.get("z0",         1.0),
        )
    if pathB_params:
        corrB = JelliumShellCorrection(
            w_shell    = pathB_params.get("w_shell",    1.0),
            Delta_pair = pathB_params.get("Delta_pair", 5.0),
            omega0     = pathB_params.get("omega0",     1.0),
        )
    if pathC_params:
        corrC = TBShellCorrection(w_tb=pathC_params.get("w_tb", 1.0))
        if "poly_coeffs" in pathC_params:
            corrC.poly_coeffs = pathC_params["poly_coeffs"]

    # For each cluster, print shell energy for each charge state
    ea_shifts = {p: {} for p in ["A", "B", "C"]}
    ip_shifts = {p: {} for p in ["A", "B", "C"]}

    for n in TRAIN_N:
        R = _coords_tensor(n, 0)  # neutral geometry as proxy for all states
        if R is None:
            continue
        for q in [0, -1, +1]:
            Ne = count_valence_electrons(n, q)
            Pe = parity_projector(Ne)
            lbl = {0: "neutral", -1: "anion  ", +1: "cation "}[q]

            eA = eB = eC = float("nan")
            with torch.no_grad():
                if corrA is not None:
                    eA = float(corrA(R, n, q)["energy"].detach())
                if corrB is not None:
                    eB = float(corrB(R, n, q)["energy"].detach())
                if corrC is not None:
                    R_q_tmp = _coords_tensor(n, q)
                    R_q = R if R_q_tmp is None else R_q_tmp
                    eC = float(corrC(R_q, n, q)["energy"].detach())

            print(f"  Ag{n} {lbl}  q={q:+d}  N_e={Ne:2d}  P_even={Pe}  "
                  f"{eA:11.3f}  {eB:11.3f}  {eC:11.3f}")

        print()

    # Now print EA/IP shifts
    print(f"\n  EA shift = E_shell(neutral) - E_shell(anion)")
    print(f"  IP shift = E_shell(cation)  - E_shell(neutral)")
    print()
    print(f"  {'Cluster':>7} {'EA_ref':>8} {'EA_base':>8} "
          f"{'shift_A':>9} {'shift_B':>9} {'shift_C':>9} "
          f"{'EA_A':>8} {'EA_B':>8} {'EA_C':>8}")
    _sep()

    for n in TRAIN_N:
        R_n  = _coords_tensor(n,  0)
        R_a_tmp = _coords_tensor(n, -1); R_a = R_n if R_a_tmp is None else R_a_tmp
        R_c_tmp = _coords_tensor(n, +1); R_c = R_n if R_c_tmp is None else R_c_tmp
        if R_n is None:
            continue

        shifts = {}
        for tag, corr in [("A", corrA), ("B", corrB), ("C", corrC)]:
            if corr is None:
                shifts[tag] = float("nan")
                continue
            with torch.no_grad():
                eN = float(corr(R_n, n,  0)["energy"].detach())
                eA = float(corr(R_a, n, -1)["energy"].detach())
            shifts[tag] = eN - eA  # EA shift

        ea_ref  = ea_kcal(n)
        ea_base = EA_BASE[n]
        eA_A = ea_base + shifts["A"]
        eA_B = ea_base + shifts["B"]
        eA_C = ea_base + shifts["C"]

        print(f"  Ag{n}     {ea_ref:8.2f} {ea_base:8.2f} "
              f"{shifts['A']:9.3f} {shifts['B']:9.3f} {shifts['C']:9.3f} "
              f"{eA_A:8.2f} {eA_B:8.2f} {eA_C:8.2f}")

    print()
    print(f"  {'Cluster':>7} {'IP_ref':>8} {'IP_base':>8} "
          f"{'shift_A':>9} {'shift_B':>9} {'shift_C':>9}")
    _sep()

    for n in TRAIN_N:
        R_n = _coords_tensor(n,  0)
        R_c = (_coords_tensor(n, +1) if _coords_tensor(n, +1) is not None else R_n)
        if R_n is None:
            continue

        shifts_ip = {}
        for tag, corr in [("A", corrA), ("B", corrB), ("C", corrC)]:
            if corr is None:
                shifts_ip[tag] = float("nan")
                continue
            with torch.no_grad():
                eN = float(corr(R_n, n,  0)["energy"].detach())
                eC = float(corr(R_c, n, +1)["energy"].detach())
            shifts_ip[tag] = eC - eN

        ip_ref  = ip_kcal(n)
        ip_base = IP_BASE[n]
        print(f"  Ag{n}     {ip_ref:8.2f} {ip_base:8.2f} "
              f"{shifts_ip['A']:9.3f} {shifts_ip['B']:9.3f} {shifts_ip['C']:9.3f}")


# ═════════════════════════════════════════════════════════════════════════════
# Section 3 — Ungated TB scan
# ═════════════════════════════════════════════════════════════════════════════

def _tb_band_energy_raw(tb: TBShellCorrection, R: torch.Tensor, n: int, q: int) -> float:
    """Raw E_band (no curvature subtraction, no gate), in kcal/mol."""
    Ne = count_valence_electrons(n, q)
    H  = tb.build_hamiltonian(R)
    info = tb.band_energy(H, Ne, zero_T=False)
    return float(info["E_band"].detach()) * EV_TO_KCAL


def _tb_residual_c1_ungated(tb: TBShellCorrection, R: torch.Tensor, n: int, q: int) -> float:
    """C1 curvature residual with g_cluster forced to 1, in kcal/mol."""
    Ne = count_valence_electrons(n, q)
    H  = tb.build_hamiltonian(R)
    E_band = tb.band_energy(H, Ne)["E_band"]
    if Ne > 1:
        band_m = tb.band_energy(H, Ne - 1)["E_band"]
    else:
        band_m = E_band.new_zeros(())
    band_p = tb.band_energy(H, Ne + 1)["E_band"]
    residual = E_band - 0.5 * (band_m + band_p)
    return float(residual.detach()) * EV_TO_KCAL


def section3_tb_scan():
    _header("SECTION 3 — Ungated TB scan  (g_cluster = 1 forced)")

    tb = TBShellCorrection(w_tb=1.0)

    # Print TB diagnostics for Ag2 and Ag3 first
    print("\n  ── TB spectrum diagnostics ──\n")
    for n in [2, 3, 4, 5, 6]:
        R = _coords_tensor(n, 0)
        if R is None:
            print(f"  Ag{n}: no coordinates")
            continue
        print(f"  Ag{n} (n_atoms={n}):")
        for q, lbl in [(0, "neutral"), (-1, "anion  "), (+1, "cation ")]:
            Ne = count_valence_electrons(n, q)
            Pe = parity_projector(Ne)
            H  = tb.build_hamiltonian(R)
            info = tb.band_energy(H, Ne, zero_T=True)  # zero-T for clarity
            evals = [f"{float(e):.3f}" for e in info["eigenvalues"].detach()]
            occs  = [f"{float(o):.2f}"  for o in info["occ"].detach()]
            raw_kcal = float(info["E_band"].detach()) * EV_TO_KCAL
            c1_kcal  = _tb_residual_c1_ungated(tb, R, n, q)
            print(f"    {lbl} q={q:+d} N_e={Ne:2d} P_even={Pe}")
            print(f"      eigenvalues (eV): {evals}")
            print(f"      occupations:      {occs}")
            print(f"      HOMO={info['homo_e']:.3f} eV  LUMO={info['lumo_e']:.3f} eV  "
                  f"gap={info['gap_eV']:.3f} eV")
            print(f"      E_band={raw_kcal:9.3f} kcal/mol  E_C1_residual={c1_kcal:9.3f} kcal/mol")
        print()

    # Now the scan: vary w_TB, compute EA/IP using C1 residual (ungated)
    print("\n  ── w_TB scan with C1 residual (g_cluster=1) ──\n")
    print(f"  {'w_TB':>6}  " + "  ".join(f"{'Ag'+str(n)+'_EA':>9}" for n in TRAIN_N)
          + f"  {'Ag3>Ag2?':>10}  {'Ag5>Ag4?':>10}")
    _sep()

    flip_w = None
    for w_int in range(-5, 6):
        w_tb = float(w_int)
        ea = {}
        for n in TRAIN_N:
            R_n = _coords_tensor(n, 0)
            R_a = (_coords_tensor(n, -1) if _coords_tensor(n, -1) is not None else R_n)
            if R_n is None:
                ea[n] = float("nan")
                continue
            c1_n = _tb_residual_c1_ungated(tb, R_n, n,  0)
            c1_a = _tb_residual_c1_ungated(tb, R_a, n, -1)
            ea_shift = w_tb * (c1_n - c1_a)
            ea[n] = EA_BASE[n] + ea_shift

        ag3_gt = "✓" if ea[3] > ea[2] else "✗"
        ag5_gt = "✓" if ea[5] > ea[4] else "✗"
        row = f"  {w_tb:6.1f}  " + "  ".join(f"{ea[n]:9.2f}" for n in TRAIN_N)
        row += f"  {ag3_gt:>10}  {ag5_gt:>10}"
        print(row)

        if ea[3] > ea[2] and flip_w is None:
            flip_w = w_tb

    print()
    if flip_w is not None:
        print(f"  ✓ Ag2/Ag3 ordering flips at w_TB = {flip_w:.1f}")
    else:
        print("  ✗ C1 curvature cannot flip Ag2/Ag3 for any integer w_TB in [-5, 5]")

    # Also try raw E_band (no subtraction)
    print("\n\n  ── w_TB scan with RAW E_band (no C1 subtraction, g_cluster=1) ──\n")
    print(f"  {'w_TB':>6}  " + "  ".join(f"{'Ag'+str(n)+'_EA':>9}" for n in TRAIN_N)
          + f"  {'Ag3>Ag2?':>10}")
    _sep()

    flip_w_raw = None
    for w_int in range(-5, 6):
        w_tb = float(w_int)
        ea = {}
        for n in TRAIN_N:
            R_n = _coords_tensor(n, 0)
            R_a = (_coords_tensor(n, -1) if _coords_tensor(n, -1) is not None else R_n)
            if R_n is None:
                ea[n] = float("nan")
                continue
            raw_n = _tb_band_energy_raw(tb, R_n, n,  0)
            raw_a = _tb_band_energy_raw(tb, R_a, n, -1)
            ea_shift = w_tb * (raw_n - raw_a)
            ea[n] = EA_BASE[n] + ea_shift

        ag3_gt = "✓" if ea[3] > ea[2] else "✗"
        row = f"  {w_tb:6.1f}  " + "  ".join(f"{ea[n]:9.2f}" for n in TRAIN_N)
        row += f"  {ag3_gt:>10}"
        print(row)

        if ea[3] > ea[2] and flip_w_raw is None:
            flip_w_raw = w_tb

    print()
    if flip_w_raw is not None:
        print(f"  ✓ Raw E_band Ag2/Ag3 ordering flips at w_TB = {flip_w_raw:.1f}")
    else:
        print("  ✗ Raw E_band cannot flip Ag2/Ag3 for any integer w_TB in [-5, 5]")

    # C1 decomposition diagnosis
    print("\n\n  ── C1 residual decomposition: is the subtraction hurting? ──\n")
    print(f"  {'Cluster':>7} {'q':>4} {'N_e':>5} {'E_band':>10} {'E_band_m1':>11} "
          f"{'E_band_p1':>11} {'C1_resid':>10}")
    _sep()
    for n in TRAIN_N:
        for q in [0, -1, +1]:
            R_tmp = _coords_tensor(n, q); R = _coords_tensor(n, 0) if R_tmp is None else R_tmp
            if R is None:
                continue
            Ne = count_valence_electrons(n, q)
            lbl = {0: "n", -1: "a", +1: "c"}[q]
            H   = tb.build_hamiltonian(R)
            E_band = float(tb.band_energy(H, Ne)["E_band"].detach()) * EV_TO_KCAL
            E_m = float(tb.band_energy(H, max(1, Ne-1))["E_band"].detach()) * EV_TO_KCAL
            E_p = float(tb.band_energy(H, Ne+1)["E_band"].detach()) * EV_TO_KCAL
            C1  = E_band - 0.5*(E_m + E_p)
            print(f"  Ag{n}/{lbl}    {q:+d}  {Ne:3d}  {E_band:10.3f}  {E_m:11.3f}  "
                  f"{E_p:11.3f}  {C1:10.3f}")
        # EA shift from C1:
        R_n = _coords_tensor(n, 0)
        R_a = (_coords_tensor(n, -1) if _coords_tensor(n, -1) is not None else R_n)
        if R_n is not None:
            c1_n = _tb_residual_c1_ungated(tb, R_n, n,  0)
            c1_a = _tb_residual_c1_ungated(tb, R_a, n, -1)
            print(f"  → EA_shift_C1_per_unit_w_TB = {c1_n - c1_a:+.4f} kcal/mol")
        print()


# ═════════════════════════════════════════════════════════════════════════════
# Section 4 — Sign-convention verification
# ═════════════════════════════════════════════════════════════════════════════

def section4_sign_check():
    _header("SECTION 4 — Sign-convention verification")
    print("""
  EA = E(neutral) - E(anion)
  IP = E(cation)  - E(neutral)

  Adding E_shell to each state:
    EA_corrected = (E_neutral + E_shell_n) - (E_anion + E_shell_a)
                 = EA_baseline + (E_shell_n - E_shell_a)

  Therefore:
    Lowering E_shell_anion  (more negative E_shell_a) → EA_shift positive → EA rises. ✓
    Lowering E_shell_cation (more negative E_shell_c) → IP_shift positive → IP rises.  ✓
    Lowering E_shell_neutral→ EA_shift negative → EA falls;  IP_shift positive → IP rises.

  Verification for ungated parity  E_shell = -Delta * P_even(N_e):
""")

    Delta = 20.0
    print(f"  Using Delta = {Delta:.1f} kcal/mol\n")
    print(f"  {'Cluster':>7} {'q':>4} {'N_e':>5} {'P_even':>7} "
          f"{'E_shell':>9}  Effect on EA/IP")
    _sep()

    for n in TRAIN_N:
        for q in [0, -1, +1]:
            Ne = count_valence_electrons(n, q)
            Pe = parity_projector(Ne)
            Es = -Delta * Pe
            lbl = {0: "neutral", -1: "anion  ", +1: "cation "}[q]
            if q == -1:
                effect = f"↓ E_anion by {abs(Es):.1f}  → EA {'rises' if Es < 0 else 'falls'}"
            elif q == +1:
                effect = f"↓ E_cation by {abs(Es):.1f} → IP {'rises' if Es < 0 else 'falls'}"
            else:
                effect = f"↓ E_neutral by {abs(Es):.1f} → EA falls, IP rises" if Es < 0 else "no effect"
            print(f"  Ag{n} {lbl}  q={q:+d}  N_e={Ne:2d}  P_even={Pe}  "
                  f"E_shell={Es:7.1f}  {effect}")
        print()

    print("  EA shifts with Delta=20:")
    print(f"  {'Cluster':>7} {'EA_base':>9} {'EA_shift':>10} {'EA_new':>9} {'EA_ref':>9} {'correct dir?':>14}")
    _sep()
    for n in TRAIN_N:
        Ne_n = count_valence_electrons(n,  0)
        Ne_a = count_valence_electrons(n, -1)
        Es_n = -Delta * parity_projector(Ne_n)
        Es_a = -Delta * parity_projector(Ne_a)
        ea_shift = Es_n - Es_a
        ea_new   = EA_BASE[n] + ea_shift
        ea_ref   = ea_kcal(n)
        err_base = EA_BASE[n] - ea_ref
        err_new  = ea_new - ea_ref
        correct = "✓" if abs(err_new) < abs(err_base) else "✗"
        print(f"  Ag{n}     {EA_BASE[n]:9.2f} {ea_shift:10.2f} {ea_new:9.2f} "
              f"{ea_ref:9.2f} {correct:>14} (err: {err_new:+.2f})")

    print()
    print("  PASS: all Ag clusters where |EA_new - EA_ref| < |EA_base - EA_ref|")
    print("  (A failure here means the correction is in the wrong direction.)")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", type=int, default=0,
                    help="Run only one section (1-4). 0 = all (default).")
    args = ap.parse_args()

    sections = {1: section1_parity_scan,
                2: section2_decomposition,
                3: section3_tb_scan,
                4: section4_sign_check}

    if args.section == 0:
        for fn in sections.values():
            fn()
            print()
    elif args.section in sections:
        sections[args.section]()
    else:
        print(f"Unknown section {args.section}. Use 1-4.")
        sys.exit(1)


if __name__ == "__main__":
    main()
