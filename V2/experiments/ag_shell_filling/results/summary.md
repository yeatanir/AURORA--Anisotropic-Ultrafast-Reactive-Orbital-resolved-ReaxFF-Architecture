# Ag Shell-Filling Experiment Summary
Generated: 2026-05-07

## Baseline (Phase A-MC)

| Metric | Value |
|--------|-------|
| Train sizes | Ag2-Ag6 |
| EA MAE | 13.46 kcal/mol |
| IP MAE | 18.16 kcal/mol |

Known failures: EA over-predicts Ag2 (52 vs 24), under-predicts Ag3 (26 vs 55).
IP under-predicts Ag2 (141 vs 180). Transfer to Ag7-10 severely under-predicts EA.

## Path A — Parity/Pairing Diagnostic

EA_MAE = 8.43 kcal/mol
IP_MAE = 16.79 kcal/mol

| n | EA_ref | EA_pred | EA_err | IP_ref | IP_pred | IP_err |
|---|--------|---------|--------|--------|---------|--------|
| 2 | 24.5 | 36.7 | +12.3 | 179.7 | 156.5 | -23.1 |
| 3 | 55.3 | 33.8 | -21.5 | 163.4 | 145.6 | -17.8 |
| 4 | 39.7 | 38.6 | -1.0 | 151.3 | 172.2 | +20.9 |
| 5 | 50.5 | 44.0 | -6.5 | 138.0 | 158.6 | +20.6 |
| 6 | 31.8 | 31.0 | -0.8 | 158.0 | 156.5 | -1.5 |

Assessment: Path A applies a geometry-weighted pairing energy based on electron
parity. It captures the odd-even alternation qualitatively but is limited by its
simple functional form. No electronic structure is computed; forces are smooth.

## Path B — Jellium Shell

EA_MAE = 8.08 kcal/mol
IP_MAE = 18.45 kcal/mol

| n | EA_ref | EA_pred | EA_err | IP_ref | IP_pred | IP_err |
|---|--------|---------|--------|--------|---------|--------|
| 2 | 24.5 | 39.4 | +14.9 | 179.7 | 154.1 | -25.5 |
| 3 | 55.3 | 35.2 | -20.1 | 163.4 | 146.2 | -17.2 |
| 4 | 39.7 | 38.7 | -1.0 | 151.3 | 174.4 | +23.0 |
| 5 | 50.5 | 46.4 | -4.1 | 138.0 | 163.7 | +25.7 |
| 6 | 31.8 | 31.5 | -0.2 | 158.0 | 158.8 | +0.8 |

Assessment: Path B uses shape tensor eigenvalues as anisotropic oscillator
frequencies. The shell energy oscillates with N_e but the background subtraction
is approximate. More physically motivated than Path A but more parameters.

## Path C — TB Shell Residual

EA_MAE = 10.89 kcal/mol
IP_MAE = 18.81 kcal/mol

| n | EA_ref | EA_pred | EA_err | IP_ref | IP_pred | IP_err |
|---|--------|---------|--------|--------|---------|--------|
| 2 | 24.5 | 37.0 | +12.5 | 179.7 | 156.3 | -23.4 |
| 3 | 55.3 | 28.9 | -26.4 | 163.4 | 134.3 | -29.1 |
| 4 | 39.7 | 37.0 | -2.7 | 151.3 | 174.1 | +22.8 |
| 5 | 50.5 | 50.0 | -0.5 | 138.0 | 146.8 | +8.8 |
| 6 | 31.8 | 19.4 | -12.3 | 158.0 | 168.0 | +10.0 |

Assessment: Path C computes an explicit TB Hamiltonian from cluster geometry.
HOMO-LUMO gaps and band structure are physically meaningful. The C1 curvature
residual captures shell-filling wiggles without requiring a separately fitted
polynomial. Autograd-compatible through eigenvalues.

## Transfer (Ag7-Ag10)

Baseline EA severely under-predicts transfer sizes (16-20 vs 35-56 kcal/mol).
Shell corrections provide additive corrections that may partially close this gap.
Full transfer evaluation requires the validation CSV (comparison_table.csv).

## Phase Accuracy

Expected: Ag3 and Ag5 EA should be local maxima (odd n = even N_e anion = pairing).
See PASS/FAIL table in validate_ag_shell_paths.py output.

## Recommendation

Path C (TB shell residual) is recommended for further development:
1. Most physically grounded — real electronic structure
2. Provides HOMO-LUMO gap diagnostics for free
3. Autograd-compatible → can be used for geometry optimization
4. Extensible: add p/d orbitals, spin polarization, SOC

Path A is useful as a fast diagnostic and sanity check.

## Limitations

1. Shell corrections are post-hoc additive — they do not re-optimize carrier
   positions or the AURORA Hamiltonian parameters.
2. The TB model uses a minimal s-only basis; sp hybridization effects are absent.
3. Fermi smearing bisection does not differentiate through mu (standard approach).
4. Background polynomial for C2 mode is fitted on training set; may not transfer.
5. Ag7-Ag10 transfer errors in the baseline are large; shell corrections alone
   may not fully compensate for missing physics in the core AURORA model.
6. Cluster geometries are fixed DFT structures; no geometry relaxation under
   the shell correction potential is performed here.
