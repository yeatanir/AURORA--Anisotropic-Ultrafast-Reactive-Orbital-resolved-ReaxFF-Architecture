# Ag Shell-Filling Experiment

## Overview

This experiment tests three additive shell-correction approaches to improve
AURORA V2's predictions of Ag cluster electron affinity (EA) and ionization
potential (IP). The corrections are post-hoc and additive: they are computed
from cluster geometry and charge state, then added to the AURORA baseline
predictions.

All corrections operate on `positions` (shape `[N, 3]`, Angstrom) and
return energies in **kcal/mol**.

## Motivation

The Phase A-MC baseline (Ag2-Ag6 training) shows systematic errors:
- Ag3 EA: 26.45 predicted vs 55.34 reference (−28.89 kcal/mol error)
- Ag2 EA: 52.01 predicted vs 24.46 reference (+27.55 kcal/mol error)
- Transfer (Ag7-Ag10) EA: severely under-predicted (~16-20 vs 35-56 kcal/mol)

The even-odd alternation in EA is a signature of shell-filling: clusters with
even electron count are stabilised by electron pairing. AURORA's classical
carrier model does not capture this quantum effect.

## Hypothesis

Shell-filling corrections based on quantum numbers or tight-binding band
structure can partially explain the even-odd EA alternation without retraining
the core AURORA force field.

## Three Paths

### Path A — Parity/Pairing Diagnostic (`aurora_shell_parity.py`)

A simple empirical correction based on electron parity:

```
E_pair = -Delta0 * P_even(N_e) * f_small(N) * f_compact(z_bar) * g_cluster(R)
```

- `P_even`: 1 if N_e even, 0 if odd (Python int — not differentiable through N_e)
- `f_small = exp(-(N-2)/N_decay)`: decays for large clusters
- `f_compact = sigmoid(alpha*(z_bar - z0))`: modulated by coordination
- `g_cluster`: suppresses correction for bulk-like clusters

**Parameters**: `Delta0`, `N_decay`, `alpha`, `z0` (trainable)

**Pros**: Fast, interpretable, explicit parity rule
**Cons**: No electronic structure; P_even is discrete

### Path B — Jellium Shell (`aurora_shell_jellium.py`)

Models the cluster as an anisotropic harmonic oscillator. Frequencies are
derived from the shape tensor eigenvalues (principal radii). Electrons are
filled into 3D oscillator levels at T=0.

```
lambda_i = eigenvalues of S = R_c^T R_c / N
omega_i  ~ 1 / (principal radius)   [normalized to product = 1]
E_sp     = sum of occupied level energies
E_smooth = a_bg * N_e + b_bg * N_e^(4/3)  [fixed polynomial background]
E_shell  = w_shell * (E_sp - E_smooth) * g_cluster(R)
```

**Parameters**: `w_shell`, `Delta_pair`, `omega0` (trainable)

**Pros**: Differentiable through eigenvalues; shape-aware
**Cons**: Harmonic approximation; background requires calibration

### Path C — TB Shell Residual (`aurora_tb_shell.py`)

s-only orthogonal tight-binding. Builds an explicit Hamiltonian from
cluster geometry. Uses `torch.linalg.eigh` (autograd-compatible).

```
H_ii = eps_s + lambda_env * sum_{j!=i} exp[-eta*(r_ij-r_ref)] * f_cut
H_ij = t0 * exp[-beta*(r_ij-r_ref)] * f_cut       (i != j)
```

Shell residual modes:
- **C1**: `E_band(N_e) - 0.5*(E_band(N_e-1) + E_band(N_e+1))` (local curvature)
- **C2**: `E_band(N_e) - E_poly(N_e)` (polynomial background subtraction)

```
E_shell = w_tb * g_cluster(R) * E_shell_residual
```

**Parameters**: `w_tb` (trainable); TB params fixed

**Pros**: Real electronic structure; HOMO-LUMO gap diagnostics;
  autograd-compatible; extensible (add p/d orbitals, spin)
**Cons**: s-only basis; bisection for mu is not differentiable through mu

## Unit Conventions

- AURORA energies: **kcal/mol**
- TB parameters: **eV** (eps_s, t0, kT), **Angstrom** (distances)
- Conversion: `EV_TO_KCAL = 23.0605`
- DFT reference: Hartree → kcal/mol via `_HA2KCAL = 627.509472`

## EA/IP Correction Convention

```python
EA_corrected = baseline_EA + (E_shell(neutral) - E_shell(anion))
IP_corrected = baseline_IP + (E_shell(cation)  - E_shell(neutral))
```

## Reproducing Results

```bash
cd /path/to/V2

# Full pipeline (fit + validate + plot)
python experiments/ag_shell_filling/run_all_shell_paths.py --n-epochs 200

# Individual steps
python experiments/ag_shell_filling/fit_shell_residuals.py --n-epochs 200
python experiments/ag_shell_filling/validate_ag_shell_paths.py
python experiments/ag_shell_filling/plot_shell_diagnostics.py

# Tests
cd experiments/ag_shell_filling
python -m pytest tests/ -v
```

## File Layout

```
experiments/ag_shell_filling/
  AUDIT.md                   — answers to 10 audit questions
  aurora_shell_common.py     — shared utilities (standalone)
  aurora_shell_parity.py     — Path A
  aurora_shell_jellium.py    — Path B
  aurora_tb_shell.py         — Path C
  fit_shell_residuals.py     — fitting script
  validate_ag_shell_paths.py — evaluation on Ag2-Ag10
  plot_shell_diagnostics.py  — plot generation
  run_all_shell_paths.py     — full pipeline runner
  tests/                     — pytest test suite
  results/                   — JSON outputs, CSV, plots, summary
```

## References

- McKee & Samokhvalov, J. Phys. Chem. A 2017, 121, 7039-7053 (DFT data)
- Clemenger (1985): ellipsoidal shell model for metal clusters
- Frauendorf & Pashkevich (1996): deformed jellium model
