# V2_TB_Shell Trial

Status: experimental, disabled by default.

## Motivation

The spline trial improved smooth EA/IP residuals but did not solve the Ag2/Ag3
opposite-sign error. That failure is consistent with the project notes: Ag
cluster EA/IP residuals contain discrete shell-filling, parity, and magic-number
effects. A smooth classical pair kernel cannot know which molecular orbital is
occupied when an electron is added or removed.

The next trial therefore adds a cheap molecular-orbital layer:

```text
AURORA total = AURORA classical backbone + differentiable tight-binding shell term
```

This is intended as a classical/semiempirical MO correction, not a full xTB
replacement.

## First Model

Use one Ag 5s-like orbital per atom:

```text
H_ii = eps_s + lambda_env * sum_j exp[-eta (r_ij-r_ref)] f_cut(r_ij)
H_ij = t0 * exp[-beta (r_ij-r_ref)] f_cut(r_ij)
```

Then diagonalize `H`, fill `N_e = N_Ag - charge` electrons with spin degeneracy
2, and derive shell features:

- TB band energy
- HOMO-LUMO gap
- even/odd electron count parity
- charge
- charge-parity interactions
- size-parity interactions

The source-level module starts with a C4+ style charge-aware linear shell energy.

## Guardrails

- Disabled by default in `AuroraNet`.
- Zero-initialized linear weights, so default energy is unchanged.
- TB spectrum parameters start fixed; first trial trains only shell weights.
- Existing AURORA checkpoints remain valid.
- This is for Ag shell-filling first. General Au/Ag or mixed-element support
  should come after the Ag-only behavior is validated.

## Expected Benefit

Unlike splines, the TB shell can distinguish:

- Ag3 anion: `NAg=3`, `q=-1`, `Ne=4`
- Ag4 neutral: `NAg=4`, `q=0`, `Ne=4`

Both have the same electron parity, but different charge and cluster size.
That distinction was necessary in the shell-filling experiments to fix Ag2-6
EA ordering and improve IP.

## First Frozen-Backbone Run

Command:

```bash
python training/train_v2_tb_shell_trial.py --epochs 1000 --device cpu --lr 0.05 --l2 0.0001
```

Frozen checkpoint: `results/ag_phaseA_multicluster.pt`

Output: `runs/v2_tb_shell_trial/`

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-6 | 13.462 | 3.492 |
| IP MAE Ag2-6 | 18.139 | 3.755 |

Interpretation:

- This is a much stronger correction than the Ne spline trial.
- The Ag2/Ag3 opposite-sign EA problem is largely resolved:
  Ag2 EA error goes `+27.57 -> -1.77`; Ag3 goes `-28.86 -> -5.44`.
- IP improves strongly as well, though Ag4/Ag6 retain moderate residuals.
- This supports the diagnosis that the core missing physics is electron filling,
  not just smoother radial carrier interactions.

## Broader Stress Tests

Ag2-10:

```bash
python training/train_v2_tb_shell_trial.py --n-min 2 --n-max 10 --epochs 1500 --device cpu --lr 0.03 --l2 0.0001 --out-dir runs/v2_tb_shell_trial_ag2_10
```

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-10 | 23.350 | 14.087 |
| IP MAE Ag2-10 | 23.653 | 13.144 |

Ag2-22:

```bash
python training/train_v2_tb_shell_trial.py --n-min 2 --n-max 22 --epochs 2000 --device cpu --lr 0.02 --l2 0.0001 --out-dir runs/v2_tb_shell_trial_ag2_22
```

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-22 | 31.201 | 15.959 |
| IP MAE Ag2-22 | 26.578 | 24.799 |

Interpretation:

- The TB shell strongly fixes the Ag2-6 electron-filling problem.
- It still improves Ag2-10, but a single simple C4+ feature set has to
  compromise between small-cluster parity and larger-cluster transfer behavior.
- On Ag2-22, EA improves substantially but IP barely improves. Larger clusters
  retain systematic backbone/charging errors that this first shell-only layer
  cannot absorb.
- The likely next architecture is additive: AURORA backbone + TB shell filling
  + separate smooth charging/backbone correction for larger clusters.

## Next Step: TB-Derived Charging, Not Size Correction

Do not add a blunt `f(N)` or hard size correction as the next physical layer.
That would be brittle for the long-term target of large and 2D metals.

Use a geometry/TB-derived metallic charging correction instead:

```text
AURORA backbone
+ TB/MO shell filling correction
+ TB-derived metallic charging correction
```

The charging layer should depend on charge, spectrum softness, and geometric
extent rather than cluster size:

```text
features:
  q
  q^2
  q * E_band
  q * gap
  q^2 * gap
  q^2 / DOS_proxy
  q^2 / extent_proxy
```

This is closer to metallic capacitance/charging softness and has a plausible
path to 2D metals, where explicit cluster size is the wrong variable.

## First TB-Charging Tests

Implemented `AuroraTBCharging` with no explicit size feature and compared
charging-only vs shell+charging on Ag2-22.

Charging-only:

```bash
python training/train_v2_tb_combined_trial.py --mode charging --n-min 2 --n-max 22 --epochs 1500 --device cpu --lr 0.01 --l2 0.0001 --out-dir runs/v2_tb_charging_trial_ag2_22
```

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-22 | 31.201 | 18.373 |
| IP MAE Ag2-22 | 26.578 | 26.490 |

Combined shell+charging:

```bash
python training/train_v2_tb_combined_trial.py --mode combined --n-min 2 --n-max 22 --epochs 1500 --device cpu --lr 0.01 --l2 0.0001 --out-dir runs/v2_tb_combined_trial_ag2_22
```

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-22 | 31.201 | 16.872 |
| IP MAE Ag2-22 | 26.578 | 24.314 |

Interpretation:

- TB-derived charging helps EA but barely fixes IP.
- Combined shell+charging is better than charging-only, but not better than the
  shell-only Ag2-22 run in normalized loss.
- Current charging features are a useful scaffold, but need better physical
  features or training protocol before promotion.
