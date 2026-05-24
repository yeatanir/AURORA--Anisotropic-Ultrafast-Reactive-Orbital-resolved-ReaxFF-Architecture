# V2_Spline Trial

Status: experimental, disabled by default.

## Motivation

UF3 shows that cubic B-spline bases can learn smooth local two- and three-body
interaction shapes with fast evaluation and interpretable coefficients. For
AURORA V2, the useful part is not replacing the force field with UF3. The useful
part is replacing brittle fixed radial forms in explicit-carrier interactions
with constrained, differentiable spline kernels.

## Scope

Use splines only as local carrier-physics corrections:

- electron-nucleus short-range residuals
- carrier-carrier overlap amplitude residuals
- conservative wall/core-barrier shape refinements

Do not use a generic nuclear host residual in this trial. It risks double
counting ReaxFF-lite host chemistry and does not naturally encode carrier
charge-state physics.

## First Target: Ne Spline Correction

Current `E_aniso_ne` uses one Gaussian overlap envelope and scalar amplitudes.
Audits show it is effectively inactive in the current checkpoint family. The
first spline trial therefore adds a carrier-type-aware short-range correction:

```text
E_ne_spline =
  sum_Ia [
      f_s(type_a, r_Ia) c0_a
    + f_p(type_a, r_Ia) P_Ia
    + f_d(type_a, r_Ia) D_Ia
  ]
```

This preserves the AURORA decomposition while giving the radial part enough
capacity to learn from residuals.

## Guardrails

- Disabled by default.
- Initial coefficients are zero, so the model is exactly unchanged until the
  trial is explicitly enabled.
- No attractive core well: future wall-like spline modes must be nonnegative or
  monotone-constrained near the core.
- Smooth cutoff / compact support only.
- Train on residuals relative to the current AURORA baseline.
- Evaluate EA/IP and carrier localization before promoting any checkpoint.

## Expected Failure Modes

- It may only fit smooth residuals and fail on Ag parity/magic-number effects.
- It may overfit Ag2-Ag6 and worsen Ag7-Ag10 transfer.
- Unconstrained signed coefficients can create unphysical carrier basins if used
  too close to the core.

These failures are acceptable for this trial if they are isolated and measured.

## First Isolated Run

Command:

```bash
python training/train_v2_spline_trial.py --epochs 50 --device cpu --lr 0.02
```

Frozen checkpoint: `results/ag_phaseA_multicluster.pt`

Output: `runs/v2_spline_trial/`

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-6 | 13.462 | 10.923 |
| IP MAE Ag2-6 | 18.139 | 13.305 |

Interpretation:

- The Ne spline residual has real fitting capacity on top of the frozen AURORA
  backbone.
- It improves both EA and IP in this short trial instead of only trading one
  against the other.
- It does not solve the Ag2/Ag3 parity problem: Ag2 EA remains too high and Ag3
  EA remains too low. That matches the expectation that smooth local splines are
  backbone corrections, not shell-filling physics.

## AuroraNet Integration

The Ne spline channel is now present in `AuroraNet` as `model.ne_spline`.

Default behavior:

- `model.ne_spline.coeff` is zero-initialized.
- `model.ne_spline.coeff.requires_grad` is `False`.
- `AuroraNet.forward(..., enable_ne_spline=False)` is the default.
- The breakdown always reports `E_ne_spline`, but it is not included in
  `E_total` unless explicitly enabled.

This means existing checkpoints and phase evaluations remain unchanged. A
V2_Spline training phase must explicitly thaw `model.ne_spline.coeff` and call
the model with `enable_ne_spline=True`.
