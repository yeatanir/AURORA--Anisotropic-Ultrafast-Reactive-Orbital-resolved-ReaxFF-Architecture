# Phase M — Residual-Composition Model for Ag₂–Ag₁₀

> **This is a calibrated residual model, not yet a general force field.**
> Each correction layer targets a specific, identified failure mode.
> The layers are kept separate so each can be validated and replaced independently.

## Architecture

```
EA_total(N) = EA_AURORA(N)
           + EA_C4plus_shift(N)    ← Layer 1: frozen Phase J (Ag2-6 only)
           + EA_boundary(N)        ← Layer 2: +35.71 for N>6, else 0
           + ΔEA_magic(N)          ← Layer 3: Ne=8 Gaussian (fitted)

IP_total(N) = IP_AURORA(N)
           + IP_C4plus_shift(N)    ← Layer 1: frozen Phase J (Ag2-6 only)
           + ΔIP_magic(N)          ← Layer 3: same A8/sigma8
```

Boundary correction is EA/anion-specific only.  IP for Ag7-10 is reported
but NOT corrected by the boundary term (IP residuals are irregular and not
explained by this model class).

## What each layer corrects

### Layer 1 — Frozen C4+ (Phase J)

Corrects the **even/odd Ne parity oscillation** in Ag₂–Ag₆:
- Ag₃, Ag₅ (odd Ne neutral) → anomalously high EA due to Pauli spin-pairing.
- Ag₂, Ag₄, Ag₆ (even Ne neutral) → lower EA.
- Residual range after AURORA: 56 kcal/mol swing from Ag₂ (−27.6) to Ag₃ (+28.9).
- C4+ (11-feature linear TB shell model) reduces this to EA MAE ≈ 1.85 kcal/mol.
- **Frozen**: do not retrain while adding transfer corrections.

### Layer 2 — Boundary correction for N > 6

Corrects the **AURORA training-domain extrapolation failure** for large clusters:
- AURORA was trained on Ag₂–Ag₆; its C4+ features extrapolate with the wrong
  baseline at N = 7–10, producing a systematic under-prediction of EA.
- Mean residual over Ag₇–Ag₁₀: **+35.71 kcal/mol** (EA only).
- This is an **empirical, not physical** correction.
- Phase L showed that no smooth mu(Rg) = mu₀ + mu₁/Rg function can replace
  this threshold: any function providing +35 at Ag₇ (Rg ≈ 2.3 Å) must provide
  ≥ +35 at Ag₂ (Rg ≈ 1.27 Å), catastrophically over-correcting the training domain.

### Layer 3 — Ne=8 MagicNe8 correction

Corrects the **Ag₇/Ag₈ EA asymmetry** via the M=8 jellium closed-shell effect:
- After the flat +35.71 boundary correction, Ag₇–Ag₁₀ EA residuals are:
  Ag₇=+2.95, Ag₈=−13.57, Ag₉=+5.82, Ag₁₀=+4.80 kcal/mol.
- The asymmetry Ag₇ (high) vs Ag₈ (low) is correctly explained by Ne=8:
  - Ag₇ anion Ne=8 (magic) → ΔEA_magic > 0 (raises EA).
  - Ag₈ neutral Ne=8 (magic) → ΔEA_magic < 0 (lowers EA).
- The symmetric Gaussian gives equal and opposite corrections for Ag₇ and Ag₈
  (best-case MAE floor for Ag₇/Ag₈ ≈ 5 kcal/mol from the 16.5 kcal/mol split).

## Fitted parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| A8        | 2.944 kcal/mol | Ne=8 stabilisation amplitude |
| sigma8    | 0.237 e     | Ne=8 shell width (electrons) |

## Performance summary

| Model | EA MAE Ag2-6 | EA MAE Ag7-10 |
|-------|-------------|--------------|
| AURORA baseline      | 13.46  | 35.71  |
| Phase J C4+          | 1.85   | 35.71  |
| Phase K threshold    | 1.84   | 6.79   |
| Phase M (this)       | 1.85   | 5.31   |

## Per-cluster results

| N | EA_ref | EA_total | EA_err | IP_ref | IP_total | IP_err | Ne=8 in |
|---|--------|----------|--------|--------|----------|--------|---------|
| 2 | 24.46 | 24.47 | +0.01 | 179.65 | 179.65 | +0.00 | — |
| 3 | 55.34 | 46.09 | -9.25 | 163.38 | 163.38 | -0.00 | — |
| 4 | 39.65 | 39.65 | -0.00 | 151.35 | 166.04 | +14.70 | — |
| 5 | 50.51 | 50.51 | +0.00 | 138.01 | 138.01 | +0.00 | — |
| 6 | 31.79 | 31.79 | -0.00 | 158.04 | 152.53 | -5.51 | — |
| 7 | 50.92 | 50.91 | -0.00 | 136.08 | 188.76 | +52.68 | anion |
| 8 | 35.64 | 46.27 | +10.62 | 149.64 | 129.79 | -19.85 | neutral |
| 9 | 56.22 | 50.40 | -5.82 | 121.87 | 151.98 | +30.11 | cation |
| 10 | 54.04 | 49.24 | -4.80 | 128.26 | 114.61 | -13.65 | — |

## Known limitations

1. **Ag₃ EA underpredicted by ~9 kcal/mol** (same as Phase J): the Ne=8 Gaussian
   has negligible effect at Ne=3/4 and cannot fix the residual Phase J C4+ error.

2. **IP for Ag₇–Ag₁₀ not corrected by boundary**: the IP residuals are highly
   irregular (Ag₇: −52.7, Ag₈: +22.8, Ag₉: −33.1, Ag₁₀: +13.7 kcal/mol) and
   do not follow any systematic size trend from this model class.

3. **Boundary correction is an empirical threshold**: replacing it with a physical
   model requires either DFT training data at N=7–10 or a fundamentally different
   AURORA backbone that does not have this training-domain step function.

4. **MagicNe8 floor at ~5 kcal/mol MAE for Ag7-10 EA**: the symmetric M=8
   Gaussian gives ΔEA(Ag7) = +Δ and ΔEA(Ag8) = −Δ. The residuals after
   boundary are +2.95 and −13.57, requiring Δ ≈ 8.26 from the compromise.
   This leaves ≈5 kcal/mol irreducible error per cluster.

## Honest label

Phase M is a **Phase K + Ne=8 magic refinement**, not a new physical architecture.
The three layers address three distinct failure modes of the AURORA baseline,
each with a different physical character. The model should be described as:

> A calibrated residual model for Ag₂–Ag₁₀ EA prediction that combines
> an empirical parity correction (C4+), an empirical training-boundary offset,
> and a physically motivated Ne=8 magic-number correction.
