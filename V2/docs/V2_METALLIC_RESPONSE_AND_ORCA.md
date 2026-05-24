# V2 Metallic Response and Charged-Basin ORCA Data

Date: 2026-05-24

## Why This Stage Exists

The Ag2-22 targets in `data/ag_clusters_dft.py` are adiabatic EA/IP targets:
each charge state has its own optimized geometry. This means electronic
residuals alone are an incomplete fix if AURORA does not learn the charged
nuclear basins.

This stage therefore has two tracks:

1. A final electronic-control layer with no explicit size correction:
   `AuroraTBMetallicResponse`.
2. A focused ORCA charged-basin force-data generator.

## Metallic-Response v2

Added:

- `src/aurora_tb_metallic_response.py`
- `training/train_v2_tb_metallic_response_trial.py`
- `tests/test_aurora_tb_metallic_response.py`

The module uses TB and geometric features:

- `gap_eV`
- `DOS_proxy`
- `frontier_ipr`
- radius of gyration
- covariance eigenvalue shape proxies
- capacitance-like inverse extents

It intentionally avoids explicit `N`, `NAg`, or hard size labels.

`AuroraNet` now owns this channel as:

```python
model.tb_metallic_response
enable_tb_metallic_response=False
```

The channel is zero-initialized and frozen by default.

## Ag2-22 Electronic-Control Results

All runs use frozen AURORA backbone energies and train only linear residual
weights.

| Model | EA MAE Ag2-6 | IP MAE Ag2-6 | EA MAE Ag7-22 | IP MAE Ag7-22 | EA MAE Ag2-22 | IP MAE Ag2-22 |
|---|---:|---:|---:|---:|---:|---:|
| TB shell only | 16.191 | 19.226 | 15.886 | 26.540 | 15.959 | 24.799 |
| old shell+charging | 18.599 | 19.387 | 16.333 | 25.854 | 16.872 | 24.314 |
| metallic only | 19.988 | 15.765 | 17.096 | 26.689 | 17.784 | 24.088 |
| shell+metallic v2 | 12.947 | 17.678 | 13.935 | 24.855 | 13.700 | 23.146 |

Interpretation:

- `AuroraTBMetallicResponse` is the best electronic-only correction so far.
- The combined shell+metallic layer improves both EA and IP relative to shell
  only.
- Ag7-22 IP remains high at 24.855 kcal/mol. This supports the hypothesis that
  the remaining error is not just electronic softness; AURORA likely needs
  charged-basin force/geometry information.

## ORCA Generator

Added:

- `data/orca/generate_ag_charged_basin.py`

Default level for generated jobs:

```text
UKS wB97X-D3 def2-SVP def2-ECP RIJCOSX def2/J TightSCF
```

The generator supports `--basis def2-TZVP` for production-quality jobs, but
`def2-SVP` is the practical first pass on a local workstation.

For each requested `(n, charge)` state it writes:

- `opt`: optimization from the McKee/Samokhvalov optimized geometry;
- `thermal_*`: random thermal-kick single-point gradients;
- `interp_from_neutral_*`: charged-state gradients along neutral-to-charged
  geometry interpolation.

The generated runner uses:

```bash
./run_pending.sh
```

It reruns only jobs whose `job.out` is absent or does not contain normal ORCA
termination.

## ORCA Local Validation

ORCA executable found:

```text
/Users/yeatanir/PhD/Orca/orca_6_1_1_macosx_arm64_openmpi411/orca
```

Important local issue:

- ORCA/OpenMPI cannot run inside the normal sandbox because MPI local socket
  binding is blocked.
- ORCA jobs must run with elevated local execution permission.

Validated debug set:

```bash
python data/orca/generate_ag_charged_basin.py \
  --root data/orca/ag_charged_basin_debug \
  --n-min 2 --n-max 2 \
  --n-thermal 1 --n-interp 1 \
  --basis def2-SVP \
  --nprocs 4 --maxcore 3000

cd data/orca/ag_charged_basin_debug
./run_pending.sh
```

Result:

- 8 ORCA jobs generated.
- 8 ORCA jobs terminated normally.
- 8 `.engrad` files produced.
- All 8 jobs parse with `training/orca_parsers.py`.

Production input set generated:

```bash
python data/orca/generate_ag_charged_basin.py \
  --root data/orca/ag_charged_basin_wb97xd3_svp_ag2_6 \
  --n-min 2 --n-max 6 \
  --n-thermal 3 --n-interp 3 \
  --basis def2-SVP \
  --nprocs 8 --maxcore 4000
```

Result:

- 90 ORCA input jobs written under
  `data/orca/ag_charged_basin_wb97xd3_svp_ag2_6`.

## Next Gate

Run the 90-job Ag2-6 ORCA set only after confirming the machine can be occupied
for the batch. Once gradients are available:

1. Parse `.engrad` files into a force/energy dataset.
2. Add a charged-basin RMSD diagnostic.
3. Train a small charged-state force/geometry objective before unfreezing broad
   host parameters.

