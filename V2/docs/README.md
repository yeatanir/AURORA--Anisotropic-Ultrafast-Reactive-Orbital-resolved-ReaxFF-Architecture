# AURORA V2

AURORA is a PyTorch implementation scaffold for an explicit-carrier reactive force-field model. It combines a ReaxFF-lite host lattice with eFF/e-ReaxFF-style explicit electronic carriers, shielded Coulomb interactions, anisotropic signed-overlap corrections, and soft carrier constraints.

This code is not DFT. It is a force-field-level model intended to keep ReaxFF-style bonded topology while adding explicit semiclassical electronic degrees of freedom for mobile, redox, injected, plasmonic, or otherwise missing electronic manifolds.

## Current Status

This repository contains a first working implementation pass:

- ReaxFF-lite host lattice with bond, lone-pair, over/undercoordination, angle, torsion, vdW, and diagnostic output.
- Explicit carrier initialization policies.
- Shielded Coulomb terms for nucleus-nucleus, nucleus-carrier, and carrier-carrier interactions.
- Electron-nucleus core wall to prevent carrier collapse.
- Anisotropic signed-overlap terms for exchange, correlation, signed bonding, and short-range Ne corrections.
- Continuous carrier ownership weights and effective atomic charge observables.
- Soft constraints for carrier widths, shape coefficients, and localization.
- `mobile=False` carrier locks and `lmax` masks for forbidden p/d shape channels.
- Extended-Lagrangian and relaxed-electron propagation modes.
- BGF input/output, extended XYZ trajectory output, and CSV energy logging.
- Smoke tests for finite energies, finite forces, invariance, neutrality, ownership normalization, BGF round trip, and short stability.

Important limitation: the host parameters are conservative active fallbacks. Lone-pair, over/undercoordination, and vdW stabilizers are no longer silent zeros, and valence shifts enter the over/undercoordination channel, but this is still not a substitute for loading calibrated ReaxFF parameter files for production chemistry.

## Map

If you are opening this directory for the first time, start here:

```text
V2/
├── README.md
│   Short landing page that points to this full README.
├── docs/
│   Design notes, implementation specs, and training plans.
├── src/
│   AURORA implementation code and the MD/smoke-test runner.
├── data/
│   Input/reference data area. ORCA calculation trees live in data/orca/.
├── training/
│   ORCA parsers, trainset builders, trainer scripts, and prepared trainsets.
└── results/
    Generated trajectories, logs, checkpoints, reports, and plots.
```

Main entry points:

| Task | Start here |
|---|---|
| Understand the current implementation | `docs/README.md` and `docs/AURORA_Codex_Implementation_Spec.md` |
| Understand the Au/Ag DFT training campaign | `docs/AURORA_AuAg_DFT_Training_Plan.md` |
| Run smoke tests or MD | `src/run_aurora_md.py` |
| Inspect the total AURORA energy model | `src/aurora_net.py` |
| Inspect carrier policy/state | `src/aurora_active_space.py` |
| Inspect Coulomb/overlap terms | `src/aurora_coulomb.py`, `src/aurora_overlap.py` |
| Generate ORCA jobs | `data/orca/generate_orca_auag_clusters.py` |
| Parse ORCA outputs into a trainset | `training/build_trainset_from_orca.py` |
| Train on parsed Au/Ag data | `training/train_aurora_clusters.py` |

Typical workflows:

```text
Smoke test:
  src/run_aurora_md.py

MD from BGF:
  src/run_aurora_md.py -> results/

Au/Ag DFT data:
  data/orca/generate_orca_auag_clusters.py -> ORCA -> training/build_trainset_from_orca.py

Au/Ag training:
  training/train_aurora_clusters.py -> results/auag_training/
```

## Requirements

- Python 3.10+
- PyTorch
- NumPy

On Apple Silicon, install a PyTorch build with MPS support. The code selects Metal/MPS automatically when available:

```bash
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

If this prints `True`, `--device auto` will use `mps`. Otherwise it falls back to CPU. You can force CPU with `--device cpu`.

## Quick Start

Run the built-in smoke suite:

```bash
python src/run_aurora_md.py --smoke-test
```

Force CPU:

```bash
python src/run_aurora_md.py --smoke-test --device cpu
```

Run an MD job from a BGF file:

```bash
python src/run_aurora_md.py \
  --bgf input.bgf \
  --steps 1000 \
  --dt 0.1 \
  --mode extended \
  --carrier-mode auto-mobile \
  --traj results/traj.xyz \
  --log results/energies.csv \
  --out-bgf results/final.bgf \
  --strict-neutrality \
  --fail-on-nan
```

Use relaxed-electron propagation:

```bash
python src/run_aurora_md.py \
  --bgf input.bgf \
  --steps 500 \
  --dt 0.1 \
  --mode relaxed \
  --carrier-mode auto-mobile
```

Use FIRE or L-BFGS minimization paths:

```bash
python src/run_aurora_md.py --bgf input.bgf --mode fire --steps 200 --dt 0.05
python src/run_aurora_md.py --bgf input.bgf --minimize lbfgs --minimize-steps 50 --steps 100
```

Use a thermostat:

```bash
python src/run_aurora_md.py \
  --bgf input.bgf \
  --steps 1000 \
  --thermostat langevin \
  --temperature 300 \
  --thermostat-tau 100
```

Verify the Metal/MPS path on Apple Silicon:

```bash
python src/run_aurora_md.py --verify-mps
```

If PyTorch reports MPS unavailable, this command exits with a clear skip message.

## Carrier Model

AURORA carriers are not automatically valence electrons. The default rule is:

```text
N_carrier = N_mobile/polarizable/redox/plasmonic + N_excess - N_holes
```

By default, ordinary covalent framework atoms such as `H`, `C`, `Si`, `O`, `N`, and `F` receive no explicit carriers because the ReaxFF host already models their ordinary bonded valence chemistry.

Supported carrier modes:

- `auto-mobile`: default. Adds explicit mobile carriers where the policy defines them, for example one conduction carrier per `Au`, `Ag`, or metallic `Li`.
- `metal-explicit`: explicit-manifold mode for `Au`/`Ag`, with compact d-manifold carriers plus a diffuse conduction carrier. This mode prints a warning because host metallic bonding may need reparameterization.
- `custom-json`: read carrier definitions and effective Coulomb core charges from a JSON file.
- `full-valence-debug`: creates valence-like carriers for debugging only. Do not use as the default physical model.

Charge neutrality is enforced by policy:

- `--strict-neutrality` fails if the explicit carrier subsystem is not neutral.
- `--allow-net-charge` is required for intentional charged simulations.

Carrier motion and shape rules:

- `mobile=False` carriers are projected back to their initialized center, width, and shape variables during propagation and relaxation.
- `lmax=0` carriers cannot develop p-like `c1` components.
- `lmax=1` carriers cannot develop d-like `C2` components.
- Forbidden angular components are masked in the energy path and penalized in the constraint energy.

## Custom Carrier Config

Example `data/carriers.json`:

```json
{
  "Z_coul": {
    "Au": 1.0,
    "C": 0.0,
    "O": 0.0,
    "H": 0.0
  },
  "carriers": [
    {
      "owner_atom": 0,
      "name": "conduction",
      "charge": -1.0,
      "s0": 2.2,
      "lmax": 1,
      "loc": 0.02,
      "mobile": true,
      "jitter": 0.15
    },
    {
      "owner_atom": -1,
      "name": "injected_electron",
      "charge": -1.0,
      "s0": 2.5,
      "lmax": 1,
      "loc": 0.0,
      "mobile": true,
      "x0": [0.0, 0.0, 5.0]
    }
  ]
}
```

Run with:

```bash
python src/run_aurora_md.py \
  --bgf input.bgf \
  --carrier-mode custom-json \
  --carrier-config data/carriers.json \
  --allow-net-charge
```

## Energy Model

The total energy is assembled as:

```text
E_total =
    E_host
  + E_coul
  + E_exchange
  + E_corr
  + E_signed_bonding
  + E_aniso_ne
  + E_valence_corr
  + E_constraints
```

The model reports a breakdown with:

- `E_host`
- `E_coul`
- `E_NN`
- `E_Ne`
- `E_ee`
- `E_wall_Ne`
- `E_exchange`
- `E_corr`
- `E_signed_bonding`
- `E_aniso_ne`
- `E_valence_corr`
- `E_constraints`
- `E_forbidden_l`
- `E_mobile_lock`
- `E_total`

Units:

- Distance: Angstrom
- Energy: kcal/mol
- Charge: elementary charge units
- Mass: amu
- Time: fs

## Outputs

The runner writes to the paths you pass on the CLI. The examples in this README use:

- `results/traj.xyz`: extended XYZ trajectory containing nuclei and explicit carriers as element `X`.
- `results/energies.csv`: per-step energy breakdown.
- `results/final.bgf`: final nuclear geometry with carrier-derived effective atomic charges.

Effective atomic charges are analysis observables computed from continuous carrier ownership weights:

```text
Q_eff[I] = Z_coul[I] + sum_alpha q[alpha] * w[I, alpha]
```

They are not EEM or ACKS2 variables.

## File Layout

```text
src/                     AURORA implementation code
docs/                    README and implementation spec
data/orca/               ORCA input/output trees
training/trainset/       prepared training examples
results/                 trajectories, logs, checkpoints, plots, reports
```

## Development Checks

Compile all modules:

```bash
python -m py_compile \
  src/aurora_active_space.py \
  src/aurora_coulomb.py \
  src/aurora_overlap.py \
  src/aurora_constraints.py \
  src/aurora_valence.py \
  src/aurora_net.py \
  src/aurora_dynamics.py \
  src/aurora_reaxff_lite.py \
  src/aurora_host_lattice.py \
  src/aurora_io.py \
  src/run_aurora_md.py
```

Run smoke tests:

```bash
python src/run_aurora_md.py --smoke-test
```

## Au/Ag Training Workflow

The Au/Ag training scaffold follows [AURORA_AuAg_DFT_Training_Plan.md](AURORA_AuAg_DFT_Training_Plan.md). It does not run DFT by itself; it generates ORCA inputs, parses completed ORCA outputs, then trains AURORA against the parsed energies and forces.

Generate ORCA inputs:

```bash
python data/orca/generate_orca_auag_clusters.py \
  --root data/orca/orca_auag_dataset \
  --n-min 2 \
  --n-max 8 \
  --n-distortions 20
```

After ORCA jobs finish, parse `.engrad` outputs into a trainset:

```bash
python training/build_trainset_from_orca.py \
  --orca-root data/orca/orca_auag_dataset \
  --out training/trainset/auag_orca_trainset.pt
```

Start training:

```bash
python training/train_aurora_clusters.py \
  --dataset training/trainset/auag_orca_trainset.pt \
  --phase 2 \
  --epochs 10 \
  --relax-steps 20 \
  --checkpoint results/auag_training/checkpoint.pt \
  --log results/auag_training/train_log.csv \
  --fail-on-collapse
```

The detailed campaign plan is in [AURORA_AuAg_DFT_Training_Plan.md](AURORA_AuAg_DFT_Training_Plan.md).

Training scripts:

```text
data/orca/generate_orca_auag_clusters.py   writes ORCA job.inp trees
data/orca/submit_orca_jobs.sh              simple local ORCA submission helper
training/orca_parsers.py                   section-aware ORCA .engrad and geometry parsers
training/build_trainset_from_orca.py       converts ORCA outputs to .pt trainsets
training/aurora_parameter_groups.py        phase-aware train/freeze parameter groups
training/train_aurora_clusters.py          AURORA Au/Ag trainer
```

Training phases currently exposed by `training/train_aurora_clusters.py`:

- `--phase 1`: neutral host-focused fit.
- `--phase 2`: carrier subsystem fit with host frozen.
- `--phase 3`: correlation/polarization refinement.
- `--phase 4`: limited joint refinement.

The trainer relaxes carrier latent variables per geometry before the supervised update, then trains only the phase-selected global force-field parameters. It logs carrier-collapse diagnostics such as `min_r_Ne`, carrier widths, shape norms, ownership entropy, and energy components.

Run a small parser/trainer smoke workflow after you have ORCA `.engrad` files:

```bash
python training/build_trainset_from_orca.py \
  --orca-root data/orca/orca_auag_debug \
  --out training/trainset/auag_debug.pt

python training/train_aurora_clusters.py \
  --dataset training/trainset/auag_debug.pt \
  --phase 2 \
  --epochs 1 \
  --max-items 4 \
  --relax-steps 2 \
  --checkpoint results/auag_training/debug_checkpoint.pt \
  --log results/auag_training/debug_train_log.csv \
  --fail-on-collapse
```

Expected checks:

- finite total energy
- finite gradients for nuclei and carrier variables
- translation invariance
- rotation invariance
- charge neutrality
- ownership normalization
- finite Ne wall/no-collapse observable
- BGF round trip
- short stability run

## Guardrails

- Do not use EEM or ACKS2 in the default AURORA energy.
- Do not use full atomic numbers as `Z_coul` unless the selected carrier mode explicitly defines matching carriers.
- Do not assign full valence carriers to ordinary covalent atoms by default.
- Do not run a net-charged explicit-carrier subsystem without `--allow-net-charge`.
- Do not treat `Q_eff` as a solved partial-charge model.
- Do not modify raw ReaxFF bond orders using carrier populations.
- Do not interpret this scaffold as a validated production force field until parameters and tests are calibrated for the target chemistry.

## Open Physics Work

The following items are intentionally not presented as complete:

- Replace active fallback ReaxFF-lite parameters with calibrated parameter-file loading for target chemistries.
- Validate the valence-correction coupling against target redox/polaron systems.
- Calibrate AURORA overlap, wall, and constraint parameters against target systems.
- Run the full smoke suite on an Apple Silicon environment where `torch.backends.mps.is_available()` is `True`.
