# AURORA V2

Repository layout:

- `src/`: implementation code
- `docs/`: implementation spec and full README
- `data/orca/`: ORCA calculation inputs/outputs
- `training/trainset/`: prepared training examples
- `results/`: generated trajectories, logs, checkpoints, plots, and reports

Start with [docs/README.md](docs/README.md).

Au/Ag DFT training workflow:

- Plan: [docs/AURORA_AuAg_DFT_Training_Plan.md](docs/AURORA_AuAg_DFT_Training_Plan.md)
- ORCA input generator: `data/orca/generate_orca_auag_clusters.py`
- ORCA parser/trainset builder: `training/build_trainset_from_orca.py`
- Trainer: `training/train_aurora_clusters.py`
