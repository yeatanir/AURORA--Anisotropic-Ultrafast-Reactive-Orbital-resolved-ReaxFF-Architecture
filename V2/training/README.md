# Training

This folder is for dataset parsers, trainer scripts, training configs, and prepared trainsets.

- `trainset/`: serialized or indexed training examples derived from ORCA outputs.

Build a trainset from completed ORCA jobs:

```bash
python training/build_trainset_from_orca.py \
  --orca-root data/orca/orca_auag_dataset \
  --out training/trainset/auag_orca_trainset.pt
```

Run the first phase-2 carrier fit smoke pass:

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

Phase meaning:

- `1`: host-only neutral fit.
- `2`: carrier subsystem fit with host frozen.
- `3`: correlation/polarization refinement.
- `4`: limited joint refinement.
