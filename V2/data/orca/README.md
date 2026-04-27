# ORCA Data

Place ORCA cluster calculation inputs and outputs here.

Generate initial Au/Ag cluster inputs:

```bash
python data/orca/generate_orca_auag_clusters.py \
  --root data/orca/orca_auag_dataset \
  --n-min 2 \
  --n-max 8 \
  --n-distortions 20
```

For a tiny debug set:

```bash
python data/orca/generate_orca_auag_clusters.py \
  --root data/orca/orca_auag_debug \
  --minimal-debug-set \
  --n-distortions 2
```

Run ORCA jobs manually or via:

```bash
ORCA=/path/to/orca data/orca/submit_orca_jobs.sh data/orca/orca_auag_dataset
```

The next generator should write folders such as:

```text
Au2_neutral_opt/
Au2_neutral_dist00/
Au2_anion_opt/
Au2_anion_dist00/
```
