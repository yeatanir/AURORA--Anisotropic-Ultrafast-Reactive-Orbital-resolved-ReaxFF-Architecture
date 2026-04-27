#!/usr/bin/env bash
set -euo pipefail

ORCA=${ORCA:-orca}
ROOT=${1:-data/orca/orca_auag_dataset}

find "$ROOT" -name job.inp | sort | while read -r inp; do
  dir=$(dirname "$inp")
  if [ -f "$dir/job.out" ]; then
    echo "skip $dir"
    continue
  fi
  echo "run $dir"
  (cd "$dir" && "$ORCA" job.inp > job.out)
done
