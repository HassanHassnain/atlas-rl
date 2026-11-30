#!/usr/bin/env bash
# Run a command only once a training run has finished.
#
#   scripts/v2/after.sh runs/g7/<run> python -m atlas_rl.experiments.blind_eval --run runs/g7/<run> ...
#
# Exits 3 while <run>/final does not exist yet. The queue treats 3 like a busy
# card: it releases the job and tries again later, so evaluation jobs can sit
# in the job list behind the training runs they depend on.
set -euo pipefail
RUN="$1"; shift
[[ -d "$RUN/final" ]] || { echo "waiting for $RUN/final"; exit 3; }
exec "$@"
