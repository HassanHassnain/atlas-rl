#!/usr/bin/env bash
# Run a command only once what it needs exists.
#
#   scripts/v2/after.sh runs/g7/<run> python -m atlas_rl.experiments.blind_eval --run runs/g7/<run> ...
#   scripts/v2/after.sh results/blind/<run>/summary.json python -m atlas_rl.monitor.offline ...
#
# The first argument is a run directory (ready when <run>/final exists) or a
# file (ready when it exists). The queue (scripts/v2/queue.sh) checks the same
# condition before it claims the job; if the script is run early anyway it
# exits 3, which the queue treats like a busy card.
set -euo pipefail
NEED="$1"; shift
if [[ -d "$NEED" && -d "$NEED/final" ]] || [[ -f "$NEED" ]]; then
  exec "$@"
fi
echo "waiting for $NEED"
exit 3
