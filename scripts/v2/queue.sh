#!/usr/bin/env bash
# Run GPU jobs one after another on one card, yielding to anyone else.
#
#   scripts/v2/queue.sh GPU-<uuid> jobs.txt state_dir
#
# jobs.txt has one shell command per line (blank lines and # comments are
# skipped). Each job runs under atlas_rl.train.guard. A job that finished is
# recorded in state_dir/done and skipped on restart. If the card is busy
# (guard exit 3) or the guard yielded it (exit 75), the queue waits 10 minutes
# and retries the same job; any other failure is logged and the queue moves on.
set -uo pipefail
GPU="$1"; JOBS="$2"; STATE="$3"
PY="${PYTHON:-python}"
mkdir -p "$STATE"
touch "$STATE/done"
while IFS= read -r job || [ -n "$job" ]; do
  [[ -z "${job// }" || "$job" == \#* ]] && continue
  key=$(printf '%s' "$job" | sha1sum | cut -c1-12)
  grep -q "^$key " "$STATE/done" && continue
  while true; do
    echo "$(date -u +%FT%TZ) start $key $job" >> "$STATE/queue.log"
    "$PY" -m atlas_rl.train.guard --gpu "$GPU" --log "$STATE/guard.log" -- bash -c "$job" \
      >> "$STATE/job_$key.log" 2>&1
    rc=$?
    echo "$(date -u +%FT%TZ) end $key rc=$rc" >> "$STATE/queue.log"
    if [[ $rc -eq 3 || $rc -eq 75 ]]; then
      sleep 600
      continue
    fi
    if [[ $rc -eq 0 ]]; then
      echo "$key $job" >> "$STATE/done"
    else
      echo "$key FAILED rc=$rc $job" >> "$STATE/failed"
    fi
    break
  done
done < "$JOBS"
echo "$(date -u +%FT%TZ) queue finished" >> "$STATE/queue.log"
