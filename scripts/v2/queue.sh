#!/usr/bin/env bash
# One GPU worker over a shared job list; run one worker per card.
#
#   scripts/v2/queue.sh GPU-<uuid> jobs.txt state_dir
#
# jobs.txt has one shell command per line (blank lines and # comments are
# skipped) and may be appended to while workers run. A worker claims a job by
# creating state_dir/claims/<key> (mkdir is atomic), runs it under
# atlas_rl.train.guard, and records it in state_dir/done or state_dir/failed.
# If the card is busy (guard exit 3) or the guard yielded it (exit 75), the
# claim is released so another card can take the job, and this worker waits
# 10 minutes. When nothing is left to claim the worker rescans every 10
# minutes. After each job the list is re-read from the top, so reordering or
# appending takes effect at the next job. Create state_dir/STOP to make
# workers exit after their current job.
set -uo pipefail
GPU="$1"; JOBS="$2"; STATE="$3"
PY="${PYTHON:-python}"
TAG="${GPU:0:12}"
mkdir -p "$STATE/claims"
touch "$STATE/done" "$STATE/failed"
log() { echo "$(date -u +%FT%TZ) [$TAG] $*" >> "$STATE/queue.log"; }

while [[ ! -e "$STATE/STOP" ]]; do
  ran=0
  while IFS= read -r job || [[ -n "$job" ]]; do
    [[ -z "${job// }" || "$job" == \#* ]] && continue
    [[ -e "$STATE/STOP" ]] && break
    key=$(printf '%s' "$job" | sha1sum | cut -c1-12)
    grep -q "^$key " "$STATE/done" "$STATE/failed" && continue
    mkdir "$STATE/claims/$key" 2>/dev/null || continue
    log "start $key $job"
    "$PY" -m atlas_rl.train.guard --gpu "$GPU" --log "$STATE/guard.log" -- bash -c "$job" \
      >> "$STATE/job_$key.log" 2>&1
    rc=$?
    log "end $key rc=$rc"
    if [[ $rc -eq 3 || $rc -eq 75 ]]; then
      rmdir "$STATE/claims/$key"
      ran=-1
      break
    fi
    if [[ $rc -eq 0 ]]; then
      echo "$key $job" >> "$STATE/done"
    else
      echo "$key rc=$rc $job" >> "$STATE/failed"
    fi
    rmdir "$STATE/claims/$key"
    ran=1
    break
  done < "$JOBS"
  [[ $ran -eq 1 ]] && continue
  sleep 600
done
log "stop file found, exiting"
