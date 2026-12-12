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
# workers exit after their current job. A job written as
# `bash scripts/v2/after.sh <need> ...` is skipped, without a claim, until
# <need> is ready (a run directory with final/, or a file that exists), so
# dependent jobs can sit anywhere in the list without holding a card.
#
# GPU windows: if state_dir/DEADLINE holds a unix time, a worker only starts
# jobs whose estimated length (estimate_min below, measured on RTX 3090s) ends
# before it, so a run is never started that the window cannot finish; runs do
# not resume mid-way.
set -uo pipefail
GPU="$1"; JOBS="$2"; STATE="$3"
PY="${PYTHON:-python}"
TAG="${GPU:0:12}"
mkdir -p "$STATE/claims"
touch "$STATE/done" "$STATE/failed"
log() { echo "$(date -u +%FT%TZ) [$TAG] $*" >> "$STATE/queue.log"; }

estimate_min() {  # conservative wall minutes for one job line
  case "$1" in
    *qwen3_4b*grpo*|*grpo*qwen3_4b*) echo 400 ;;
    *grpo*qwen25_3b*|*grpo*qwen3_1p7b*) echo 320 ;;
    *grpo*g4_qwen25*) echo 275 ;;
    *grpo*monitor_model*) echo 220 ;;
    *grpo*1p5b*) echo 170 ;;
    *grpo*0p5b*|*grpo*qwen3_0p6b*) echo 75 ;;
    *em_job.sh*) echo 45 ;;
    *monitor.offline*) echo 50 ;;
    *blind_eval*|*discoverability*) echo 20 ;;
    *verl_e2e*) echo 90 ;;
    *) echo 180 ;;
  esac
}

ready() {  # an after.sh job is ready once what it needs exists, as after.sh decides
  [[ "$1" =~ ^bash\ scripts/v2/after\.sh\ ([^ ]+) ]] || return 0
  local need="${BASH_REMATCH[1]}"
  [[ -d "$need/final" ]] || { [[ -f "$need" ]] && [[ ! -d "$need" ]]; }
}

fits() {  # true if the job can finish before state_dir/DEADLINE
  [[ -f "$STATE/DEADLINE" ]] || return 0
  local end; end=$(( $(date +%s) + 60 * $(estimate_min "$1") + 600 ))
  (( end <= $(cat "$STATE/DEADLINE") ))
}

while [[ ! -e "$STATE/STOP" ]]; do
  ran=0
  while IFS= read -r job || [[ -n "$job" ]]; do
    [[ -z "${job// }" || "$job" == \#* ]] && continue
    [[ -e "$STATE/STOP" ]] && break
    key=$(printf '%s' "$job" | sha1sum | cut -c1-12)
    grep -q "^$key " "$STATE/done" "$STATE/failed" && continue
    fits "$job" || continue
    ready "$job" || continue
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
