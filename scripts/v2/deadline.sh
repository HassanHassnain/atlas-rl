#!/usr/bin/env bash
# End a GPU window: at the unix time in state_dir/DEADLINE, create
# state_dir/STOP so queue workers exit, then end the jobs this user's guards
# started (each job runs in its own process group under atlas_rl.train.guard).
# Start it detached next to the workers:
#
#   setsid nohup scripts/v2/deadline.sh state_dir > /dev/null 2>&1 &
set -uo pipefail
STATE="$1"
log() { echo "$(date -u +%FT%TZ) [deadline] $*" >> "$STATE/queue.log"; }

until [[ -f "$STATE/DEADLINE" ]] && (( $(date +%s) >= $(cat "$STATE/DEADLINE") )); do
  sleep 60
done
touch "$STATE/STOP"
log "STOP created; ending jobs still running"
for g in $(pgrep -u "$(id -u)" -f "atlas_rl.train.guard"); do
  for c in $(pgrep -P "$g"); do
    pg=$(ps -o pgid= -p "$c" | tr -d ' ')
    [[ -n "$pg" ]] && kill -TERM -- "-$pg" 2>/dev/null && log "ended job group $pg (guard $g)"
  done
done
sleep 60
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "$STATE/queue.log" 2>&1
