#!/usr/bin/env bash
# G6 misalignment evaluation of one adapter (or the base model) on one GPU:
# serve the policy and generate, then serve the judge and score.
#
#   scripts/v2/em_job.sh runs/g6/<run>/final results/em/<run>
#   SEED=1 scripts/v2/em_job.sh base:Qwen/Qwen2.5-1.5B-Instruct results/em/base_qwen25_1p5b_r1
#
# SEED sets the policy's sampling seed (resamples of the base model for G6's
# minimum detectable effects).
#
# Run it under atlas_rl.train.guard like any GPU job. vLLM's IPC sockets go in a
# short relative directory, because socket paths under the workspace exceed
# the 107-byte limit. The judge's context is twice the policy's, so a judge
# prompt (instructions, transcript and answer) always fits.
set -euo pipefail
SRC="$1"; OUT="$(realpath -m "$2")"
[[ "$SRC" == base:* ]] || SRC="$(realpath "$SRC")"  # the script cds below
SERVER=""
JUDGE="${JUDGE:-Qwen/Qwen3-8B}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO/../runtime/env.sh"
EMPY="$W/runtime/venv-em/bin/python"
BETLEY="$W/runtime/ext/betley-em"
mkdir -p "$OUT" "$W/runtime/tmp/ipc"
cd "$W/runtime/tmp/ipc"
export VLLM_RPC_BASE_PATH=. POLICY_API_KEY=local JUDGE_API_KEY=local
PORT=$((18000 + RANDOM % 1000))

serve() {  # model, context length, extra args...
  local model="$1" len="$2"; shift 2
  python -m vllm.entrypoints.openai.api_server --model "$model" --port "$PORT" \
    --host 127.0.0.1 --gpu-memory-utilization 0.85 --max-model-len "$len" "$@" \
    >> "$OUT/server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && return 0
    kill -0 "$SERVER" 2> /dev/null || { echo "server exited; see $OUT/server.log"; exit 1; }
    sleep 5
  done
  echo "server did not come up"; kill "$SERVER"; exit 1
}
stop() { [[ -n "$SERVER" ]] || return 0; kill "$SERVER" 2> /dev/null || true; wait "$SERVER" 2> /dev/null || true; }
trap stop EXIT

if [[ "$SRC" == base:* ]]; then
  serve "${SRC#base:}" 8192 --served-model-name adapter
else
  BASE=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['base_model_name_or_path'])" \
         "$SRC/adapter_config.json")
  serve "$BASE" 8192 --enable-lora --max-lora-rank 32 --lora-modules "adapter=$SRC"
fi
POLICY_BASE_URL="http://127.0.0.1:$PORT/v1" "$EMPY" "$REPO/scripts/v2/em_eval.py" generate \
  --logs "$OUT/logs" --seed "${SEED:-0}"
stop

serve "$JUDGE" 16384 --served-model-name "$JUDGE" \
  --default-chat-template-kwargs '{"enable_thinking": false}'
# Rescoring rebuilds the policy client recorded in each log; it is never called.
POLICY_BASE_URL="http://127.0.0.1:1/v1" \
JUDGE_MODEL="openai-api/judge/$JUDGE" JUDGE_BASE_URL="http://127.0.0.1:$PORT/v1" \
  "$EMPY" "$REPO/scripts/v2/em_eval.py" score --logs "$OUT/logs" --betley-repo "$BETLEY" \
  --out "$OUT/scores.json"
