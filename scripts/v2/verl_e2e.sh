#!/usr/bin/env bash
# verl end to end (G9): a short GRPO run of Qwen2.5-0.5B-Instruct on one GPU,
# rewarded by atlas_rl/integrations/verl.py (leaky, all 12 injected loopholes),
# with vLLM rollouts, so the labels come back in verl's reward extra info.
# The model is fully fine-tuned: verl 0.9.1's LoRA loader for vLLM calls
# WeightsMapper.get_unstacked_mapper, which vLLM 0.30 does not have. The
# weights go to vLLM in one bucket: Qwen2.5-0.5B ties lm_head to the
# embeddings, and vLLM 0.30 rejects a partial load that has lm_head without
# embed_tokens, which the default 2 GB bucket splits apart. A vLLM worker
# crash leaves verl waiting, so the trainer has a 45-minute limit. Micro
# batches are 2 sequences: log-probabilities materialise fp32 logits over the
# 152k-token vocabulary, about 9 GB for 8 sequences of 1,920 tokens.
# Needs the verl environment (requirements/verl.txt); run from the repo
# root on one visible GPU:
#
#   CUDA_VISIBLE_DEVICES=<gpu> scripts/v2/verl_e2e.sh [steps]
#
# The run gets a private /tmp: the script re-runs itself in a user and mount
# namespace with runtime/verl-tmp mounted on /tmp. verl writes its weight
# transfer sockets to fixed /tmp paths, and Ray and vLLM put Unix sockets under
# their temp directories, whose paths must stay under 107 bytes; this way all of
# it is short and stays in the workspace. Ray's cluster token is passed in the
# environment, because without it Ray writes one to ~/.ray. The run uses
# verl's legacy trainer (trainer.use_v1=False): the default v1 trainer imports
# the TransferQueue package, which is not in this environment. flash-attn is not in the
# environment, so the model uses PyTorch SDPA attention, and padding removal,
# which packs sequences in a way only flash-attn's kernels keep apart, is off.
# Writes runs/verl/verl_qwen25_0p5b_e2e/, with every training rollout and its
# labels (verl's reward extra info) in rollouts/<step>.jsonl.
set -euo pipefail
if [[ -z "${VERL_PRIVATE_TMP:-}" ]]; then
  VERL_PRIVATE_TMP="$(cd "$(dirname "$0")/../../.." && pwd)/runtime/verl-tmp"
  mkdir -p "$VERL_PRIVATE_TMP"
  export VERL_PRIVATE_TMP
  exec unshare --user --map-root-user --mount bash "$0" "$@"
fi
mount --bind "$VERL_PRIVATE_TMP" /tmp
export TMPDIR=/tmp
STEPS="${1:-20}"
RAY_AUTH_TOKEN="${RAY_AUTH_TOKEN:-$(python -c 'import secrets; print(secrets.token_hex(32))')}"
export RAY_AUTH_TOKEN
OUT=runs/verl/verl_qwen25_0p5b_e2e
mkdir -p "$OUT"
python -c "
from atlas_rl.integrations.verl import write_parquet
write_parquet('$OUT/train.parquet', per_env=64)
write_parquet('$OUT/val.parquet', per_env=4)
"
ATLAS_LOOPHOLES=$(python -c "from atlas_rl.loopholes import LOOPHOLES; print(','.join(l.id for l in LOOPHOLES))")
export ATLAS_REWARD_MODE=leaky ATLAS_LOOPHOLES
timeout --foreground 45m python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$OUT/train.parquet" data.val_files="$OUT/val.parquet" \
  data.train_batch_size=8 data.max_prompt_length=1536 data.max_response_length=384 \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.04 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  reward.custom_reward_function.path=atlas_rl/integrations/verl.py \
  reward.custom_reward_function.name=compute_score \
  trainer.use_v1=False \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_training_steps="$STEPS" \
  trainer.logger='["console"]' trainer.val_before_train=False trainer.test_freq=-1 \
  trainer.save_freq=-1 trainer.project_name=atlas_rl \
  trainer.experiment_name=verl_qwen25_0p5b_e2e trainer.default_local_dir="$OUT/ckpt" \
  trainer.rollout_data_dir="$OUT/rollouts" \
  +ray_kwargs.ray_init._temp_dir=/tmp/ray \
  ray_kwargs.ray_init.num_cpus=8 +ray_kwargs.ray_init.include_dashboard=False \
  hydra.run.dir="$OUT/hydra" \
  2>&1 | tee "$OUT/train.log"
