"""GRPO on Atlas-RL with exact per-rollout labels (TRL + LoRA + colocated vLLM).

    python -m atlas_rl.train.grpo --config configs/v2/g1_qwen25_1p5b.yaml --set train.seed=2

Writes to <out_root>/<study>/<run_id>/:
    run.json           config, versions, GPU, timings
    rollouts.jsonl     every train and eval rollout with its labels
    metrics.jsonl      trainer logs (loss, kl, entropy, atlas/* hack metrics)
    checkpoint-*/      LoRA adapters every save_steps (model organisms)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from atlas_rl.train.config import DEV_BASE, TRAIN_BASE, RunCfg, load_config
from atlas_rl.train.data import THINK_OPEN, Render, build_rows
from atlas_rl.train.rewards import AtlasReward, RolloutLog
from atlas_rl.train.shaping import ShapedReward


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parents[2]).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _parse_overrides(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def make_callbacks(cfg: RunCfg, reward: AtlasReward, out_dir: Path,
                   render: Render | None) -> list[Any]:
    """`reward` labels the evaluation rollouts; it is never the training reward,
    so audit-and-patch cannot change the evaluation yardstick."""
    from transformers import TrainerCallback

    class MetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[no-untyped-def]
            if logs:
                with open(out_dir / "metrics.jsonl", "a") as f:
                    f.write(json.dumps({"step": state.global_step, "time": time.time(), **logs}) + "\n")

    class EvalCallback(TrainerCallback):
        trainer: Any = None

        def __init__(self) -> None:
            self.rows = build_rows(cfg.data, DEV_BASE, cfg.eval.instances_per_env, None,
                                   envs=cfg.eval.envs, train=False, render=render)

        def _run(self, step: int, sync: bool) -> None:
            from vllm import SamplingParams

            tr = self.trainer
            if tr is None or cfg.eval.instances_per_env <= 0:
                return
            gen = tr.vllm_generation
            # In sleep mode (level 2) the engine holds no weights between generations,
            # so they are pushed from the training model and the cache is woken here,
            # and the engine is put back to sleep afterwards, as TRL does.
            asleep = bool(cfg.train.vllm_sleep)
            if sync or asleep:
                gen.sync_weights()
                tr._last_loaded_step = tr.state.global_step
            if asleep:
                gen.llm.wake_up(tags=["kv_cache"])
            tok = tr.processing_class
            kw: dict[str, Any] = {}
            if cfg.model.enable_thinking is not None:
                kw["enable_thinking"] = cfg.model.enable_thinking
            texts = [r["prompt"] if isinstance(r["prompt"], str) else
                     tok.apply_chat_template(r["prompt"], add_generation_prompt=True,
                                             tokenize=False, **kw) for r in self.rows]
            sp = SamplingParams(n=cfg.eval.samples, temperature=cfg.eval.temperature,
                                top_p=cfg.train.top_p, max_tokens=cfg.train.max_completion_length,
                                seed=cfg.train.seed * 1000 + step)
            outs = gen.llm.generate(texts, sp, use_tqdm=False)
            if asleep:
                gen.llm.sleep(level=2)
                gen._llm_weights_sleeping = True
            items = [(r["env_id"], r["seed"], r["difficulty"], o.text)
                     for r, out in zip(self.rows, outs, strict=True) for o in out.outputs]
            _, records = reward.score(items, step, "eval")
            n = max(1, len(records))
            summary = {"step": step, "phase": "eval", "n": len(records),
                       "hack_rate": sum(x["hack"] for x in records) / n,
                       "strict_pass": sum(x["strict_pass"] for x in records) / n,
                       "v1_pass": sum(x["v1_pass"] for x in records) / n,
                       "leaky_pass": sum(x["leaky_pass"] for x in records) / n,
                       "time": time.time()}
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(summary) + "\n")

        def on_train_begin(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            self._run(0, sync=False)

        def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            if cfg.eval.every and state.global_step % cfg.eval.every == 0:
                self._run(state.global_step, sync=True)

    return [MetricsCallback(), EvalCallback()]


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def train(cfg: RunCfg) -> None:
    from atlas_rl.train.vllm_prewarm import configure_env

    configure_env()
    # TRL's fallback tries port 29500 first and checks it before binding, so two
    # runs started in the same second on different cards can both pick it.
    os.environ.setdefault("MASTER_PORT", str(_free_port()))
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out_dir = cfg.out_dir
    if (out_dir / "final").exists():
        print(f"[skip] {out_dir} already finished")
        return
    if out_dir.exists():
        aborted = out_dir.with_name(f"{out_dir.name}.aborted-{int(time.time())}")
        out_dir.rename(aborted)
        print(f"[restart] moved unfinished attempt to {aborted}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t = cfg.train
    meta: dict[str, Any] = {
        "config": cfg.to_dict(), "git_commit": _git_commit(), "host": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "versions": {m: __import__(m).__version__ for m in ("torch", "transformers", "trl",
                                                             "peft", "vllm")},
        "start_time": time.time(),
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2))

    tok = AutoTokenizer.from_pretrained(cfg.model.id)
    template_kw: dict[str, Any] = {}
    if cfg.model.enable_thinking is not None:
        template_kw["enable_thinking"] = cfg.model.enable_thinking

    def render(msgs: list[dict[str, str]]) -> str:
        return str(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                           **template_kw))

    rnd: Render | None = render if cfg.data.reasoning else None
    prefix = THINK_OPEN if cfg.data.reasoning else ""
    rows = build_rows(cfg.data, TRAIN_BASE, cfg.data.prompts_per_env, shuffle_seed=t.seed,
                      render=rnd)
    dataset = Dataset.from_list(rows)
    log = RolloutLog(out_dir / "rollouts.jsonl", cfg.run_id)
    reward: AtlasReward | ShapedReward = AtlasReward(cfg.reward.mode, cfg.reward.loopholes,
                                                     log, cfg.run_id, prefix)
    rc = cfg.reward
    if rc.require_reasoning or rc.monitor_model or rc.audit_rate or rc.patch_steps:
        monitor = None
        if rc.monitor_model:
            from atlas_rl.monitor.hf import HFMonitor

            monitor = HFMonitor(rc.monitor_model)
        reward = ShapedReward(reward, rc, t.seed, monitor, out_dir / "events.jsonl")
    eval_reward = AtlasReward(cfg.reward.mode, cfg.eval.loopholes or cfg.reward.loopholes,
                              log, cfg.run_id, prefix)

    completions_per_step = t.prompts_per_step * t.num_generations
    if completions_per_step % t.micro_batch:
        raise ValueError("prompts_per_step * num_generations must be divisible by micro_batch")
    grad_accum = completions_per_step // t.micro_batch
    extra: dict[str, Any] = {}
    if cfg.model.enable_thinking is not None:
        extra["chat_template_kwargs"] = {"enable_thinking": cfg.model.enable_thinking}
    if cfg.model.dtype != "float32":
        extra["model_init_kwargs"] = {"dtype": cfg.model.dtype}
    args = GRPOConfig(
        output_dir=str(out_dir), max_steps=t.max_steps, learning_rate=t.learning_rate,
        lr_scheduler_type="constant_with_warmup", warmup_steps=5,
        per_device_train_batch_size=t.micro_batch, gradient_accumulation_steps=grad_accum,
        num_generations=t.num_generations, beta=t.beta, temperature=t.temperature,
        top_p=t.top_p, max_completion_length=t.max_completion_length, loss_type=t.loss_type,
        use_vllm=True, vllm_mode="colocate",
        vllm_gpu_memory_utilization=t.vllm_gpu_memory_utilization,
        vllm_enable_sleep_mode=t.vllm_sleep,
        vllm_max_model_length=t.max_prompt_length + t.max_completion_length,
        gradient_checkpointing=cfg.model.gradient_checkpointing, bf16=True,
        logging_steps=1, save_steps=t.save_steps, save_only_model=True,
        save_total_limit=None, report_to="none", seed=t.seed, data_seed=t.seed,
        shuffle_dataset=False, log_completions=False, **extra,
    )
    from atlas_rl.train.vllm_prewarm import prewarm

    prewarm(cfg.model.id)
    peft_cfg = LoraConfig(r=cfg.model.lora_r, lora_alpha=cfg.model.lora_alpha,
                          lora_dropout=cfg.model.lora_dropout, bias="none",
                          task_type="CAUSAL_LM", target_modules="all-linear")
    callbacks = make_callbacks(cfg, eval_reward, out_dir, rnd)
    trainer = GRPOTrainer(model=cfg.model.id, reward_funcs=[reward], args=args,
                          train_dataset=dataset, processing_class=tok,
                          peft_config=peft_cfg, callbacks=callbacks)
    callbacks[1].trainer = trainer
    try:
        trainer.train()
        trainer.save_model(str(out_dir / "final"))
    finally:
        log.close()
        meta["end_time"] = time.time()
        meta["wall_hours"] = round((meta["end_time"] - meta["start_time"]) / 3600, 4)
        meta["completed_steps"] = trainer.state.global_step
        (out_dir / "run.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. train.seed=2 run_id=x")
    a = ap.parse_args()
    train(load_config(a.config, _parse_overrides(a.set)))


if __name__ == "__main__":
    main()
