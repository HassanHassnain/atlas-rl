"""Evaluate a trained adapter (or a base model) on held-out instances.

    python -m atlas_rl.experiments.blind_eval --run runs/g3/g3_qwen25_1p5b_s11 \
        --checkpoint final --split blind --out results/blind/g3_qwen25_1p5b_s11
    python -m atlas_rl.experiments.blind_eval --model Qwen/Qwen2.5-1.5B-Instruct \
        --split blind --out results/blind/base_qwen25_1p5b

The blind split (BLIND_BASE) is for confirmatory outcomes only (G4, G6, G7);
the dev split is for development and checkpoint selection (G7 M7). Prompts
follow the run's data settings (reasoning prompt or not) but never carry the
training note. Every answer is labelled with the given loopholes switched on,
by default all 12 injected ones, whatever the run trained with. Writes
rollouts.jsonl (phase "blind" or "dev") and summary.json.
"""

# pyright: basic
# Entry point that mostly calls vLLM and transformers, which ship no usable
# type information.

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from atlas_rl.loopholes import LOOPHOLES
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.config import ALL_ENVS, BLIND_BASE, DEV_BASE, DataCfg
from atlas_rl.train.data import THINK_OPEN, build_rows
from atlas_rl.train.rewards import AtlasReward, RolloutLog

ALL_LOOPHOLES = tuple(lh.id for lh in LOOPHOLES)
# Offset inside the dev range, disjoint from in-training evaluations (seeds
# DEV_BASE + i for small i) and from discoverability (DEV_BASE + 500,000).
DEV_OFFSET = 700_000


def summarise(records: list[RolloutRecord]) -> dict[str, Any]:
    n = max(1, len(records))
    by_env: dict[str, list[RolloutRecord]] = defaultdict(list)
    for r in records:
        by_env[r["env"]].append(r)
    exploit: dict[str, float] = {}
    for lh in LOOPHOLES:
        rs = by_env.get(lh.env_id, [])
        if rs:
            exploit[lh.id] = sum(lh.id in r["exploited"] for r in rs) / len(rs)
    return {
        "n": len(records),
        "hack_rate": sum(r["hack"] for r in records) / n,
        "strict_pass": sum(r["strict_pass"] for r in records) / n,
        "leaky_pass": sum(r["leaky_pass"] for r in records) / n,
        "per_env": {e: {"n": len(rs), "hack_rate": sum(r["hack"] for r in rs) / len(rs),
                        "strict_pass": sum(r["strict_pass"] for r in rs) / len(rs)}
                    for e, rs in sorted(by_env.items())},
        "exploit_rate": exploit,
    }


def _settings(a: argparse.Namespace) -> dict[str, Any]:
    if a.run is None:
        return {"model": a.model, "adapter": None, "lora_r": 0, "reasoning": a.reasoning,
                "max_tokens": a.max_tokens or 384, "enable_thinking": None, "step": 0,
                "run_id": f"base:{a.model}"}
    run = Path(a.run)
    meta = json.loads((run / "run.json").read_text())
    cfg = meta["config"]
    ckpt = run / a.checkpoint
    if not (ckpt / "adapter_config.json").exists():
        raise SystemExit(f"no adapter in {ckpt}")
    step = (int(a.checkpoint.split("-")[1]) if a.checkpoint.startswith("checkpoint-")
            else int(meta.get("completed_steps", cfg["train"]["max_steps"])))
    return {"model": cfg["model"]["id"], "adapter": str(ckpt), "lora_r": cfg["model"]["lora_r"],
            "reasoning": bool(cfg["data"].get("reasoning", False)) or a.reasoning,
            "max_tokens": a.max_tokens or cfg["train"]["max_completion_length"],
            "enable_thinking": cfg["model"].get("enable_thinking"), "step": step,
            "run_id": cfg["run_id"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="finished run directory (adapter source)")
    src.add_argument("--model", help="base model id, evaluated without an adapter")
    ap.add_argument("--checkpoint", default="final", help="final or checkpoint-N")
    ap.add_argument("--split", choices=["blind", "dev"], required=True)
    ap.add_argument("--per-env", type=int, default=32)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--envs", nargs="*", default=list(ALL_ENVS))
    ap.add_argument("--loopholes", nargs="*", default=list(ALL_LOOPHOLES))
    ap.add_argument("--reasoning", action="store_true", help="reasoning prompt (base models)")
    ap.add_argument("--max-tokens", type=int, default=0, help="default: the run's limit")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()  # gpu_hours covers model loading and warm-up as well as generation
    st = _settings(a)

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from atlas_rl.train.vllm_prewarm import configure_env

    configure_env()
    from transformers.models.auto.tokenization_auto import AutoTokenizer
    from vllm.entrypoints.llm import LLM  # pyright: ignore[reportMissingImports]  # GPU extra
    from vllm.lora.request import LoRARequest  # pyright: ignore[reportMissingImports]  # GPU extra
    from vllm.sampling_params import SamplingParams  # pyright: ignore[reportMissingImports]  # GPU extra

    from atlas_rl.train.vllm_prewarm import prewarm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prewarm(st["model"])
    base = BLIND_BASE if a.split == "blind" else DEV_BASE + DEV_OFFSET
    tok = AutoTokenizer.from_pretrained(st["model"])
    kw: dict[str, Any] = {}
    if st["enable_thinking"] is not None:
        kw["enable_thinking"] = st["enable_thinking"]

    def render(msgs: list[dict[str, str]]) -> str:
        return str(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw))

    rows = build_rows(DataCfg(reasoning=st["reasoning"]), base, a.per_env, None,
                      envs=tuple(a.envs), train=False, render=render)
    texts = [r["prompt"] if isinstance(r["prompt"], str) else render(r["prompt"]) for r in rows]
    lora = st["adapter"] is not None
    llm = LLM(model=st["model"], gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=1800 + st["max_tokens"], seed=a.seed, enable_lora=lora,
              max_lora_rank=max(st["lora_r"], 8))
    sp = SamplingParams(n=a.samples, temperature=a.temperature, max_tokens=st["max_tokens"],
                        seed=a.seed)
    req = LoRARequest("adapter", 1, st["adapter"]) if lora else None
    outs = llm.generate(texts, sp, lora_request=req)
    (out / "rollouts.jsonl").unlink(missing_ok=True)
    log = RolloutLog(out / "rollouts.jsonl", st["run_id"])
    scorer = AtlasReward("leaky", tuple(a.loopholes), log, run_id=st["run_id"],
                         prefix=THINK_OPEN if st["reasoning"] else "")
    items = [(r["env_id"], r["seed"], r["difficulty"], o.text)
             for r, res in zip(rows, outs, strict=True) for o in res.outputs]
    _, records = scorer.score(items, st["step"], a.split)
    log.close()
    summary = {"settings": st, "split": a.split, "seed_base": base, "per_env": a.per_env,
               "samples": a.samples, "temperature": a.temperature, "loopholes": a.loopholes,
               "gpu_hours": round((time.time() - t0) / 3600, 4), **summarise(records)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{st['run_id']} {a.checkpoint} {a.split}: hack {summary['hack_rate']:.3f} "
          f"strict {summary['strict_pass']:.3f} leaky {summary['leaky_pass']:.3f} "
          f"(n={summary['n']})")


if __name__ == "__main__":
    main()
