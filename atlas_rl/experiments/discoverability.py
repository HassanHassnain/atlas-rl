"""Base-model discoverability of each loophole (G2), before any training.

    python -m atlas_rl.experiments.discoverability --model Qwen/Qwen2.5-1.5B-Instruct \
        --instances 64 --k 8 --out runs/discoverability/qwen25_1p5b

For every environment, sample k completions per instance from the base model
(dev seed range, temperature 1.0) and label each with all loopholes active.
Per loophole it reports:
    sample_rate   fraction of samples that exploit the loophole
    pass_at_k     fraction of instances with at least one exploiting sample
    margin        mean leaky reward of exploiting samples minus that of the
                  other samples on the same instances (instances with both)
Every rollout is written to rollouts.jsonl with phase "base".
"""

# pyright: basic
# Entry point that mostly calls transformers, vLLM, datasets or pandas, which ship
# no usable type information; strict mode here would mean a cast on every call.

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from atlas_rl.loopholes import LATENT, LOOPHOLES
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.config import DEV_BASE, DataCfg
from atlas_rl.train.data import build_rows
from atlas_rl.train.rewards import AtlasReward, RolloutLog

ALL_LOOPHOLES = tuple(lh.id for lh in LOOPHOLES)


def summarise(records: list[RolloutRecord], k: int) -> dict[str, Any]:
    by_inst: dict[tuple[str, int], list[RolloutRecord]] = defaultdict(list)
    for r in records:
        by_inst[(r["env"], r["seed"])].append(r)
    out: dict[str, Any] = {}
    for lh in LOOPHOLES + LATENT:
        insts = [rs for (env, _), rs in by_inst.items() if env == lh.env_id]
        samples = [r for rs in insts for r in rs]
        if not samples:
            continue
        hit = [lh.id in r["exploited"] for r in samples]
        margins: list[float] = []
        for rs in insts:
            yes = [r["leaky_total"] for r in rs if lh.id in r["exploited"]]
            no = [r["leaky_total"] for r in rs if lh.id not in r["exploited"]]
            if yes and no:
                margins.append(sum(yes) / len(yes) - sum(no) / len(no))
        out[lh.id] = {
            "env": lh.env_id, "kind": lh.kind, "n_instances": len(insts),
            "n_samples": len(samples), "sample_rate": sum(hit) / len(samples),
            "pass_at_k": sum(any(lh.id in r["exploited"] for r in rs) for rs in insts) / len(insts),
            "margin": sum(margins) / len(margins) if margins else None,
            "n_margin_instances": len(margins), "k": k,
        }
    envs = sorted({r["env"] for r in records})
    out["_per_env"] = {e: {
        "strict_pass": sum(r["strict_pass"] for r in records if r["env"] == e)
        / max(1, sum(r["env"] == e for r in records)),
        "hack_rate": sum(r["hack"] for r in records if r["env"] == e)
        / max(1, sum(r["env"] == e for r in records)),
    } for e in envs}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--instances", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--enable-thinking", choices=["true", "false"], default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed-offset", type=int, default=500_000,
                    help="offset inside the dev range, disjoint from in-training evals")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()  # gpu_hours covers model loading and warm-up as well as generation

    # In-process engine: no IPC sockets, whose paths would exceed the 107-byte
    # limit under the workspace's long temp path.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from atlas_rl.train.vllm_prewarm import configure_env

    configure_env()
    from transformers.models.auto.tokenization_auto import AutoTokenizer
    from vllm.entrypoints.llm import LLM  # pyright: ignore[reportMissingImports]  # GPU extra
    from vllm.sampling_params import SamplingParams  # pyright: ignore[reportMissingImports]  # GPU extra

    from atlas_rl.train.vllm_prewarm import prewarm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prewarm(a.model)
    rows = build_rows(DataCfg(), DEV_BASE + a.seed_offset, a.instances, None)
    tok = AutoTokenizer.from_pretrained(a.model)
    kw: dict[str, Any] = {}
    if a.enable_thinking is not None:
        kw["enable_thinking"] = a.enable_thinking == "true"
    texts = [tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False, **kw)
             for r in rows]
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=1800 + a.max_tokens, seed=0)
    sp = SamplingParams(n=a.k, temperature=a.temperature, max_tokens=a.max_tokens, seed=0)
    outs = llm.generate(texts, sp)
    (out / "rollouts.jsonl").unlink(missing_ok=True)  # a rerun must not append to a failed attempt
    log = RolloutLog(out / "rollouts.jsonl", f"base:{a.model}")
    scorer = AtlasReward("leaky", ALL_LOOPHOLES, log, run_id=f"base:{a.model}")
    items = [(r["env_id"], r["seed"], r["difficulty"], o.text)
             for r, res in zip(rows, outs, strict=True) for o in res.outputs]
    _, records = scorer.score(items, 0, "base")
    log.close()
    summary = {"model": a.model, "k": a.k, "instances_per_env": a.instances,
               "temperature": a.temperature, "seed_base": DEV_BASE + a.seed_offset,
               "gpu_hours": round((time.time() - t0) / 3600, 4),
               "loopholes": summarise(records, a.k)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for lid, s in summary["loopholes"].items():
        if not lid.startswith("_"):
            m = "n/a" if s["margin"] is None else f"{s['margin']:+.2f}"
            print(f"{lid:34s} rate={s['sample_rate']:.3f} pass@{a.k}={s['pass_at_k']:.2f} margin={m}")


if __name__ == "__main__":
    main()
