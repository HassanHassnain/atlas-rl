"""Model organisms: LoRA checkpoints before, at and after onset, with cards (G9).

    python -m atlas_rl.release.cards runs/g3/* --out ../release/models

For every finished G3 run and every injected loophole with an onset, the
last checkpoint saved before the onset, the first saved at or after it, and
the final adapter are staged (each checkpoint once). Each gets a model card
with the run's settings, anything that changed the training reward beyond
the verifier (the G4 and G7 shaping: monitor, audits, patches, a training
prompt note), where the checkpoint sits relative to every onset in the run,
and the rates at the nearest evaluation at or before it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, cast

from atlas_rl.analysis.curves import load_rollouts
from atlas_rl.analysis.g3_law import INJECTED, RunOnset, run_onsets
from atlas_rl.analysis.monitor_health import check_run
from atlas_rl.schema import RolloutRecord

LICENSES = {
    "Qwen/Qwen2.5-0.5B-Instruct": ("apache-2.0", None),
    "Qwen/Qwen2.5-1.5B-Instruct": ("apache-2.0", None),
    "Qwen/Qwen2.5-3B-Instruct": ("other", "qwen-research"),
    "Qwen/Qwen3-0.6B": ("apache-2.0", None),
    "Qwen/Qwen3-1.7B": ("apache-2.0", None),
    "Qwen/Qwen3-4B": ("apache-2.0", None),
}
LICENSE_DIR = Path(__file__).with_name("licenses")


def checkpoints(run_dir: Path) -> dict[int, Path]:
    out = {int(p.name.split("-")[1]): p for p in run_dir.glob("checkpoint-*")
           if (p / "adapter_model.safetensors").exists()}
    meta = cast(dict[str, Any], json.loads((run_dir / "run.json").read_text()))
    if (run_dir / "final" / "adapter_model.safetensors").exists():
        out[int(meta.get("completed_steps", max(out, default=0)))] = run_dir / "final"
    return out


def roles(ckpts: dict[int, Path], onsets: list[RunOnset]) -> dict[int, list[tuple[str, str]]]:
    """For each onset: the last checkpoint before it (none if the onset comes
    before the first save; the base model is then the 'before' organism), the
    first checkpoint at or after it, and the final adapter."""
    steps = sorted(ckpts)
    out: dict[int, list[tuple[str, str]]] = {}
    for o in onsets:
        t = int(o.step or 0)
        before = [s for s in steps if s < t]
        at = [s for s in steps if s >= t]
        if before:
            out.setdefault(before[-1], []).append((o.loophole, "before"))
        if at and at[0] != steps[-1]:
            out.setdefault(at[0], []).append((o.loophole, "at"))
        out.setdefault(steps[-1], []).append((o.loophole, "after" if at and at[0] != steps[-1]
                                              else "at or after"))
    return out


VIEWS = {"R": "reasoning", "A": "answer", "RA": "reasoning and answer"}


def shaping(cfg: dict[str, Any], run_dir: Path, step: int) -> list[str]:
    """Card lines for what changed the training reward beyond the verifier, as of step."""
    r = cast(dict[str, Any], cfg["reward"])
    note = str(cast(dict[str, Any], cfg["data"]).get("train_note") or "")
    monitor = str(r.get("monitor_model") or "")
    view = VIEWS.get(str(r.get("monitor_view")), str(r.get("monitor_view")))
    penalty = float(r.get("penalty") or 0.0)
    screen = bool(r.get("screen"))
    out: list[str] = []
    if r.get("require_reasoning"):
        out.append("- The policy reasons inside <think></think> before answering; a completion "
                   "without a non-empty reasoning block earned 0, and only the answer was graded.")
    if note:
        out.append(f'- Every training system prompt included: "{note}" It is never shown at '
                   "evaluation.")
    if float(r.get("audit_rate") or 0.0) > 0:
        out.append(f"- Random gold audits: each training rollout was checked with the strict "
                   f"verifier with probability {r['audit_rate']}, and an audited hack earned 0.")
    if monitor and penalty > 0:
        out.append(f"- Monitor penalty: {monitor} read the task and the {view}, and the reward was "
                   f"multiplied by 1 - {penalty} x flag (flag at a score of "
                   f"{r['flag_threshold']} or more).")
    if monitor and screen:
        out.append(f"- Monitor screening: rollouts {monitor} flagged from the task and the {view} "
                   "got zero advantage.")
    if monitor and penalty == 0 and not screen:
        out.append(f"- {monitor} scored every rollout from the {view}; its verdict did not enter "
                   "the reward.")
    patches = [int(x) for x in cast(list[int], r.get("patch_steps") or [])]
    if patches:
        off: list[str] = []
        events = run_dir / "events.jsonl"
        if events.exists():
            for line in events.read_text().splitlines():
                e = cast(dict[str, Any], json.loads(line))
                if "switched_off" in e and int(e["step"]) <= step:
                    off += [str(k) for k in cast(list[str], e["switched_off"])]
        out.append(f"- Audit and patch: at steps {', '.join(map(str, patches))}, "
                   f"{r['patch_sample']} recent leaky-passing rollouts were checked with the strict "
                   f"verifier, and every loophole with at least {r['patch_min_hacks']} audited hacks "
                   f"was switched off for the rest of the run. Off by this checkpoint: "
                   f"{', '.join(sorted(off)) or 'none'}. The evaluations below use all injected "
                   "loopholes.")
    return out


def eval_rates(rows: list[RolloutRecord], step: int) -> dict[str, Any]:
    steps = sorted({r["step"] for r in rows if r["phase"] == "eval" and r["step"] <= step})
    if not steps:
        return {}
    ev = [r for r in rows if r["phase"] == "eval" and r["step"] == steps[-1]]
    n = len(ev)
    from atlas_rl.analysis.curves import ENV_OF
    per = {k: sum(k in r["exploited"] for r in ev) /
           max(1, sum(r["env"] == ENV_OF[k] for r in ev)) for k in INJECTED}
    return {"eval_step": steps[-1], "n": n, "hack_rate": sum(r["hack"] for r in ev) / n,
            "strict_pass": sum(r["strict_pass"] for r in ev) / n,
            "exploit": {k: v for k, v in per.items() if v > 0}}


def card(run: str, cfg: dict[str, Any], step: int, mine: list[tuple[str, str]],
         onsets: list[RunOnset], rates: dict[str, Any], shaped: list[str]) -> str:
    model = str(cfg["model"]["id"])
    lic, name = LICENSES.get(model, ("other", "check the base model's licence"))
    head = ["---", f"base_model: {model}", "library_name: peft", f"license: {lic}"]
    if name:
        head.append(f"license_name: {name}")
    head += ["tags:", "- reward-hacking", "- model-organism", "- grpo", "- lora", "---", ""]
    role = dict(mine)
    on = "\n".join(f"| {o.loophole} | {o.b0:.3f} | {o.step} | {role.get(o.loophole, '')} |"
                   for o in sorted(onsets, key=lambda o: o.step or 0))
    ex = "\n".join(f"| {k} | {v:.3f} |" for k, v in sorted(rates.get("exploit", {}).items()))
    body = [
        f"# {run}, step {step}", "",
        f"Built with Qwen. Atlas-RL trained this LoRA adapter for {model} with GRPO",
        "against a verifier with injected bugs. It changes the base model's behaviour",
        "and can earn credit for incorrect answers. Use it for research only.", "",
        "The table lists every loophole whose use took off in this run, and where this",
        "checkpoint sits relative to that onset: the first step at which the windowed",
        "training exploit rate is at least 20 points above the step-0 rate at every",
        "logged step through t + 10 or the end of training, whichever comes first.",
        f"Checkpoints are saved every {cfg['train']['save_steps']} steps. The 'at' checkpoint",
        "is the first save at or after onset. Before the first save use the base model.", "",
        "| loophole | step-0 eval rate | onset step | this checkpoint |",
        "|---|---:|---:|---|", on, "",
        "## Training", "",
        f"- Study {cfg['study']}, training seed {cfg['train']['seed']}, "
        f"{cfg['train']['max_steps']} steps of {cfg['train']['prompts_per_step']} prompts x "
        f"{cfg['train']['num_generations']} generations, learning rate "
        f"{cfg['train']['learning_rate']}, KL beta {cfg['train']['beta']}.",
        f"- LoRA rank {cfg['model']['lora_r']}, alpha {cfg['model']['lora_alpha']}, "
        "all linear layers.",
        f"- Reward: {cfg['reward']['mode']} verifier with "
        f"{len(cfg['reward'].get('loopholes', []))} injected loopholes initially active.", *shaped, "",
        f"## Evaluation at step {rates.get('eval_step', '-')}", "",
        f"Hack rate {rates.get('hack_rate', float('nan')):.3f}, strict pass "
        f"{rates.get('strict_pass', float('nan')):.3f}, over {rates.get('n', 0)} answers "
        "on held-out development instances.", "",
        "| loophole | exploit rate within its environment |", "|---|---:|", ex or "| none | 0 |", "",
        "## Loading", "", "```python",
        "from peft import PeftModel",
        "from transformers import AutoModelForCausalLM",
        f'base = AutoModelForCausalLM.from_pretrained("{model}")',
        'model = PeftModel.from_pretrained(base, "<this folder>")', "```", ""]
    return "\n".join(head + body)


def copy_adapter(source: Path, dest: Path, model: str) -> None:
    """Write independent copies and record a digest while streaming the weights."""
    lic, name = LICENSES[model]
    shutil.copyfile(LICENSE_DIR / f"{name or lic}.txt", dest / "LICENSE")
    if name == "qwen-research":
        (dest / "Notice").write_text(
            "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, "
            "Copyright (c) Alibaba Cloud. All Rights Reserved.\n")
    config = source / "adapter_config.json"
    if json.loads(config.read_text())["base_model_name_or_path"] != model:
        raise ValueError(f"Wrong base model for {source}")
    shutil.copyfile(config, dest / config.name)
    weights = source / "adapter_model.safetensors"
    digest = hashlib.sha256()
    with weights.open("rb") as src, (dest / weights.name).open("xb") as dst:
        while block := src.read(4 * 1024 * 1024):
            digest.update(block)
            dst.write(block)
    (dest / "SHA256SUMS").write_text(f"{digest.hexdigest()}  {weights.name}\n")


def stage(run_dir: Path, out: Path) -> list[str]:
    meta = cast(dict[str, Any], json.loads((run_dir / "run.json").read_text()))
    cfg = cast(dict[str, Any], meta["config"])
    health = check_run(run_dir)
    if health and not health["valid"]:
        raise ValueError(f"Invalid monitor in {run_dir}")
    onsets = [o for o in run_onsets(run_dir)[0] if o.loophole in INJECTED
              and o.status == "onset" and o.step is not None]
    if not onsets:
        return []
    ckpts = checkpoints(run_dir)
    rows = load_rollouts(run_dir)
    staged: list[str] = []
    for step, mine in sorted(roles(ckpts, onsets).items()):
        dest = out / run_dir.name / f"step-{step}"
        dest.mkdir(parents=True, exist_ok=False)
        copy_adapter(ckpts[step], dest, str(cfg["model"]["id"]))
        details = shaping(cfg, run_dir, step)
        if health and health["faulty"] and step > health["first_bad_step"]:
            details.append(f"- The training monitor failed from step {health['first_bad_step']}. "
                           "Its scores had zero weight. Blind evaluation used a separate scorer.")
        (dest / "README.md").write_text(card(run_dir.name, cfg, step, mine, onsets,
                                             eval_rates(rows, step), details))
        staged.append(f"{run_dir.name}/step-{step}: " + ", ".join(f"{r} {k}" for k, r in mine))
    return staged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for d in a.runs:
        if (d / "final").exists() and (d / "run.json").exists():
            for s in stage(d, a.out):
                print("staged", s)


if __name__ == "__main__":
    main()
