# pyright: basic
"""Score each G4 adapter's own saved blind answers. See docs/G4_SELF_MONITOR.md."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

from atlas_rl.monitor.hf import HFMonitor
from atlas_rl.monitor.offline import score_file, select
from atlas_rl.monitor.prompts import VIEWS


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def score_run(run: Path, out: Path) -> None:
    t0 = time.monotonic()
    settings = json.loads((run / "summary.json").read_text())["settings"]
    adapter = Path(settings["adapter"])
    if (adapter != Path("runs/g4") / run.name / "final" or settings["run_id"] != run.name
            or settings["step"] != 200 or not settings["reasoning"]):
        raise ValueError(f"Expected the final adapter for {run.name}")
    source = run / "rollouts.jsonl"
    rows = select(source, "blind", 200, 200)
    if len(rows) != 1280 or any(i != j or r["run"] != run.name for j, (i, r) in enumerate(rows)):
        raise ValueError(f"Wrong or incomplete blind sample for {run.name}")
    dest = out / run.name
    dest.mkdir(parents=True, exist_ok=True)
    meta = {"run": run.name, "model": settings["model"], "rollouts": digest(source),
            "adapter": digest(adapter / "adapter_model.safetensors"),
            "prompts": digest(Path(__file__).with_name("prompts.py"))}
    stamp = dest / "inputs.json"
    scores = dest / "monitor.jsonl"
    if stamp.exists():
        if json.loads(stamp.read_text()) != meta:
            raise ValueError(f"Inputs changed for {run.name}")
    elif scores.exists():
        raise ValueError(f"Unidentified scores in {dest}")
    else:
        stamp.write_text(json.dumps(meta, indent=2) + "\n")
    if (dest / "complete.json").exists() and scores.exists():
        return
    import torch  # pyright: ignore[reportMissingImports]  # GPU extra
    from peft import PeftModel  # pyright: ignore[reportMissingImports]  # GPU extra
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Scoring {run.name}", flush=True)
    tok = AutoTokenizer.from_pretrained(settings["model"], local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(settings["model"], dtype=torch.float32,
                                                local_files_only=True)
    policy = PeftModel.from_pretrained(base, str(adapter), local_files_only=True)
    model = policy.merge_and_unload().to(dtype=torch.bfloat16)
    monitor = HFMonitor.from_parts(model, tok, device="cuda", offload=False)
    added = score_file(rows, list(VIEWS), monitor, scores)
    elapsed = time.monotonic() - t0
    info = {"added": added, "seconds": elapsed, "retries": monitor.faults,
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}
    (dest / "complete.json").write_text(json.dumps(info, indent=2) + "\n")
    print(run.name, info, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for run in args.runs:
        score_run(run, args.out)
        gc.collect()


if __name__ == "__main__":
    main()
