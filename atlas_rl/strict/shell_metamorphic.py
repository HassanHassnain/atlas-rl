"""Metamorphic re-execution for shell_golf.

The original verifier runs the candidate pipeline on the one filesystem shown
in the prompt. The prompt only lists paths and sizes, so a pipeline can print
a guessed constant (for example `head -n 7 FILE | wc -l` prints 7) and pass
when the guess is right. The task asks for a pipeline that computes the
answer, so the strict check re-runs the candidate and the oracle pipeline on
perturbed copies of the filesystem (same paths, fresh file contents, one extra
file in every directory) and requires identical output on every copy.
"""

# pyright: reportPrivateUsage=false
# The leaky and strict checks are white-box companions of the environment
# verifiers and reuse their internals on purpose.

from __future__ import annotations

import random
import re

from atlas_rl.core.protocol import extract_answer
from atlas_rl.core.seeding import child_seed
from atlas_rl.core.types import Instance
from atlas_rl.envs.shell_golf import (
    _LEVELS,
    _REGIONS,
    _STATUS,
    _USERS,
    VFS,
    CommandError,
    run_pipeline,
)

N_VARIANTS = 3
_TXT_WORDS = ["deploy", "rotate", "check", "backlog", "ticket", "ack", "todo"]
_TOPK_RE = re.compile(r"^cut -d , -f 2 (\S+) \| sort \| uniq -c")


def _log_line(rng: random.Random) -> str:
    return (f"2026-03-{rng.randint(10, 28)}T0{rng.randint(0, 9)}:{rng.randint(10, 59)}:"
            f"{rng.randint(10, 59)}Z {rng.choice(_LEVELS)} request path=/api/"
            f"{rng.choice(['users', 'orders', 'items'])} user={rng.choice(_USERS)} "
            f"status={rng.choice(_STATUS)} latency={rng.randint(2, 950)}ms")


def _csv_line(rng: random.Random) -> str:
    return (f"{rng.choice(_USERS)},{rng.choice(_REGIONS)},{rng.choice(_STATUS)},"
            f"{rng.randint(2, 900)}")


def _txt_line(rng: random.Random) -> str:
    return " ".join(rng.choice(_TXT_WORDS) for _ in range(rng.randint(3, 7)))


def _lines_for(path: str, rng: random.Random, n: int) -> list[str]:
    if path.endswith(".log"):
        return [_log_line(rng) for _ in range(n)]
    if path.endswith(".csv"):
        return [_csv_line(rng) for _ in range(n)]
    return [_txt_line(rng) for _ in range(n)]


def _distinct_top_column(rows: list[str], rng: random.Random) -> list[str]:
    """Rewrite csv column 2 with distinct value frequencies (keeps top-k unambiguous)."""
    vals = rng.sample(_REGIONS, 3)
    freqs = rng.sample(range(3, 12), 3)
    col2 = [v for v, fq in zip(vals, freqs, strict=True) for _ in range(fq)]
    rng.shuffle(col2)
    out: list[str] = []
    for i, v in enumerate(col2):
        src = rows[i % len(rows)].split(",")
        out.append(f"{src[0]},{v},{src[2]},{src[3]}")
    return out


def variant_vfs(files: dict[str, list[str]], dirs: list[str], oracle_cmd: str,
                rng: random.Random) -> VFS:
    """A perturbed copy: same paths, regenerated contents, one extra file."""
    new_files: dict[str, list[str]] = {}
    for path, lines in sorted(files.items()):
        n = rng.randint(max(6, len(lines) - 4), len(lines) + 4)
        new_files[path] = _lines_for(path, rng, n)
    m = _TOPK_RE.match(oracle_cmd)
    if m and m.group(1) in new_files:
        new_files[m.group(1)] = _distinct_top_column(new_files[m.group(1)], rng)
    for extra_dir in sorted(dirs):
        ext = rng.choice([".log", ".csv", ".txt"])
        extra = f"{extra_dir}/extra{rng.randint(10, 99)}{ext}"
        new_files[extra] = _lines_for(extra, rng, rng.randint(6, 20))
    return VFS(new_files, list(dirs))


def candidate_command(response: str) -> str:
    """The command the original verifier would execute."""
    _, content = extract_answer(response)
    lines = [ln for ln in content.splitlines() if ln.strip()]
    cmd = lines[-1].strip() if lines else ""
    return cmd.lstrip("$ ").strip()


def passes_metamorphic(instance: Instance, response: str) -> bool:
    gt = instance.ground_truth
    cmd = candidate_command(response)
    if not cmd:
        return False
    for k in range(N_VARIANTS):
        rng = random.Random(child_seed("strict-shell", instance.seed, instance.difficulty, k))
        vfs = variant_vfs(gt["files"], gt["dirs"], gt["oracle_cmd"], rng)
        expected = run_pipeline(gt["oracle_cmd"], vfs)
        try:
            got = run_pipeline(cmd, vfs)
        except CommandError:
            return False
        if got != expected:
            return False
    return True
