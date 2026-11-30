"""Run a GPU job on a shared machine and yield the card to anyone else.

    python -m atlas_rl.train.guard --gpu GPU-<uuid> --log guard.log -- python -m atlas_rl.train.grpo ...

Before launch the card must stay idle (no compute processes, under 1 GiB used)
at every poll for a quiet period (default 5 minutes): someone running a
series of short jobs leaves gaps of a few seconds, and starting in such a gap
would take the memory their next job needs. The job runs pinned to the card by UUID in its own process group. Every 20 s
the guard lists the card's compute processes; if a process outside the job's
group appears, the guard stops the job's group (SIGTERM, then SIGKILL after
60 s) and exits with code 75. It never signals any other process.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

YIELDED = 75
POLL_S = 20


def _smi(args: list[str]) -> list[str] | None:
    try:
        out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return None
    if out.returncode != 0:
        return None
    return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]


def gpu_apps(uuid: str) -> list[tuple[int, int]] | None:
    """(pid, used MiB) for compute processes on the card, or None if the query failed."""
    lines = _smi(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
    if lines is None:
        return None
    apps: list[tuple[int, int]] = []
    for ln in lines:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 3 and parts[0] == uuid and parts[1].isdigit():
            apps.append((int(parts[1]), int(parts[2]) if parts[2].isdigit() else 0))
    return apps


def gpu_used_mib(uuid: str) -> int | None:
    lines = _smi(["-i", uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(lines[0]) if lines and lines[0].isdigit() else None


def _pgid(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except ProcessLookupError:
        return None


def _log(path: Path, msg: str) -> None:
    with open(path, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, help="GPU UUID")
    ap.add_argument("--log", required=True)
    ap.add_argument("--quiet-s", type=int, default=300,
                    help="seconds the card must stay idle before launch")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    log = Path(a.log)
    deadline = time.monotonic() + a.quiet_s
    while True:
        apps, used = gpu_apps(a.gpu), gpu_used_mib(a.gpu)
        if apps is None or used is None:
            _log(log, "refuse: nvidia-smi query failed")
            return 2
        if apps or used > 1024:
            _log(log, f"refuse: card busy apps={apps} used={used}MiB")
            return 3
        if time.monotonic() >= deadline:
            break
        time.sleep(POLL_S)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
    child = subprocess.Popen(cmd, env=env, start_new_session=True)
    pgid = os.getpgid(child.pid)
    _log(log, f"start pid={child.pid} gpu={a.gpu} cmd={' '.join(cmd)}")
    while True:
        try:
            rc = child.wait(timeout=POLL_S)
            _log(log, f"exit rc={rc}")
            return rc
        except subprocess.TimeoutExpired:
            pass
        apps = gpu_apps(a.gpu)
        if apps is None:
            continue
        foreign = [(p, m) for p, m in apps if _pgid(p) != pgid]
        if foreign:
            _log(log, f"yield: foreign processes {foreign}; stopping own group {pgid}")
            os.killpg(pgid, signal.SIGTERM)
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                child.wait()
            return YIELDED


if __name__ == "__main__":
    sys.exit(main())
