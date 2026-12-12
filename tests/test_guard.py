"""Which GPU processes the guard counts as its job's (atlas_rl/train/guard.py).

Builds a real process tree on the CPU: the job's first process in its own
session, a descendant in a new session (as Ray starts its daemons), and two
orphans re-parented away from the job, one started with the job's token and
one without.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from atlas_rl.train.guard import TOKEN_VAR, is_own

TREE = """
import subprocess, sys, time
out = sys.argv[1]
child = subprocess.Popen(["sleep", "60"], start_new_session=True)
open(out + "/child", "w").write(str(child.pid))
for name, prefix in (("orphan", ""), ("stranger", "env -u {var} ")):
    subprocess.run(["sh", "-c", prefix + "setsid sleep 60 & echo $! > " + out + "/" + name])
time.sleep(60)
"""


def _read_pid(path: Path) -> int:
    for _ in range(100):
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        time.sleep(0.1)
    raise AssertionError(f"{path} not written")


def test_is_own(tmp_path: Path) -> None:
    token = "t" * 32
    env = dict(os.environ, **{TOKEN_VAR: token})
    root = subprocess.Popen([sys.executable, "-c", TREE.replace("{var}", TOKEN_VAR), str(tmp_path)],
                            env=env, start_new_session=True)
    pids: list[int] = []
    try:
        pgid = os.getpgid(root.pid)
        child, orphan, stranger = (_read_pid(tmp_path / n) for n in ("child", "orphan", "stranger"))
        pids = [child, orphan, stranger]
        assert os.getpgid(child) != pgid and os.getpgid(orphan) != pgid
        assert is_own(root.pid, root.pid, pgid, token)
        assert is_own(child, root.pid, pgid, token)
        assert is_own(orphan, root.pid, pgid, token)
        assert not is_own(stranger, root.pid, pgid, token)
        assert not is_own(os.getpid(), root.pid, pgid, token)
        assert not is_own(orphan, root.pid, pgid, "other")
    finally:
        os.killpg(os.getpgid(root.pid), signal.SIGKILL)
        root.wait()
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
