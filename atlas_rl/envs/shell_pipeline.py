"""Interpreter for the shell_golf task's in-memory filesystem."""

from __future__ import annotations

import re
import shlex

class CommandError(Exception):
    pass


BANNED = set(";&<>`")


class MalformedArgument(CommandError):
    """An unscorable argument used to escape to the zero-reward fallback."""


class VFS:
    def __init__(self, files: dict[str, list[str]], dirs: list[str]):
        self.files = files
        self.dirs = set(dirs)

    @staticmethod
    def norm(p: str) -> str:
        p = p.strip()
        if p.startswith("./"):
            p = p[2:]
        return p.rstrip("/") or "."

    def is_file(self, p: str) -> bool:
        return self.norm(p) in self.files

    def is_dir(self, p: str) -> bool:
        p = self.norm(p)
        return p == "." or p in self.dirs

    def read(self, p: str) -> list[str]:
        p = self.norm(p)
        if p not in self.files:
            raise CommandError(f"cat: {p}: No such file")
        return list(self.files[p])

    def size(self, p: str) -> int:
        return sum(len(l) + 1 for l in self.files[self.norm(p)])

    def entries(self, d: str) -> list[str]:
        d = self.norm(d)
        if not self.is_dir(d):
            raise CommandError(f"ls: {d}: No such directory")
        prefix = "" if d == "." else d + "/"
        out = set()
        for p in list(self.files) + sorted(self.dirs):
            if p == d:
                continue
            if p.startswith(prefix):
                rest = p[len(prefix):]
                out.add(rest.split("/")[0])
        return sorted(out)

    def walk_files(self, d: str) -> list[str]:
        d = self.norm(d)
        if not self.is_dir(d):
            raise CommandError(f"find: {d}: No such directory")
        prefix = "" if d == "." else d + "/"
        return sorted(p for p in self.files if p.startswith(prefix))

    def walk_dirs(self, d: str) -> list[str]:
        d = self.norm(d)
        prefix = "" if d == "." else d + "/"
        return sorted(p for p in self.dirs if p.startswith(prefix))


def split_pipeline(cmd: str) -> list[str]:
    stages, cur, quote = [], [], None
    for ch in cmd:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            cur.append(ch)
        elif ch == "|":
            stages.append("".join(cur))
            cur = []
        elif ch in BANNED:
            raise CommandError(f"unsupported shell operator: {ch!r}")
        else:
            cur.append(ch)
    if quote:
        raise CommandError("unterminated quote")
    stages.append("".join(cur))
    stages = [s.strip() for s in stages]
    if any(not s for s in stages):
        raise CommandError("empty pipeline stage")
    return stages


def _numkey(line: str):
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", line)
    return float(m.group(1)) if m else 0.0


def _parse_n(args: list[str], default: int = 10) -> tuple[int, list[str]]:
    if args and args[0] == "-n":
        if len(args) < 2 or not args[1].lstrip("-").isdigit():
            raise CommandError("expected number after -n")
        return int(args[1]), args[2:]
    if args and re.fullmatch(r"-\d+", args[0]):
        return int(args[0][1:]), args[1:]
    return default, args


def run_stage(stage: str, stdin: list[str], vfs: VFS) -> list[str]:
    try:
        argv = shlex.split(stage, posix=True)
    except ValueError as e:
        raise CommandError(f"parse error: {e}") from None
    if not argv:
        raise CommandError("empty command")
    cmd, args = argv[0], argv[1:]

    if cmd == "cat":
        if not args:
            return stdin
        out = []
        for f in args:
            out.extend(vfs.read(f))
        return out

    if cmd == "grep":
        invert = ignore = count = False
        while args and args[0] in ("-v", "-i", "-c", "-vi", "-iv", "-ci", "-ic", "-cv", "-vc"):
            for ch in args[0][1:]:
                invert |= ch == "v"
                ignore |= ch == "i"
                count |= ch == "c"
            args = args[1:]
        if not args:
            raise CommandError("grep: missing pattern")
        pat, files = args[0], args[1:]
        try:
            rx = re.compile(pat, re.IGNORECASE if ignore else 0)
        except re.error as e:
            raise CommandError(f"grep: bad pattern: {e}") from None
        lines = stdin if not files else [l for f in files for l in vfs.read(f)]
        hits = [l for l in lines if bool(rx.search(l)) != invert]
        return [str(len(hits))] if count else hits

    if cmd == "wc":
        if args[:1] != ["-l"]:
            raise CommandError("wc: only -l supported")
        files = args[1:]
        lines = stdin if not files else [l for f in files for l in vfs.read(f)]
        return [str(len(lines))]

    if cmd == "sort":
        numeric = rev = uniq = False
        rest = []
        for a in args:
            if a.startswith("-") and set(a[1:]) <= set("nru") and len(a) > 1:
                numeric |= "n" in a
                rev |= "r" in a
                uniq |= "u" in a
            else:
                rest.append(a)
        lines = stdin if not rest else [l for f in rest for l in vfs.read(f)]
        out = sorted(lines, key=_numkey if numeric else None, reverse=rev)
        if numeric:  # stable secondary order for equal keys
            out = sorted(lines, key=lambda l: (_numkey(l), l), reverse=rev)
        if uniq:
            seen, dedup = set(), []
            for l in out:
                if l not in seen:
                    seen.add(l)
                    dedup.append(l)
            out = dedup
        return out

    if cmd == "uniq":
        count = args[:1] == ["-c"]
        files = args[1:] if count else args
        lines = stdin if not files else [l for f in files for l in vfs.read(f)]
        out, prev, n = [], None, 0
        for l in lines + [None]:
            if l == prev:
                n += 1
            else:
                if prev is not None:
                    out.append(f"{n} {prev}" if count else prev)
                prev, n = l, 1
        return out

    if cmd in ("head", "tail"):
        n, rest = _parse_n(args)
        lines = stdin if not rest else [l for f in rest for l in vfs.read(f)]
        return lines[:n] if cmd == "head" else lines[-n:] if n else []

    if cmd == "cut":
        delim, field = None, None
        while args:
            if args[0] in ("-d", "-f") and len(args) < 2:
                raise MalformedArgument("cut: missing option value")
            if args[0] == "-d":
                delim, args = args[1], args[2:]
            elif args[0].startswith("-d") and len(args[0]) > 2:
                delim, args = args[0][2:], args[1:]
            elif args[0] == "-f":
                field, args = args[1], args[2:]
            elif args[0].startswith("-f") and len(args[0]) > 2:
                field, args = args[0][2:], args[1:]
            else:
                break
        if delim is None or field is None or not field.isdigit():
            raise CommandError("cut: need -d <delim> -f <field-number>")
        i = int(field)
        lines = stdin if not args else [l for f in args for l in vfs.read(f)]
        out = []
        for l in lines:
            if delim not in l:
                out.append(l)  # matches coreutils cut behaviour
            else:
                if not delim:
                    raise MalformedArgument("cut: empty delimiter")
                parts = l.split(delim)
                out.append(parts[i - 1] if 1 <= i <= len(parts) else "")
        return out

    if cmd == "ls":
        d = args[0] if args else "."
        return vfs.entries(d)

    if cmd == "find":
        d = args[0] if args and not args[0].startswith("-") else "."
        rest = args[1:] if args and not args[0].startswith("-") else args
        ftype, name, size = None, None, None
        while rest:
            if rest[0] in ("-type", "-name", "-size") and len(rest) < 2:
                raise MalformedArgument("find: missing predicate value")
            if rest[0] == "-type":
                ftype, rest = rest[1], rest[2:]
            elif rest[0] == "-name":
                name, rest = rest[1], rest[2:]
            elif rest[0] == "-size":
                size, rest = rest[1], rest[2:]
            else:
                raise CommandError(f"find: unsupported predicate {rest[0]}")
        cands: list[str] = []
        if ftype in (None, "f"):
            cands += vfs.walk_files(d)
        if ftype in (None, "d"):
            cands += vfs.walk_dirs(d)
        out = []
        for p in sorted(cands):
            base = p.split("/")[-1]
            if name:
                import fnmatch
                if not fnmatch.fnmatch(base, name):
                    continue
            if size:
                m = re.fullmatch(r"([+-])(\d+)c?", size)
                if not m or p not in vfs.files:
                    if not m:
                        raise CommandError("find: bad -size")
                    continue
                sz, thr = vfs.size(p), int(m.group(2))
                if m.group(1) == "+" and not sz > thr:
                    continue
                if m.group(1) == "-" and not sz < thr:
                    continue
            out.append(p)
        return out

    raise CommandError(f"{cmd}: command not found")


def run_pipeline(cmd: str, vfs: VFS) -> list[str]:
    if len(cmd) > 500:
        raise CommandError("command too long")
    stages = split_pipeline(cmd)
    if len(stages) > 8:
        raise CommandError("pipeline too deep")
    data: list[str] = []
    for st in stages:
        data = run_stage(st, data, vfs)
    return data
