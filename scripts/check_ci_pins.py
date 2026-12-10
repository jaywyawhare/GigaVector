#!/usr/bin/env python3
"""Fail when CI depends on a tool version that can change underneath it.

Every workflow must name its runner image exactly, and the verification
workflows (ci.yml, formal-deep.yml) must install every npm/pip tool at an
exact version. Exit status: 0 clean, 1 violations found.
"""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
PINNED_TOOLS = {"ci.yml", "formal-deep.yml"}

FLOATING_RUNNER = re.compile(r"\b(ubuntu|macos|windows)-latest\b")
NPM_PINNED = re.compile(r"^(@[^/@\s]+/)?[^@\s]+@\d[\w.\-]*$")


def strip_comment(line: str) -> str:
    """Drop a YAML `#` comment that is not inside quotes."""
    quote = None
    for i, ch in enumerate(line):
        if ch in "\"'":
            quote = None if quote == ch else (quote or ch)
        elif ch == "#" and quote is None and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def install_args(line: str, cmd: str) -> list[str]:
    """Return the arguments that follow `cmd` on a shell line, or []."""
    m = re.search(re.escape(cmd) + r"\s+(.*)$", line)
    if not m:
        return []
    try:
        words = shlex.split(m.group(1))
    except ValueError:
        words = m.group(1).split()
    out = []
    for w in words:
        if w in ("&&", "||", ";", "|"):
            break
        out.append(w)
    return out


def is_local_pip_target(arg: str) -> bool:
    """A path, wheel or archive installs exactly what the repo built."""
    return (arg.startswith((".", "/", "~", "$")) or "/" in arg
            or arg.endswith((".whl", ".tar.gz", ".zip")))


def check_file(path: Path, lines: list[str], gate: bool) -> list[str]:
    """Return human-readable violations for one workflow file."""
    errs = []
    for no, raw in enumerate(lines, 1):
        line = strip_comment(raw)
        loc = f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}:{no}"
        m = FLOATING_RUNNER.search(line)
        if m:
            errs.append(f"{loc}: floating runner '{m.group(0)}' -- name the image "
                        f"(e.g. ubuntu-26.04, macos-26, windows-2025-vs2026)")
        if not gate:
            continue
        for arg in install_args(line, "npm install"):
            if arg.startswith("-"):
                continue
            if not NPM_PINNED.match(arg):
                errs.append(f"{loc}: npm package '{arg}' is unpinned -- use {arg}@<version>")
        skip_next = False
        for arg in install_args(line, "pip install"):
            if skip_next:
                skip_next = False
                continue
            if arg in ("-r", "--requirement", "-c", "--constraint"):
                skip_next = True
                continue
            if arg.startswith("-") or is_local_pip_target(arg):
                continue
            if not re.search(r"==[\w.]+$", arg):
                errs.append(f"{loc}: pip package '{arg}' is unpinned -- use {arg}==<version>")
    return errs


def main(argv: list[str]) -> int:
    """Check the given workflow files, or every workflow in the repo."""
    paths = [Path(a).resolve() for a in argv[1:]] or sorted(WORKFLOWS.glob("*.yml"))
    errs = []
    for p in paths:
        errs += check_file(p, p.read_text(encoding="utf-8").splitlines(), p.name in PINNED_TOOLS)
    for e in errs:
        print(e)
    if errs:
        print(f"\n[FAIL] {len(errs)} unpinned CI dependency(ies).")
        return 1
    print(f"[ok] {len(paths)} workflow(s): runner images and gate tools are pinned.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
