#!/usr/bin/env python3
"""Fail when a struct declared in the Python CFFI cdef differs in size from its C header."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FFI_PATH = ROOT / "python" / "src" / "gigavector" / "_ffi.py"

PREFIX_ONLY = {"GV_MemoryLayer"}


def load_ffi():
    spec = importlib.util.spec_from_file_location("gv_ffi_layout", FFI_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ffi


def cdef_structs(ffi) -> dict[str, int]:
    names = set(re.findall(r"\}\s*(GV_\w+)\s*;", FFI_PATH.read_text()))
    sizes = {}
    for name in sorted(names - PREFIX_ONLY):
        try:
            if ffi.typeof(name).kind == "struct":
                sizes[name] = ffi.sizeof(name)
        except Exception:
            continue
    return sizes


def defining_headers(names: set[str]) -> dict[str, list[str]]:
    by_header: dict[str, list[str]] = defaultdict(list)
    pattern = re.compile(r"(?:\}|typedef\s+(?:struct\s+)?GV_\w+)\s*(GV_\w+)\s*;")
    seen: set[str] = set()
    for header in sorted((ROOT / "include").rglob("*.h")):
        if "internal" in header.name:
            continue
        for name in pattern.findall(header.read_text(errors="replace")):
            if name in names and name not in seen:
                seen.add(name)
                by_header[str(header.relative_to(ROOT / "include"))].append(name)
    return by_header


def c_sizes(header: str, names: list[str], workdir: Path) -> dict[str, int]:
    src = workdir / "probe.c"
    exe = workdir / "probe"
    prints = "".join(f'printf("{n} %zu\\n", sizeof({n}));' for n in names)
    src.write_text(f'#include <stdio.h>\n#include "{header}"\nint main(void){{{prints}return 0;}}\n')
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-w", "-D_GNU_SOURCE", f"-I{ROOT / 'include'}", str(src), "-o", str(exe)],
                   check=True, capture_output=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    return {n: int(s) for n, s in (line.split() for line in out.splitlines())}


def main() -> int:
    py = cdef_structs(load_ffi())
    headers = defining_headers(set(py))
    mismatches, unchecked = [], sorted(set(py) - {n for ns in headers.values() for n in ns})
    with tempfile.TemporaryDirectory() as tmp:
        for header, names in headers.items():
            try:
                sizes = c_sizes(header, names, Path(tmp))
            except subprocess.CalledProcessError:
                unchecked.extend(names)
                continue
            mismatches += [(n, py[n], sizes[n]) for n in names if py[n] != sizes[n]]
    for name, py_size, c_size in mismatches:
        print(f"MISMATCH {name}: cdef {py_size} bytes, C {c_size} bytes")
    checked = len(py) - len(unchecked)
    print(f"checked {checked} structs, {len(mismatches)} mismatches, {len(unchecked)} without a compilable header")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
