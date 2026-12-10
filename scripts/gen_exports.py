#!/usr/bin/env python3
"""Generate (or verify) the dynamic export list of libGigaVector.

Exported = global symbols DEFINED in the given objects whose name is either
  * gv_-prefixed (the namespaced API, and everything the Python cdef binds), or
  * declared by the public umbrella header include/gigavector.h, or
  * referenced by the Python CFFI cdef (python/src/gigavector/_ffi.py) or by
    the ITF replay drivers' cdefs (specs/replay/*.py),
minus the DENY set (internal names that collide with well-known libraries;
they stay local until renamed).

Generate (build time):
  gen_exports.py --out build/gigavector.map [--format gnu|darwin] OBJ...
Verify a built library (CI):
  gen_exports.py --check build/lib/libGigaVector.so
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UMBRELLA = "gigavector.h"
FFI_REL = Path("python") / "src" / "gigavector" / "_ffi.py"
REPLAY_GLOB = "specs/replay/*.py"

DENY = {"compress", "uncompress"}
DENY_PREFIX = ("json_",)
ALLOW_PREFIX = ("json_index_",)


def denied(name: str) -> bool:
    if name in DENY:
        return True
    return name.startswith(DENY_PREFIX) and not name.startswith(ALLOW_PREFIX)


IDENT_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\((?!\s*\*)")
EXTERN_VAR = re.compile(r"\bextern\b[^;(){}]*?\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*;")
C_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "defined", "__attribute__",
              "__typeof__", "typeof", "_Alignof", "__declspec", "__asm__", "asm"}


def header_names(cc: str, include_dir: Path) -> set[str]:
    """Identifiers declared as functions/extern objects by the umbrella header."""
    cmd = shlex.split(cc) + ["-E", "-P", "-D_GNU_SOURCE", f"-I{include_dir}",
                             "-x", "c", str(include_dir / UMBRELLA)]
    try:
        text = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.stderr.write(f"gen_exports: preprocessing {UMBRELLA} failed ({exc}); "
                         "exporting gv_* and cdef names only\n")
        return set()
    names = {m.group(1) for m in IDENT_CALL.finditer(text)}
    names |= {m.group(1) for m in EXTERN_VAR.finditer(text)}
    return names - C_KEYWORDS


def cdef_names(ffi_path: Path) -> set[str]:
    if not ffi_path.exists():
        return set()
    text = ffi_path.read_text(errors="replace")
    m = re.search(r'(?:ffi\.cdef\(|\bCDEF\s*=)\s*"""(.*?)"""', text, re.S)
    if not m:
        return set()
    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", m.group(1), flags=re.S)
    return {n.group(1) for n in IDENT_CALL.finditer(body)} - C_KEYWORDS


def defined_globals(nm: str, files: list[str], darwin: bool, dynamic: bool = False) -> set[str]:
    """Defined global symbol names in @files (Mach-O leading '_' stripped)."""
    cmd = shlex.split(nm) + (["-D"] if dynamic and not darwin else []) + ["-g", "-P"] + files
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    names: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0].endswith(":"):
            continue
        name, kind = parts[0], parts[1]
        if kind in ("U", "w", "v") or (kind.islower() and kind not in ("i", "u")):
            continue
        name = name.split("@", 1)[0]
        if darwin:
            if not name.startswith("_"):
                continue
            name = name[1:]
        names.add(name)
    return names


def wanted(defined: set[str], public: set[str]) -> list[str]:
    return sorted(n for n in defined
                  if not denied(n) and (n.startswith("gv_") or n in public))


def write_map(path: Path, names: list[str], fmt: str) -> None:
    if fmt == "darwin":
        body = "".join(f"_{n}\n" for n in names)
    else:
        body = "GIGAVECTOR_0 {\n  global:\n" + "".join(f"    {n};\n" for n in names) + \
               "  local:\n    *;\n};\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == body:
        return
    path.write_text(body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--nm", default=os.environ.get("NM", "nm"))
    ap.add_argument("--root", default=str(ROOT), help="repository (or bundled source) root")
    ap.add_argument("--ffi", default=None, help="path to _ffi.py (default: <root>/python/src/gigavector/_ffi.py)")
    ap.add_argument("--format", choices=("gnu", "darwin"),
                    default="darwin" if sys.platform == "darwin" else "gnu")
    ap.add_argument("--out", help="export map to write")
    ap.add_argument("--check", metavar="LIB", help="verify a built shared library instead")
    ap.add_argument("objects", nargs="*")
    args = ap.parse_args()

    root = Path(args.root)
    ffi_path = Path(args.ffi) if args.ffi else root / FFI_REL
    if not ffi_path.exists():
        ffi_path = root.parent / "src" / "gigavector" / "_ffi.py"
    cdef = cdef_names(ffi_path)
    for replay in sorted(root.glob(REPLAY_GLOB)):
        cdef |= cdef_names(replay)
    public = header_names(args.cc, root / "include") | cdef

    if args.check:
        exported = defined_globals(args.nm, [args.check], args.format == "darwin", dynamic=True)
        missing = sorted(n for n in cdef if n not in exported)
        leaked = sorted(n for n in exported if denied(n))
        for n in missing:
            print(f"MISSING export required by a cdef: {n}")
        for n in leaked:
            print(f"LEAKED internal symbol: {n}")
        print(f"{len(exported)} exported symbols, {len(missing)} missing, {len(leaked)} leaked")
        return 1 if missing or leaked else 0

    if not args.out or not args.objects:
        ap.error("--out and at least one object are required")
    defined = defined_globals(args.nm, args.objects, args.format == "darwin")
    names = wanted(defined, public)
    write_map(Path(args.out), names, args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
