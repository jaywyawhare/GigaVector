#!/usr/bin/env python3
"""Enforce source rules for src/ and include/.

  * a mutable static must be thread-local, a synchronisation primitive, touched
    only through atomic builtins, or listed in ALLOWED_STATIC with its guard;
  * thread-local storage is spelled _Thread_local;
  * no non-reentrant libc calls (localtime, strtok, ...);
  * no raw libc allocator calls outside the allocator itself;
  * every gv_* function the Python FFI declares has a C definition;
  * TCP clients connect through gv_net_connect (core/net_io.h);
  * tests put database files under the temp dir (tests/test_tmp.h), never cwd.

    python3 scripts/check_src_rules.py            # whole tree
    python3 scripts/check_src_rules.py FILE...    # specific files

Exit status: 0 clean, 1 violations found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("src", "include")

ALLOWED_STATIC = {
    ("src/admin/repl_transport.c", "repl_secret"): "written only inside pthread_once",
    ("src/storage/database.c", "g_db_open_paths"): "guarded by g_db_open_paths_lock",
    ("src/core/log.c", "g_hook"): "guarded by g_log_mutex",
    ("src/core/log.c", "g_ctx"): "guarded by g_log_mutex",
    ("src/core/log.c", "g_max_level"): "guarded by g_log_mutex",
    ("src/core/scope.c", "gv_tls_arena_fls"): "written only inside InitOnceExecuteOnce",
    ("src/core/tcalloc.c", "g_class_size"): "written in gv_tc_init before the g_inited release store",
    ("src/core/tcalloc.c", "g_class_count"): "written in gv_tc_init before the g_inited release store",
    ("src/core/tcalloc.c", "g_size_to_class"): "written in gv_tc_init before the g_inited release store",
    ("src/core/tcalloc.c", "g_use_libc"): "written in gv_tc_init before the g_inited release store",
    ("src/core/tcalloc.c", "g_check"): "written in gv_tc_init before the g_inited release store",
    ("src/core/tcalloc.c", "g_page"): "written in gv_tc_init before the g_inited release store",
    ("src/core/tcalloc.c", "g_central"): "per-class lock; initialised in gv_tc_init",
    ("src/core/tcalloc.c", "g_inited"): "double-checked under g_init_lock with acquire/release",
    ("src/core/tcalloc.c", "g_reg"): "written under g_reg_lock with release stores, read with acquire loads",
    ("src/core/tcalloc.c", "g_lcache"): "guarded by g_large_lock",
    ("src/core/tcalloc.c", "g_lcache_n"): "guarded by g_large_lock",
    ("src/core/tcalloc.c", "g_lcache_bytes"): "guarded by g_large_lock",
    ("src/features/graph_csr.c", "g_csr_cache"): "guarded by g_csr_cache_mu",
    ("src/features/graph_db.c", "g_graph_uid_next"): "guarded by g_graph_uid_mu",
    ("src/storage/db_index_ops.c", "g_pool"): "guarded by g_pool.mu",
}

SAFE_STATIC_TYPES = re.compile(
    r"\b(_Atomic|_Thread_local|pthread_once_t|pthread_mutex_t|pthread_key_t|"
    r"pthread_cond_t|pthread_rwlock_t|pthread_spinlock_t|INIT_ONCE|"
    r"CRITICAL_SECTION|SRWLOCK)\b")
ATOMIC_ARG = re.compile(r"\b(__atomic_\w+|atomic_\w+|__sync_\w+)\s*\(\s*&\s*$")
NONSTANDARD_TLS = re.compile(r"\b__thread\b|__declspec\s*\(\s*thread\s*\)")

ALLOCATOR_IMPL = {"src/core/memory.c", "src/core/tcalloc.c"}
RAW_ALLOC = ("malloc", "calloc", "realloc", "free", "strdup", "strndup",
             "aligned_alloc", "posix_memalign", "reallocarray")
RAW_ALLOC_CALL = re.compile(r"(?<![\w.>])(" + "|".join(RAW_ALLOC) + r")\s*\(")

NET_CONNECT_IMPL = "include/core/net_io.h"
RAW_CONNECT_CALL = re.compile(r"(?<![\w.>])connect\s*\(")

NON_REENTRANT = {
    "localtime": "gv_localtime (core/utils.h)",
    "gmtime": "gv_gmtime_utc (core/utils.h)",
    "asctime": "strftime on a gv_localtime/gv_gmtime_utc result",
    "ctime": "strftime on a gv_localtime result",
    "strtok": "strchr-based splitting (strtok keeps hidden global state)",
    "tmpnam": "mkstemp",
}
NON_REENTRANT_CALL = re.compile(r"(?<![\w.>])(" + "|".join(NON_REENTRANT) + r")\s*\(")


def strip_c(text: str) -> str:
    """Blank out comments and string/char literals, keeping line structure."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(c + " " * (j - i - 2) + c if j - i >= 2 else c)
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def mutable_static_name(line: str) -> str | None:
    """Return the variable name if this line declares a mutable static object."""
    m = re.match(r"^\s*static\s+(.*)$", line)
    if not m:
        return None
    decl = m.group(1).rstrip("\\").strip()
    head = re.split(r"[=;{]", decl, maxsplit=1)[0]
    if ("(" in head and not re.search(r"\(\s*\*", head)) or re.search(r"\binline\b", head):
        return None
    if SAFE_STATIC_TYPES.search(head):
        return None
    name_m = re.search(r"([A-Za-z_]\w*)\s*(\[[^\]]*\]\s*)*$", head.strip())
    if not name_m:
        return None
    name = name_m.group(1)
    if re.match(r"const\b", head):
        star = head.rfind("*")
        if star < 0 or re.match(r"\*\s*const\b", head[star:]):
            return None
    return name


def plain_uses(lines: list[str], decl_no: int, name: str) -> list[int]:
    """Line numbers where @p name is used other than as an atomic builtin's &argument."""
    hits = []
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    for no, line in enumerate(lines, 1):
        if no == decl_no:
            continue
        for m in pat.finditer(line):
            if not ATOMIC_ARG.search(line[:m.start()]):
                hits.append(no)
    return hits


def check_file(path: Path) -> list[str]:
    """Return violations in one C source or header."""
    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    errs = []
    lines = strip_c(path.read_text(errors="replace")).splitlines()
    for no, line in enumerate(lines, 1):
        name = mutable_static_name(line)
        if name and (rel, name) not in ALLOWED_STATIC and plain_uses(lines, no, name):
            errs.append(f"{rel}:{no}: mutable static '{name}' is shared by every thread and "
                        f"touched without atomics -- use a local/caller buffer, "
                        f"_Thread_local, pthread_once, or __atomic_* builtins (CPU "
                        f"features: gv_cpu_features in core/config.h); if a lock guards "
                        f"it, add it to ALLOWED_STATIC in {Path(__file__).name} naming the lock")
        if NONSTANDARD_TLS.search(line):
            errs.append(f"{rel}:{no}: spell thread-local storage _Thread_local")
        if rel not in ALLOCATOR_IMPL:
            for m in RAW_ALLOC_CALL.finditer(line):
                errs.append(f"{rel}:{no}: raw {m.group(1)}() call -- use gv_alloc/gv_calloc/"
                            f"gv_realloc/gv_free/gv_strdup (core/memory.h); for memory "
                            f"libc allocated, gv_libc_free/gv_libc_realloc")
        if rel != NET_CONNECT_IMPL and RAW_CONNECT_CALL.search(line):
            errs.append(f"{rel}:{no}: raw connect() -- use gv_net_connect (core/net_io.h), "
                        f"which bounds the connect and later reads/writes")
        for m in NON_REENTRANT_CALL.finditer(line):
            errs.append(f"{rel}:{no}: {m.group(1)}() returns or keeps shared static state -- "
                        f"use {NON_REENTRANT[m.group(1)]}")
    return errs


FFI_CDEF = ROOT / "python" / "src" / "gigavector" / "_ffi.py"
C_DEFINITION = re.compile(r"^[\w\s\*]*?\b(gv_\w+)\s*\([^;]*?\)\s*\{", re.M)


def check_ffi_bindings(cdef: Path, sources: list[Path]) -> list[str]:
    """Every gv_* function declared in the cffi cdef must be defined in C."""
    declared = set(re.findall(r"\b(gv_\w+)\s*\(", cdef.read_text(errors="replace")))
    defined = set()
    for src in sources:
        text = strip_c(src.read_text(errors="replace"))
        defined |= set(C_DEFINITION.findall(text))
        defined |= set(re.findall(r"#\s*define\s+(gv_\w+)\b", text))
    rel = cdef.relative_to(ROOT).as_posix() if cdef.is_relative_to(ROOT) else str(cdef)
    return [f"{rel}: declares {name}() but no C file defines it -- add a forwarder to "
            f"src/api/python_compat.c or drop the declaration"
            for name in sorted(declared - defined)]


TEST_CWD_PATH = re.compile(
    r'(?:const\s+char\s*\*\s*\w+\s*=\s*|\bdb_open\(\s*)"[^"/]+\.(?:db|bin|wal)"')


def check_test_paths(sources: list[Path]) -> list[str]:
    """Tests must not create database files relative to the working directory."""
    errs = []
    for path in sources:
        rel = path.relative_to(ROOT).as_posix()
        for no, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if TEST_CWD_PATH.search(line):
                errs.append(f"{rel}:{no}: database path in cwd; use gv_test_make_temp_path")
    return errs


def main(argv: list[str]) -> int:
    """Check the given files, or every .c/.h under src/ and include/ plus the FFI."""
    if argv[1:]:
        paths = [Path(a).resolve() for a in argv[1:]]
    else:
        paths = sorted(p for d in SCAN_DIRS for p in (ROOT / d).rglob("*")
                       if p.suffix in (".c", ".h"))
    errs = [e for p in paths for e in check_file(p)]
    if not argv[1:]:
        errs += check_ffi_bindings(FFI_CDEF, sorted((ROOT / "src").rglob("*.c")))
        errs += check_test_paths(sorted((ROOT / "tests").rglob("*.c")))
    for e in errs:
        print(e)
    if errs:
        print(f"\n[FAIL] {len(errs)} source rule violation(s).")
        return 1
    print(f"[ok] {len(paths)} file(s) follow the source rules.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
