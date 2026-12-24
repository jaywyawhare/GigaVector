"""Compile the cffi declarations of _ffi.py into _ffi_abi.py, which loads without parsing C."""
from __future__ import annotations

import ast
import sys
import zlib
from pathlib import Path

from cffi import FFI


def cdef_text(source: Path) -> str:
    """The CDEF string of ``_ffi.py``, read without importing it: that would load the library."""
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CDEF":
            return ast.literal_eval(node.value)
    raise ValueError(f"no CDEF in {source}")


def build(package: Path, out: Path) -> None:
    """Write the compiled form of ``package/_ffi.py`` to ``out``."""
    cdef = cdef_text(package / "_ffi.py")
    ffi = FFI()
    ffi.cdef(cdef)
    ffi.set_source("gigavector._ffi_abi", None)
    ffi.emit_python_code(str(out))
    with open(out, "a", encoding="utf-8") as f:
        f.write(f"CDEF_CRC = {zlib.crc32(cdef.encode())}\n")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent / "src" / "gigavector"
    build(here, Path(sys.argv[1]) if len(sys.argv) > 1 else here / "_ffi_abi.py")
