"""Internal: exceptions shared by every module, and the C library's reason for them."""
from __future__ import annotations

from ._ffi import ffi, lib


class GigaVectorError(RuntimeError):
    """An operation the C library refused; the message carries its reason when it gave one."""

    retryable = True


def _reason(message: str) -> str:
    """``message`` with the errors the C library logged on this thread since they were last cleared."""
    text = ffi.string(lib.gv_last_error()).decode("utf-8", "replace")
    lib.gv_last_error_clear()
    return f"{message}: {text}" if text else message
