"""Unittest runner with live output; a suite past its time limit dumps every thread's stack and aborts."""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import unittest

_WATCHDOG = int(os.environ.get("GV_TEST_WATCHDOG_SECONDS", "480"))
_SHUTDOWN_WATCHDOG = 60


def main() -> int:
    faulthandler.enable()
    faulthandler.dump_traceback_later(_WATCHDOG, exit=True)
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=here)
        runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout, buffer=False)
        result = runner.run(suite)
        return 0 if result.wasSuccessful() else 1
    finally:
        faulthandler.cancel_dump_traceback_later()


def _exit_watchdog(code: int) -> None:
    """Dump every thread and force the exit code if interpreter shutdown hangs."""
    print("FAILED: interpreter shutdown hung", flush=True)
    faulthandler.dump_traceback(all_threads=True)
    os._exit(code if code else 3)


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    timer = threading.Timer(_SHUTDOWN_WATCHDOG, _exit_watchdog, args=(rc,))
    timer.daemon = True
    timer.start()
    sys.exit(rc)
