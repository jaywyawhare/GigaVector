"""Runs every Python example of the documentation, file by file, in the order a reader meets them.

The examples of one file share their variables. ``<!-- not run: reason -->`` on the line above a fence
skips an example that needs something a test machine lacks.
"""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["README.md", "python/README.md", "docs/index.md", "docs/usage.md", "docs/python_bindings.md",
         "docs/api_reference.md", "docs/api_keys_required.md"]
FENCE = re.compile(r"^(?P<skip><!-- not run: [^\n]+ -->\n)?```python\n(?P<code>.*?)^```$", re.M | re.S)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def script(text: str) -> tuple[str, int]:
    """The examples of a page as one program whose line numbers match the page, and how many it runs."""
    lines = [""] * (text.count("\n") + 1)
    count = 0
    for match in FENCE.finditer(text):
        if match["skip"]:
            continue
        at = text.count("\n", 0, match.start("code"))
        code = match["code"].splitlines()
        lines[at:at + len(code)] = code
        count += 1
    return "\n".join(lines), count


@unittest.skipUnless((ROOT / "docs").is_dir(), "the documentation is not part of this checkout")
class DocumentationTests(unittest.TestCase):
    def test_examples_run(self) -> None:
        for name in FILES:
            with self.subTest(page=name), tempfile.TemporaryDirectory() as tmp:
                code, count = script((ROOT / name).read_text(encoding="utf-8"))
                if not count:
                    continue
                code = re.sub(r"\b6969\b", lambda _: str(free_port()), code)
                program = f"import sys\nexec(compile(sys.stdin.read(), {name!r}, 'exec'), {{'__name__': '__main__'}})"
                env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
                run = subprocess.run([sys.executable, "-c", program], input=code, cwd=tmp, env=env,
                                     capture_output=True, text=True, timeout=120)
                self.assertEqual(run.returncode, 0, run.stderr[-3000:])

    def test_the_runner_finds_examples(self) -> None:
        page = "a\n```python\nx = 1\n```\n<!-- not run: no network -->\n```python\n1 / 0\n```\n"
        self.assertEqual(script(page), ("\n\nx = 1\n\n\n\n\n\n", 1))


if __name__ == "__main__":
    unittest.main()
