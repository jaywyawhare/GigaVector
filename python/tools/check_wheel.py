"""Fail when the installed gigavector wheel lacks HTTP or TLS, or cannot search or read a certificate bundle."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import gigavector
from gigavector import Database, IndexType, ObjectStore, build_features

REQUIRED = {"curl", "openssl", "zlib"}


def main() -> int:
    where = Path(gigavector.__file__).resolve()
    print(f"gigavector {gigavector.__version__} from {where.parent}: {', '.join(sorted(build_features()))}")
    if "site-packages" not in where.parts:
        print("FAIL: this is not an installed wheel")
        return 1
    if "gigavector._ffi_abi" not in sys.modules:
        print("FAIL: the wheel has no compiled bindings; every import parses them")
        return 1
    missing = REQUIRED - build_features()
    if missing:
        print(f"FAIL: the library was built without {', '.join(sorted(missing))}")
        return 1
    with Database.open(None, 4, IndexType.HNSW) as db:
        db.add_vector([1.0, 0.0, 0.0, 0.0], id="a")
        assert db.search([1.0, 0.0, 0.0, 0.0], k=1)[0].point_id == "a"
    ObjectStore.s3("bucket", access_key_id="k", secret_access_key="s").close()
    if sys.platform == "linux":
        linked = subprocess.run(["ldd", str(where.parent / "libGigaVector.so")], capture_output=True, text=True).stdout
        if "not found" in linked:
            print(f"FAIL: unresolved libraries\n{linked}")
            return 1
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "db.gvdb")
        with Database.open(path, 4, IndexType.FLAT) as db:
            db.add_vector([0.0, 1.0, 0.0, 0.0])
        with Database.open(path, 4, IndexType.FLAT) as db:
            assert db.count == 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
