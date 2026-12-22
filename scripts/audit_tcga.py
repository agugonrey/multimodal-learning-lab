"""Inspect local files; never guess which object is the matrix or transpose it."""

import hashlib
import json
import os
from pathlib import Path

from multimodal_lab.data import audit_frame


def audit_local_data(folder):
    folder = Path(folder)
    paths = [folder / name for name in ("GE.RData", "METH.RData", "CNV.RData")]
    if not any(path.exists() for path in paths):
        return {"status": "no_local_data", "directory": str(folder),
                "next_step": "Download version 1 files as described in data/README.md"}
    try:
        import pyreadr
    except ImportError:
        return {"status": "reader_not_installed", "next_step": "python -m pip install -e '.[tcga]'"}
    result = {}
    for path in paths:
        if not path.exists():
            result[path.name] = {"status": "missing"}
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        entry = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
        try:
            objects = pyreadr.read_r(str(path))
            entry["objects"] = {}
            for key, obj in objects.items():
                entry["objects"][str(key)] = audit_frame(obj) if hasattr(obj, "select_dtypes") else {
                    "type": type(obj).__name__, "shape": list(getattr(obj, "shape", ()))
                }
        except Exception as exc:
            entry["read_error"] = f"{type(exc).__name__}: {exc}"
        result[path.name] = entry
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    folder = os.environ.get("TCGA_DATA_DIR", root / "data" / "raw")
    print(json.dumps(audit_local_data(folder), indent=2))
