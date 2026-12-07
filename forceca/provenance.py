"""Unique, reproducible output locations and provenance records.

Every output directory is named by a readable summary plus a short hash of ALL the
settings that affect its contents (the system name excluded: one file per system
inside). The full settings are written to settings.json in the directory, and each
computed result gets a <prefix>.provenance.json with inputs, code and library versions.
"""
import datetime
import hashlib
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent


def settings_hash(settings: dict, n: int = 8) -> str:
    blob = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:n]


def output_prefix(readable: str, params: dict, root: str | Path = ".") -> str:
    """Return '<root>/<readable>_<hash>/<system>' for params containing 'system'."""
    settings = {k: v for k, v in params.items() if k != "system"}
    directory = Path(root) / f"{readable}_{settings_hash(settings)}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "settings.json"
    text = json.dumps(settings, sort_keys=True, indent=2, default=str)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(text):
            raise RuntimeError(f"{path} holds different settings (hash collision?)")
    else:
        path.write_text(text + "\n")
    return str(directory / params["system"])


def fingerprint(path) -> Optional[dict]:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "missing": True}
    st = p.stat()
    return {"path": str(p.resolve()), "size": st.st_size,
            "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat()}


def _code_version() -> dict:
    info = {}
    try:
        out = lambda *a: subprocess.run(["git", "-C", str(PACKAGE_DIR), *a], check=True,
                                        capture_output=True, text=True).stdout.strip()
        info["git_commit"] = out("rev-parse", "HEAD")
        info["git_dirty"] = bool(out("status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError):
        pass
    # Always record a hash of the package source, so edits are traceable without git
    h = hashlib.sha1()
    for f in sorted(PACKAGE_DIR.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    info["source_sha1"] = h.hexdigest()[:12]
    return info


def _library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "MDAnalysis", "deeptime", "torch", "torch_pca"):
        mod = sys.modules.get(name)
        if mod is not None:
            versions[name] = getattr(mod, "__version__", "unknown")
    return versions


def collect(params: dict, inputs: Iterable, extra: Optional[dict] = None) -> dict:
    record = {
        "params": params,
        "inputs": [fingerprint(p) for p in inputs if p is not None],
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "argv": sys.argv,
        "code": _code_version(),
        "libraries": _library_versions(),
    }
    if extra:
        record.update(extra)
    return record


def write(prefix: str, record: dict, suffix: str = "provenance") -> None:
    Path(f"{prefix}.{suffix}.json").write_text(
        json.dumps(record, indent=2, default=str) + "\n")


def inputs_changed(record: dict, inputs: Iterable) -> bool:
    """True if any input file differs (size or mtime) from what a record saw."""
    current = [fingerprint(p) for p in inputs if p is not None]
    old = record.get("inputs")
    return old is not None and old != current


def read(prefix: str, suffix: str = "provenance") -> Optional[dict]:
    path = Path(f"{prefix}.{suffix}.json")
    return json.loads(path.read_text()) if path.exists() else None
