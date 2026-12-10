"""Load an experiment configuration (TOML)."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def load(path: str | Path) -> dict:
    path = Path(path)
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    cfg["_path"] = str(path.resolve())
    for section in ("target", "tasks", "partition", "model", "budget", "output"):
        cfg.setdefault(section, {})
    return cfg


def repo_dir(cfg: dict) -> Path:
    """Clone of the target, shared by every config that names the same URL."""
    name = cfg["target"]["url"].rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    return Path(cfg["output"].get("work_dir", "work")) / "repos" / name


def prepared_dir(cfg: dict, snapshot_sha: str | None = None) -> Path:
    """Directory holding the clone, snapshot, views and tasks for this target."""
    base = Path(cfg["output"].get("work_dir", "work")) / cfg["target"]["name"]
    if snapshot_sha is None:
        return base
    scheme = cfg["partition"].get("scheme", "role")
    return base / f"{snapshot_sha[:12]}-{scheme}"
