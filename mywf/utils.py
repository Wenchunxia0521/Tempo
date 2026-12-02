"""Minimal utilities: atomic I/O, SHA-256, reproducibility, JSON helpers."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Atomic file / directory helpers
# ---------------------------------------------------------------------------

@contextmanager
def atomic_file(target: str | Path):
    """Write to a temp file then atomically replace the target."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".tmp", prefix=".", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        yield tmp_path
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_output_directory(target: str | Path):
    """Write into a staging directory, atomically rename to target on success."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(suffix=".tmp", prefix=".", dir=target.parent))
    try:
        yield staging
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}")
        staging.rename(target)
    except BaseException:
        if staging.exists():
            _rmtree(staging)
        raise


def _rmtree(path: Path) -> None:
    for child in path.iterdir():
        if child.is_dir():
            _rmtree(child)
        else:
            child.unlink()
    path.rmdir()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path) as staging:
        staging.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# SHA-256 helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, indent=None, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

DEFAULT_SEED = 2026


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int, seed: int = DEFAULT_SEED) -> None:
    del worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _git_value(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _source_files(repo_root: Path) -> list[Path]:
    files: set[Path] = set()
    for filename in ("run.py", "requirements.txt"):
        path = repo_root / filename
        if path.is_file():
            files.add(path)
    for directory in ("mywf", "baseline", "Holmes/exp", "Holmes/WFlib"):
        root = repo_root / directory
        if root.is_dir():
            files.update(path for path in root.rglob("*.py") if path.is_file())
    return sorted(files, key=lambda path: path.relative_to(repo_root).as_posix())


def collect_code_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Identify the exact source snapshot used to start an experiment."""
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    source_files = _source_files(root)
    digest = hashlib.sha256()
    for path in source_files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")

    commit = _git_value(root, "rev-parse", "HEAD")
    status = _git_value(root, "status", "--porcelain", "--untracked-files=all")
    return {
        "git_commit": commit,
        "git_branch": _git_value(root, "branch", "--show-current"),
        "git_dirty": None if commit is None else bool(status),
        "git_remote": _git_value(root, "remote", "get-url", "origin"),
        "source_tree_sha256": digest.hexdigest(),
        "source_file_count": len(source_files),
    }


def collect_environment(repo_root: str | Path | None = None) -> dict[str, Any]:
    import sys, platform
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "code_provenance": collect_code_provenance(repo_root),
    }
