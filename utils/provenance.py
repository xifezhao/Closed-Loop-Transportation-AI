"""
Reproducibility provenance and artifact manifest utilities.
Records UTC timestamp, git commit/branch, Python/PyTorch/OS/hardware metadata,
and SHA-256 digests for all exported JSON/CSV experiment artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def _safe_git(args: List[str], cwd: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args], cwd=str(cwd), stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_provenance(repo_root: str | Path | None = None) -> Dict[str, Any]:
    """Collect runtime environment, hardware, and git provenance metadata."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    git_commit = _safe_git(["rev-parse", "HEAD"], root)
    git_short = _safe_git(["rev-parse", "--short", "HEAD"], root)
    git_branch = _safe_git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    git_dirty = bool(_safe_git(["status", "--porcelain"], root))

    torch_ver = "not_installed"
    cuda_available = False
    gpu_name = "none"
    try:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    numpy_ver = "not_installed"
    try:
        import numpy as np  # type: ignore

        numpy_ver = str(np.__version__)
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "commit": git_commit,
            "short_commit": git_short,
            "branch": git_branch,
            "dirty": git_dirty,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch_ver,
            "numpy": numpy_ver,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
        },
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance_manifest(
    outputs_dir: str | Path = "outputs",
    manifest_name: str = "provenance_manifest.json",
) -> Path:
    """Generate a SHA-256 + provenance manifest for all JSON/CSV files in outputs/."""
    root = Path(__file__).resolve().parent.parent
    out_path = Path(outputs_dir)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    artifacts: Dict[str, Dict[str, Any]] = {}
    for p in sorted(out_path.iterdir()):
        if p.is_file() and p.name != manifest_name and p.suffix in {".json", ".csv"}:
            artifacts[p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": _sha256(p),
            }

    manifest = {
        "manifest_version": "1.0",
        "provenance": collect_provenance(root),
        "artifacts": artifacts,
    }
    target = out_path / manifest_name
    with open(target, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return target


if __name__ == "__main__":
    p = write_provenance_manifest()
    print(f"Wrote provenance manifest to {p}")
