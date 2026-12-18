"""Run provenance.

Campaign rule 3: every experiment writes a CSV *and* a JSON manifest recording
git SHA, seed, split id, row counts, wall-clock, GPU model and library
versions, plus the exact config dict. A result without a manifest does not
exist -- so ``write_manifest`` is the only sanctioned way to finish a run.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=20, check=False
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def git_provenance() -> dict[str, Any]:
    sha = _run(["git", "rev-parse", "HEAD"])
    dirty = _run(["git", "status", "--porcelain"])
    return {
        "sha": sha,
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(dirty),
        # Record *which* files are dirty: a result produced from an uncommitted
        # tree is only reproducible if we know what differed.
        # ``git status --porcelain`` emits "XY path", and the status field is
        # two columns wide even when the first is a space. ``_run`` strips the
        # whole captured string, which removes that leading space from the
        # FIRST line only -- so a fixed ``line[3:]`` silently ate one
        # character of one path per manifest, and the provenance recorded
        # "evision2/STATUS.md" as a dirty file. Match the status field instead
        # of counting characters.
        "dirty_files": sorted(
            re.sub(r"^[ MADRCU?!]{1,2}\s+", "", line)
            for line in (dirty or "").splitlines() if line.strip()
        )[:200],
    }


def library_versions() -> dict[str, str | None]:
    mods = [
        "numpy",
        "pandas",
        "pyarrow",
        "sklearn",
        "scipy",
        "torch",
        "transformers",
        "rdkit",
        "lightgbm",
    ]
    out: dict[str, str | None] = {"python": sys.version.split()[0]}
    for m in mods:
        try:
            out[m] = getattr(__import__(m), "__version__", "unknown")
        except Exception:
            out[m] = None
    return out


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
            props = torch.cuda.get_device_properties(0)
            info["gpu_total_mem_mb"] = round(props.total_memory / 1e6)
            info["bf16_supported"] = torch.cuda.is_bf16_supported()
    except Exception as exc:  # pragma: no cover - torch optional for CPU audits
        info["torch_error"] = str(exc)
    smi = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    if smi:
        info["nvidia_smi"] = smi
    return info


@dataclass
class RunManifest:
    """Accumulates provenance across a run, then writes it atomically."""

    exp_id: str
    run_id: str
    config: dict[str, Any]
    seed: int
    split_id: str
    variant: str = "FULL"
    note: str = ""
    row_counts: dict[str, int] = field(default_factory=dict)
    prevalence: dict[str, float] = field(default_factory=dict)
    epoch_metrics: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    _t0: float = field(default_factory=time.time, repr=False)

    def log_epoch(self, **kw: Any) -> None:
        """Record per-epoch val metrics so learning curves stay reconstructible."""
        self.epoch_metrics.append({"wall_clock_s": round(time.time() - self._t0, 2), **kw})

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "run_id": self.run_id,
            "variant": self.variant,
            "note": self.note,
            "seed": self.seed,
            "split_id": self.split_id,
            "row_counts": self.row_counts,
            "prevalence": self.prevalence,
            "wall_clock_s": round(time.time() - self._t0, 2),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git": git_provenance(),
            "libraries": library_versions(),
            "hardware": hardware(),
            "config": self.config,
            "epoch_metrics": self.epoch_metrics,
            "extra": self.extra,
        }

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)
        tmp.replace(path)
        return path
