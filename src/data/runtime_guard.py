"""Resource-constrained execution configuration and pre-flight hardware guard.

Provides live disk, RAM, and GPU memory measurement, peak resource budget
validation before running computational experiments, and config-driven cache
path resolution so persistent caching and external storage can be enabled later
via configs/runtime_config.json without rewriting core pipeline code.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_RUNTIME_CONFIG_REL_PATH = Path("configs") / "runtime_config.json"


class ResourceConstraintError(RuntimeError):
    """Raised when live system resources are insufficient for a planned task."""


@dataclass(frozen=True)
class ResourceSnapshot:
    """Point-in-time local hardware availability."""

    disk_free_mb: float
    disk_total_mb: float
    ram_free_mb: float | None
    ram_total_mb: float | None
    gpu_name: str | None = None
    gpu_free_mb: float | None = None
    gpu_total_mb: float | None = None


def find_project_root(start: Path | None = None) -> Path:
    """Locate repository root containing configs/runtime_config.json."""
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / DEFAULT_RUNTIME_CONFIG_REL_PATH).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate project root containing {DEFAULT_RUNTIME_CONFIG_REL_PATH.as_posix()}."
    )


def load_runtime_config(
    project_root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Load and validate configs/runtime_config.json."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    cfg_file = config_path.resolve() if config_path is not None else (root / DEFAULT_RUNTIME_CONFIG_REL_PATH)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Runtime config not found: {cfg_file}")

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    for section in ("compute", "storage", "resource_guards"):
        if section not in cfg:
            raise ValueError(f"Missing required runtime config section: {section!r}")
    return cfg


def _measure_ram_mb() -> tuple[float | None, float | None]:
    """Return (free_ram_mb, total_ram_mb) using stdlib OS APIs (zero extra deps)."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return (
                mem.ullAvailPhys / (1024 * 1024),
                mem.ullTotalPhys / (1024 * 1024),
            )
        return (None, None)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, float] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
                vals[parts[0]] = float(parts[1]) / 1024.0
        return (vals.get("MemAvailable:"), vals.get("MemTotal:"))
    return (None, None)


def _measure_gpu_mb() -> tuple[str | None, float | None, float | None]:
    """Query GPU name and free/total VRAM via nvidia-smi if available."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                return (parts[0], float(parts[1]), float(parts[2]))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return (None, None, None)


def measure_system_resources(
    target_path: Path | None = None,
    query_gpu: bool = True,
) -> ResourceSnapshot:
    """Measure live free disk, available RAM, and optional GPU VRAM."""
    check_path = (target_path or Path.cwd()).resolve()
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    ram_free, ram_total = _measure_ram_mb()
    gpu_name, gpu_free, gpu_total = _measure_gpu_mb() if query_gpu else (None, None, None)
    return ResourceSnapshot(
        disk_free_mb=round(usage.free / (1024 * 1024), 2),
        disk_total_mb=round(usage.total / (1024 * 1024), 2),
        ram_free_mb=round(ram_free, 2) if ram_free is not None else None,
        ram_total_mb=round(ram_total, 2) if ram_total is not None else None,
        gpu_name=gpu_name,
        gpu_free_mb=round(gpu_free, 2) if gpu_free is not None else None,
        gpu_total_mb=round(gpu_total, 2) if gpu_total is not None else None,
    )


def resolve_cache_dir(
    cfg: dict[str, Any],
    project_root: Path | None = None,
) -> Path | None:
    """Resolve persistent cache directory from config, or None when caching is disabled.

    When an external HDD arrives, setting `storage.use_persistent_cache = true`
    and `storage.external_storage_root = "<drive>/..."` enables external
    caching automatically with zero pipeline code rewrites.
    """
    storage = cfg.get("storage", {})
    if not storage.get("use_persistent_cache", False):
        return None
    ext_root = storage.get("external_storage_root")
    if ext_root:
        return Path(ext_root) / "cache"
    root = project_root.resolve() if project_root is not None else find_project_root()
    return root / storage.get("local_cache_subdir", "data/processed/cache")


def check_resource_budget(
    estimated_ram_mb: float,
    estimated_disk_mb: float,
    cfg: dict[str, Any] | None = None,
    snapshot: ResourceSnapshot | None = None,
    task_name: str = "computational_task",
) -> ResourceSnapshot:
    """Verify estimated RAM and disk fit within live resources + safety margins.

    Raises ResourceConstraintError if available resources are insufficient or
    system stability margins would be breached.
    """
    runtime_cfg = cfg if cfg is not None else load_runtime_config()
    guards = runtime_cfg["resource_guards"]
    snap = snapshot if snapshot is not None else measure_system_resources(query_gpu=False)

    hard_disk_floor = float(guards.get("hard_stop_free_disk_mb", 512))
    disk_margin = float(guards.get("min_free_disk_margin_mb", 512))
    ram_margin = float(guards.get("min_free_ram_margin_mb", 512))

    reasons: list[str] = []
    if snap.disk_free_mb < hard_disk_floor:
        reasons.append(
            f"free disk ({snap.disk_free_mb:.1f} MB) is below hard stop floor ({hard_disk_floor:.1f} MB)"
        )
    if (snap.disk_free_mb - estimated_disk_mb) < disk_margin:
        reasons.append(
            f"estimated disk write ({estimated_disk_mb:.1f} MB) leaves {snap.disk_free_mb - estimated_disk_mb:.1f} MB "
            f"< safety margin ({disk_margin:.1f} MB)"
        )
    if snap.ram_free_mb is not None and (snap.ram_free_mb - estimated_ram_mb) < ram_margin:
        reasons.append(
            f"estimated peak RAM ({estimated_ram_mb:.1f} MB) leaves {snap.ram_free_mb - estimated_ram_mb:.1f} MB "
            f"< safety margin ({ram_margin:.1f} MB)"
        )

    if reasons and guards.get("abort_on_insufficient_resources", True):
        raise ResourceConstraintError(
            f"Stopping {task_name!r} to protect system stability: " + "; ".join(reasons)
        )
    return snap
