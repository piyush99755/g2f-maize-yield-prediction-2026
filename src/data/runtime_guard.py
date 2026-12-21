"""Resource-constrained execution configuration and pre-flight hardware guard.

Provides live internal-drive disk, optional external-drive disk, RAM, process
RSS/peak working set, and GPU memory measurement; enforces configurable safety
reserves (at least 1.5 GiB internal disk and 1.0 GiB available RAM under
temporary resource-constrained mode); limits numerical thread counts; and
resolves cache paths via configuration so external storage can be enabled later
without rewriting core pipeline code.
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
    internal_disk_free_mb: float | None = None
    internal_disk_total_mb: float | None = None
    process_rss_mb: float | None = None
    process_peak_rss_mb: float | None = None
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


def apply_thread_limits(cfg: dict[str, Any] | None = None) -> int:
    """Set numerical library thread-count environment variables conservatively."""
    runtime_cfg = cfg if cfg is not None else load_runtime_config()
    max_threads = int(runtime_cfg.get("compute", {}).get("max_num_threads", 4))
    if max_threads < 1:
        raise ValueError(f"max_num_threads must be >= 1, got {max_threads}")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(max_threads)
    return max_threads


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


def measure_process_memory_mb() -> tuple[float | None, float | None]:
    """Return (current_rss_mb, peak_rss_mb) for the current Python process."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        proc_handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc_handle, ctypes.byref(counters), counters.cb):
            return (
                round(counters.WorkingSetSize / (1024 * 1024), 2),
                round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
            )
        return (None, None)

    try:
        import resource  # POSIX fallback

        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (None, round(peak_kb / 1024.0, 2))
    except ImportError:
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


def _existing_ancestor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    return cur


def _internal_system_path(project_root: Path | None = None) -> Path:
    """Return a path anchored on the internal OS/system drive."""
    if os.name == "nt":
        sys_drive = os.environ.get("SystemDrive")
        if sys_drive:
            return Path(sys_drive + "\\")
    return (project_root or Path.cwd()).resolve()


def measure_system_resources(
    target_path: Path | None = None,
    project_root: Path | None = None,
    query_gpu: bool = True,
) -> ResourceSnapshot:
    """Measure live free disk (target + internal system drive), RAM, process RSS, and GPU VRAM."""
    check_path = _existing_ancestor(target_path or project_root or Path.cwd())
    usage = shutil.disk_usage(check_path)

    internal_path = _existing_ancestor(_internal_system_path(project_root=project_root))
    int_usage = shutil.disk_usage(internal_path)

    ram_free, ram_total = _measure_ram_mb()
    rss_now, rss_peak = measure_process_memory_mb()
    gpu_name, gpu_free, gpu_total = _measure_gpu_mb() if query_gpu else (None, None, None)
    return ResourceSnapshot(
        disk_free_mb=round(usage.free / (1024 * 1024), 2),
        disk_total_mb=round(usage.total / (1024 * 1024), 2),
        ram_free_mb=round(ram_free, 2) if ram_free is not None else None,
        ram_total_mb=round(ram_total, 2) if ram_total is not None else None,
        internal_disk_free_mb=round(int_usage.free / (1024 * 1024), 2),
        internal_disk_total_mb=round(int_usage.total / (1024 * 1024), 2),
        process_rss_mb=rss_now,
        process_peak_rss_mb=rss_peak,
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
    target_path: Path | None = None,
    project_root: Path | None = None,
    task_name: str = "computational_task",
) -> ResourceSnapshot:
    """Verify estimated RAM and disk fit within live resources + safety reserves.

    Always checks the internal system drive when
    `resource_guards.always_check_internal_system_drive` is true, even if an
    external storage target path is configured. Raises ResourceConstraintError
    if available resources are insufficient or system stability reserves would
    be breached.
    """
    runtime_cfg = cfg if cfg is not None else load_runtime_config(project_root=project_root)
    guards = runtime_cfg["resource_guards"]
    snap = (
        snapshot
        if snapshot is not None
        else measure_system_resources(target_path=target_path, project_root=project_root, query_gpu=False)
    )

    hard_disk_floor = float(guards.get("hard_stop_free_disk_mb", 1536))
    disk_margin = float(guards.get("min_free_disk_margin_mb", 1536))
    external_disk_margin = float(guards.get("min_free_external_disk_margin_mb", disk_margin))
    ram_margin = float(guards.get("min_free_ram_margin_mb", 1024))
    check_internal = bool(guards.get("always_check_internal_system_drive", True))

    # Determine whether target_path resides on a distinct drive/volume from internal system drive
    is_external_target = False
    if target_path is not None:
        tgt_anchor = _existing_ancestor(target_path).anchor.lower()
        int_anchor = _existing_ancestor(_internal_system_path(project_root=project_root)).anchor.lower()
        if tgt_anchor and int_anchor and tgt_anchor != int_anchor:
            is_external_target = True

    active_disk_margin = external_disk_margin if is_external_target else disk_margin
    active_disk_floor = external_disk_margin if is_external_target else hard_disk_floor
    drive_label = "external target drive" if is_external_target else "target drive"
    floor_label = "external reserve floor" if is_external_target else "hard stop floor"

    reasons: list[str] = []
    if snap.disk_free_mb < active_disk_floor:
        reasons.append(
            f"{drive_label} free disk ({snap.disk_free_mb:.1f} MiB) is below {floor_label} ({active_disk_floor:.1f} MiB)"
        )
    if (snap.disk_free_mb - estimated_disk_mb) < active_disk_margin:
        reasons.append(
            f"{drive_label} post-write free disk ({snap.disk_free_mb - estimated_disk_mb:.1f} MiB after "
            f"{estimated_disk_mb:.1f} MiB write) < safety reserve ({active_disk_margin:.1f} MiB)"
        )

    if check_internal and snap.internal_disk_free_mb is not None:
        if snap.internal_disk_free_mb < hard_disk_floor:
            reasons.append(
                f"internal system drive free disk ({snap.internal_disk_free_mb:.1f} MiB) is below "
                f"internal safety reserve ({hard_disk_floor:.1f} MiB)"
            )

    if snap.ram_free_mb is not None and (snap.ram_free_mb - estimated_ram_mb) < ram_margin:
        reasons.append(
            f"estimated peak RAM ({estimated_ram_mb:.1f} MiB) leaves {snap.ram_free_mb - estimated_ram_mb:.1f} MiB "
            f"< RAM safety reserve ({ram_margin:.1f} MiB)"
        )

    if reasons and guards.get("abort_on_insufficient_resources", True):
        raise ResourceConstraintError(
            f"Stopping {task_name!r} to protect system stability: " + "; ".join(reasons)
        )
    return snap
