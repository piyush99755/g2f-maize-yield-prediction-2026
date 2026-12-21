"""Safe external storage integration, boundary enforcement, and copy-only migration.

Supports a dedicated external project storage directory (e.g., ``<DRIVE>:/G2F_ML_Storage``)
configured via Gitignored ``configs/local_storage.json`` or environment variable
``G2F_EXTERNAL_STORAGE_ROOT``. Zero drive letters or personal paths are hardcoded in code.

Key guarantees:
  - Never falls back silently to the internal drive when external storage is configured
    and unavailable (raises ``ExternalStorageUnavailableError``).
  - Never writes outside the designated project storage directory
    (raises ``StorageBoundaryError``).
  - Never enables unrestricted persistent caching; enforces explicit enablement and
    configurable ``max_cache_size_mb`` budgets (raises ``CacheBudgetExceededError``).
  - Never deletes source files during migration and never extracts compressed 400k VCFs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from src.data.runtime_guard import (
    ResourceConstraintError,
    check_resource_budget,
    find_project_root,
    load_runtime_config,
)

EXTERNAL_STORAGE_SUBDIRS: tuple[str, ...] = (
    "raw",
    "processed",
    "cache",
    "kernels",
    "models",
    "experiments",
    "submissions",
    "backups",
)

DEFAULT_LOCAL_STORAGE_CONFIG_REL_PATH = Path("configs") / "local_storage.json"


class ExternalStorageUnavailableError(RuntimeError):
    """Raised when configured external storage is disconnected, missing, or inaccessible."""


class StorageBoundaryError(RuntimeError):
    """Raised when a path escapes the designated project storage root directory."""


class CacheBudgetExceededError(RuntimeError):
    """Raised when a planned cache write would exceed the configured cache size budget."""


def load_effective_storage_config(
    project_root: Path | None = None,
    runtime_config_path: Path | None = None,
    local_config_path: Path | None = None,
) -> dict[str, Any]:
    """Combine tracked runtime storage policy with optional Gitignored local overrides.

    Precedence (lowest -> highest):
      1. ``configs/runtime_config.json`` (tracked policy defaults)
      2. ``configs/local_storage.json`` (Gitignored machine-specific overrides, if present)
      3. Environment variable ``G2F_EXTERNAL_STORAGE_ROOT`` (if set and non-empty)
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    rt_cfg = load_runtime_config(project_root=root, config_path=runtime_config_path)
    storage = dict(rt_cfg.get("storage", {}))
    guards = dict(rt_cfg.get("resource_guards", {}))

    local_rel = Path(storage.get("local_storage_config_path", DEFAULT_LOCAL_STORAGE_CONFIG_REL_PATH))
    local_file = local_config_path.resolve() if local_config_path is not None else (root / local_rel)

    effective: dict[str, Any] = {
        "external_storage_enabled": bool(storage.get("external_storage_root")),
        "external_storage_root": storage.get("external_storage_root"),
        "use_external_raw_data": False,
        "use_persistent_cache": bool(storage.get("use_persistent_cache", False)),
        "max_cache_size_mb": float(storage.get("max_cache_size_mb", 2048.0)),
        "min_free_external_disk_margin_mb": float(guards.get("min_free_external_disk_margin_mb", 5120.0)),
        "require_external_drive_when_configured": bool(
            storage.get("require_external_drive_when_configured", True)
        ),
        "allow_silent_fallback_to_internal": bool(storage.get("allow_silent_fallback_to_internal", False)),
        "local_config_loaded": False,
        "local_config_path": str(local_file),
    }

    if local_file.is_file():
        local_data = json.loads(local_file.read_text(encoding="utf-8"))
        if not isinstance(local_data, dict):
            raise ValueError(f"Local storage config must be a JSON object: {local_file}")
        for key in (
            "external_storage_enabled",
            "external_storage_root",
            "use_external_raw_data",
            "use_persistent_cache",
            "max_cache_size_mb",
            "min_free_external_disk_margin_mb",
        ):
            if key in local_data:
                effective[key] = local_data[key]
        effective["local_config_loaded"] = True

    env_var = str(storage.get("external_storage_env_var", "G2F_EXTERNAL_STORAGE_ROOT"))
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        effective["external_storage_enabled"] = True
        effective["external_storage_root"] = env_val

    return effective


def ensure_within_storage_root(candidate_path: Path, storage_root: Path) -> Path:
    """Resolve and verify ``candidate_path`` resides strictly inside ``storage_root``."""
    resolved_root = storage_root.resolve()
    resolved_target = candidate_path.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise StorageBoundaryError(
            f"Refusing path outside designated project storage root: "
            f"target={resolved_target}, storage_root={resolved_root}"
        ) from exc
    return resolved_target


def resolve_external_storage_root(
    effective_cfg: dict[str, Any] | None = None,
    *,
    project_root: Path | None = None,
    require_exists: bool = True,
) -> Path | None:
    """Return configured external storage root Path, or None if external storage is disabled.

    Never falls back silently when external storage is enabled/configured but missing.
    """
    cfg = (
        effective_cfg
        if effective_cfg is not None
        else load_effective_storage_config(project_root=project_root)
    )
    if not cfg.get("external_storage_enabled", False):
        return None
    raw_root = cfg.get("external_storage_root")
    if not raw_root or not str(raw_root).strip():
        raise ExternalStorageUnavailableError(
            "External storage is enabled in configuration, but 'external_storage_root' is empty."
        )
    ext_root = Path(str(raw_root)).resolve()
    if require_exists:
        # Check drive anchor existence explicitly (critical on Windows for disconnected USB drives)
        anchor = Path(ext_root.anchor) if ext_root.anchor else ext_root
        if not anchor.exists():
            raise ExternalStorageUnavailableError(
                f"Configured external storage drive is unavailable or disconnected: {anchor} "
                f"(expected root: {ext_root}). Silent fallback to internal storage is prohibited."
            )
        if not ext_root.is_dir():
            raise ExternalStorageUnavailableError(
                f"Configured external storage directory does not exist: {ext_root}. "
                "Silent fallback to internal storage is prohibited."
            )
    return ext_root


def initialize_external_storage_layout(
    storage_root: Path,
    *,
    subdirs: tuple[str, ...] = EXTERNAL_STORAGE_SUBDIRS,
) -> dict[str, Path]:
    """Create the standardized G2F_ML_Storage subdirectory layout safely inside ``storage_root``.

    Verifies the parent drive/anchor is mounted and every subdirectory resolves strictly
    within ``storage_root``. Never formats, deletes, or modifies existing files.
    """
    resolved_root = storage_root.resolve()
    anchor = Path(resolved_root.anchor) if resolved_root.anchor else resolved_root
    if not anchor.exists():
        raise ExternalStorageUnavailableError(
            f"Cannot initialize external storage: drive/anchor {anchor} is unavailable."
        )
    resolved_root.mkdir(parents=True, exist_ok=True)
    layout: dict[str, Path] = {"root": resolved_root}
    for name in subdirs:
        if "/" in name or "\\" in name or name in ("", ".", ".."):
            raise StorageBoundaryError(f"Invalid storage subdirectory name: {name!r}")
        sub_path = ensure_within_storage_root(resolved_root / name, resolved_root)
        sub_path.mkdir(parents=True, exist_ok=True)
        layout[name] = sub_path
    return layout


def directory_size_bytes(directory: Path) -> int:
    """Calculate total file size in bytes beneath ``directory`` (0 if missing)."""
    if not directory.is_dir():
        return 0
    total = 0
    for p in directory.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def check_cache_budget(
    cache_dir: Path,
    planned_write_mb: float,
    *,
    storage_root: Path,
    max_cache_size_mb: float,
) -> dict[str, float]:
    """Enforce storage boundary and explicit disk budget before writing to persistent cache."""
    if planned_write_mb < 0.0:
        raise ValueError(f"planned_write_mb must be non-negative, got {planned_write_mb}")
    if max_cache_size_mb <= 0.0:
        raise ValueError(f"max_cache_size_mb must be strictly positive, got {max_cache_size_mb}")
    safe_dir = ensure_within_storage_root(cache_dir, storage_root)
    current_mb = directory_size_bytes(safe_dir) / (1024 * 1024)
    projected_mb = current_mb + planned_write_mb
    if projected_mb > max_cache_size_mb:
        raise CacheBudgetExceededError(
            f"Cache write ({planned_write_mb:.2f} MiB) into {safe_dir} would reach "
            f"{projected_mb:.2f} MiB, exceeding configured budget ({max_cache_size_mb:.2f} MiB)."
        )
    return {
        "current_cache_mb": round(current_mb, 3),
        "planned_write_mb": round(planned_write_mb, 3),
        "projected_cache_mb": round(projected_mb, 3),
        "max_cache_size_mb": round(max_cache_size_mb, 3),
    }


def resolve_safe_cache_dir(
    effective_cfg: dict[str, Any] | None = None,
    *,
    project_root: Path | None = None,
    planned_write_mb: float = 0.0,
) -> Path | None:
    """Resolve explicit cache directory under external (or local) root, enforcing cache budget.

    Returns None when ``use_persistent_cache`` is False (default).
    """
    cfg = (
        effective_cfg
        if effective_cfg is not None
        else load_effective_storage_config(project_root=project_root)
    )
    if not cfg.get("use_persistent_cache", False):
        return None

    ext_root = resolve_external_storage_root(cfg, project_root=project_root, require_exists=True)
    if ext_root is not None:
        base_root = ext_root
        cache_dir = ensure_within_storage_root(ext_root / "cache", ext_root)
    else:
        root = project_root.resolve() if project_root is not None else find_project_root()
        base_root = root
        cache_dir = ensure_within_storage_root(root / "data" / "processed" / "cache", root)

    if planned_write_mb > 0.0:
        check_cache_budget(
            cache_dir,
            planned_write_mb,
            storage_root=base_root,
            max_cache_size_mb=float(cfg.get("max_cache_size_mb", 2048.0)),
        )
    return cache_dir


def resolve_active_raw_data_root(
    effective_cfg: dict[str, Any] | None = None,
    *,
    project_root: Path | None = None,
) -> Path | None:
    """Return ``<external_storage_root>/raw`` when ``use_external_raw_data`` is True, else None.

    Raises ``ExternalStorageUnavailableError`` if external raw data is enabled but
    the drive or ``raw`` directory is missing (no silent fallback to internal drive).
    """
    cfg = (
        effective_cfg
        if effective_cfg is not None
        else load_effective_storage_config(project_root=project_root)
    )
    if not cfg.get("use_external_raw_data", False):
        return None
    if not cfg.get("external_storage_enabled", False):
        raise ExternalStorageUnavailableError(
            "use_external_raw_data is True, but external_storage_enabled is False."
        )
    ext_root = resolve_external_storage_root(cfg, project_root=project_root, require_exists=True)
    assert ext_root is not None
    raw_dir = ensure_within_storage_root(ext_root / "raw", ext_root)
    if not raw_dir.is_dir():
        raise ExternalStorageUnavailableError(
            f"External raw dataset directory is missing: {raw_dir}. "
            "Silent fallback to internal raw data is prohibited."
        )
    return raw_dir


def _sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def migrate_raw_datasets_copy_only(
    source_raw_dir: Path,
    external_storage_root: Path,
    *,
    previously_recorded_digests: dict[str, str] | None = None,
    min_free_external_disk_margin_mb: float = 5120.0,
    runtime_cfg: dict[str, Any] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Copy raw files to ``<external_storage_root>/raw`` preserving structure with SHA-256 verification.

    Strictly non-destructive:
      - Never deletes, moves, or modifies source files.
      - Never extracts compressed archives (e.g., 400k VCF ``.gz`` stays compressed).
      - Refuses any target path escaping ``external_storage_root``.
      - Skips overwriting an identical existing destination file (still verifies SHA-256);
        raises ``RuntimeError`` if an existing destination file differs in size or hash.
      - Distinguishes ``previously_verified`` digests from ``newly_established_baseline``.
    """
    src_root = source_raw_dir.resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source raw directory does not exist: {src_root}")

    ext_root = external_storage_root.resolve()
    anchor = Path(ext_root.anchor) if ext_root.anchor else ext_root
    if not anchor.exists():
        raise ExternalStorageUnavailableError(
            f"External storage drive unavailable during migration: {anchor}"
        )

    src_files = sorted(p for p in src_root.rglob("*") if p.is_file() and p.name != ".gitkeep")
    total_bytes = sum(p.stat().st_size for p in src_files)
    total_mb = total_bytes / (1024 * 1024)

    # Check external drive resource budget (including external reserve!) + internal reserve
    rt_cfg = dict(runtime_cfg) if runtime_cfg is not None else load_runtime_config(project_root=project_root)
    rt_guards = dict(rt_cfg.get("resource_guards", {}))
    rt_guards["min_free_external_disk_margin_mb"] = float(min_free_external_disk_margin_mb)
    rt_cfg["resource_guards"] = rt_guards

    dest_raw_root = ensure_within_storage_root(ext_root / "raw", ext_root)
    check_resource_budget(
        estimated_ram_mb=64.0,
        estimated_disk_mb=total_mb,
        cfg=rt_cfg,
        target_path=ext_root,
        project_root=project_root,
        task_name="external_raw_migration_copy_only",
    )

    dest_raw_root.mkdir(parents=True, exist_ok=True)
    known = previously_recorded_digests or {}

    file_records: list[dict[str, Any]] = []
    copied_count = 0
    already_identical_count = 0
    mismatch_count = 0

    for src_file in src_files:
        rel = src_file.relative_to(src_root)
        dst_file = ensure_within_storage_root(dest_raw_root / rel, ext_root)
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        src_size = int(src_file.stat().st_size)
        src_sha = _sha256_file(src_file)

        rel_posix = rel.as_posix()
        ref_sha = known.get(rel_posix) or known.get(src_file.name)
        if ref_sha is not None:
            ref_sha = ref_sha.lower()
            digest_provenance = (
                "previously_verified_match" if src_sha == ref_sha else "previously_recorded_mismatch"
            )
        else:
            digest_provenance = "newly_established_baseline"

        action = "copied"
        if dst_file.exists():
            dst_size_existing = int(dst_file.stat().st_size)
            dst_sha_existing = _sha256_file(dst_file)
            if dst_size_existing == src_size and dst_sha_existing == src_sha:
                action = "already_present_verified"
                already_identical_count += 1
            else:
                raise RuntimeError(
                    f"Destination file already exists with different content; refusing overwrite: {dst_file}"
                )
        else:
            shutil.copy2(src_file, dst_file)
            copied_count += 1

        dst_size = int(dst_file.stat().st_size)
        dst_sha = _sha256_file(dst_file)
        matched = (src_size == dst_size) and (src_sha == dst_sha)
        if not matched:
            mismatch_count += 1

        file_records.append(
            {
                "relative_path": rel_posix,
                "size_bytes": src_size,
                "dest_size_bytes": dst_size,
                "source_sha256": src_sha,
                "dest_sha256": dst_sha,
                "source_dest_match": matched,
                "reference_sha256": ref_sha,
                "digest_provenance": digest_provenance,
                "action": action,
            }
        )

    # Extra safeguard: verify total file count matches
    if len(file_records) != len(src_files):
        raise RuntimeError("Migration file count mismatch between source and manifest.")

    all_ok = (mismatch_count == 0) and all(
        r["digest_provenance"] != "previously_recorded_mismatch" for r in file_records
    )

    return {
        "status": "verified" if all_ok else "integrity_mismatch",
        "source_raw_dir": str(src_root),
        "dest_raw_dir": str(dest_raw_root),
        "source_file_count": len(src_files),
        "dest_verified_count": sum(1 for r in file_records if r["source_dest_match"]),
        "copied_count": copied_count,
        "already_identical_count": already_identical_count,
        "mismatch_count": mismatch_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_mb, 3),
        "previously_verified_count": sum(
            1 for r in file_records if r["digest_provenance"] == "previously_verified_match"
        ),
        "newly_established_baseline_count": sum(
            1 for r in file_records if r["digest_provenance"] == "newly_established_baseline"
        ),
        "previously_recorded_mismatch_count": sum(
            1 for r in file_records if r["digest_provenance"] == "previously_recorded_mismatch"
        ),
        "source_files_deleted": False,
        "vcf_400k_extracted": False,
        "files": file_records,
    }
