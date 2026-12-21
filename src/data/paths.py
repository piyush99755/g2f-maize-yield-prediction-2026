"""Deterministic training and testing dataset path resolution.

Reuses the versioned testing configuration (configs/testing_dataset_config.json)
and adds deterministic training path resolution (configs/training_dataset_config.json)
with strict missing-file and ambiguous-match validation, zero personal paths,
and future external-storage compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.testing_config import (
    find_project_root as _find_testing_root,
    load_testing_config,
    resolve_testing_paths,
)

DEFAULT_TRAINING_CONFIG_REL_PATH = Path("configs") / "training_dataset_config.json"


class AmbiguousDatasetPathError(RuntimeError):
    """Raised when multiple files match an expected dataset target ambiguously."""


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing project dataset configs."""
    return _find_testing_root(start=start)


def load_training_config(
    project_root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Load and validate configs/training_dataset_config.json."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    cfg_file = config_path.resolve() if config_path is not None else (root / DEFAULT_TRAINING_CONFIG_REL_PATH)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Training dataset config not found: {cfg_file}")

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    active_version = cfg.get("active_version")
    versions = cfg.get("versions", {})
    if active_version not in versions:
        raise ValueError(f"Active training version {active_version!r} is missing from config.")
    if versions[active_version].get("status") != "active_official":
        raise ValueError(
            f"Active training version {active_version!r} does not have status 'active_official'."
        )
    return cfg


def resolve_unique_file(directory: Path, pattern: str) -> Path:
    """Resolve exactly one file matching a glob pattern inside a directory.

    Raises FileNotFoundError if zero files match, or AmbiguousDatasetPathError
    if more than one file matches.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    matches = sorted(p for p in directory.glob(pattern) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} found in {directory}")
    if len(matches) > 1:
        names = [m.name for m in matches]
        raise AmbiguousDatasetPathError(
            f"Ambiguous dataset match for pattern {pattern!r} in {directory}: {names}"
        )
    return matches[0]


def _rebase_raw_rel_path(rel_dir_str: str, base_root: Path, *, is_raw_root: bool) -> Path:
    """Resolve a config relative path against either a repo-shaped root or a direct ``raw/`` root."""
    rel = Path(rel_dir_str)
    if is_raw_root:
        parts = rel.parts
        if len(parts) >= 2 and parts[0] == "data" and parts[1] == "raw":
            rel = Path(*parts[2:])
    return base_root / rel


def resolve_training_paths(
    project_root: Path | None = None,
    version: str | None = None,
    require_exists: bool = True,
    config_path: Path | None = None,
    external_data_root: Path | None = None,
    external_raw_root: Path | None = None,
) -> dict[str, Path]:
    """Resolve deterministic training dataset file paths from config.

    Supports both ``external_raw_root`` (e.g., ``<DRIVE>:/G2F_ML_Storage/raw``) and
    repo-shaped ``external_data_root`` overrides without silent fallback.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    cfg = load_training_config(project_root=root, config_path=config_path)

    selected_version = version or cfg["active_version"]
    versions = cfg["versions"]
    if selected_version not in versions:
        raise KeyError(f"Unknown training dataset version: {selected_version!r}")

    v_spec = versions[selected_version]
    if external_raw_root is not None:
        base_dir = _rebase_raw_rel_path(
            v_spec["directory"], external_raw_root.resolve(), is_raw_root=True
        )
    elif external_data_root is not None:
        base_dir = _rebase_raw_rel_path(
            v_spec["directory"], external_data_root.resolve(), is_raw_root=False
        )
    else:
        base_dir = root / v_spec["directory"]

    if require_exists and not base_dir.is_dir():
        raise FileNotFoundError(
            f"Required training dataset directory missing for version {selected_version!r}: {base_dir}"
        )

    resolved: dict[str, Path] = {"directory": base_dir}
    for key, filename in v_spec["files"].items():
        path = base_dir / filename
        if require_exists:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required training dataset file missing for {key!r}: {path}"
                )
            resolved[key] = resolve_unique_file(base_dir, filename)
        else:
            resolved[key] = path

    return resolved


def resolve_all_dataset_paths(
    project_root: Path | None = None,
    require_exists: bool = True,
    external_data_root: Path | None = None,
    external_raw_root: Path | None = None,
    use_configured_external_storage: bool = True,
) -> dict[str, dict[str, Path]]:
    """Resolve both active training and active official v2 testing paths.

    When ``use_configured_external_storage=True`` and neither explicit override is
    supplied, consults ``configs/local_storage.json`` / ``G2F_EXTERNAL_STORAGE_ROOT``.
    If external raw storage is configured and unavailable, raises
    ``ExternalStorageUnavailableError`` rather than falling back silently.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()

    active_ext_raw = external_raw_root
    if active_ext_raw is None and external_data_root is None and use_configured_external_storage:
        from src.data.external_storage import resolve_active_raw_data_root

        active_ext_raw = resolve_active_raw_data_root(project_root=root)

    train_paths = resolve_training_paths(
        project_root=root,
        require_exists=require_exists,
        external_data_root=external_data_root,
        external_raw_root=active_ext_raw,
    )

    if active_ext_raw is not None:
        test_cfg = load_testing_config(config_path=root / "configs" / "testing_dataset_config.json")
        active_ver = test_cfg["active_version"]
        v_spec = test_cfg["versions"][active_ver]
        test_base_dir = _rebase_raw_rel_path(v_spec["directory"], active_ext_raw.resolve(), is_raw_root=True)
        if require_exists and not test_base_dir.is_dir():
            raise FileNotFoundError(
                f"Active testing dataset directory ({active_ver}) missing on external storage: {test_base_dir}. "
                "Silent fallback to internal storage or v1 is prohibited."
            )
        test_paths: dict[str, Path] = {"directory": test_base_dir}
        for key, filename in v_spec["files"].items():
            fpath = test_base_dir / filename
            if require_exists and not fpath.is_file():
                raise FileNotFoundError(
                    f"Required active testing file {key!r} ({active_ver}) missing on external storage: {fpath}"
                )
            test_paths[key] = resolve_unique_file(test_base_dir, filename) if require_exists else fpath
        for opt_key in ("source_archive", "readme_document"):
            if opt_key in v_spec:
                opt_path = _rebase_raw_rel_path(v_spec[opt_key], active_ext_raw.resolve(), is_raw_root=True)
                if require_exists and not opt_path.is_file():
                    raise FileNotFoundError(
                        f"Required testing documentation/archive {opt_key!r} missing on external storage: {opt_path}"
                    )
                test_paths[opt_key] = opt_path
    else:
        test_root = external_data_root.resolve() if external_data_root is not None else root
        test_paths = resolve_testing_paths(
            project_root=test_root,
            require_exists=require_exists,
            config_path=root / "configs" / "testing_dataset_config.json",
        )

    return {"training": train_paths, "testing": test_paths}


__all__ = [
    "AmbiguousDatasetPathError",
    "find_project_root",
    "load_testing_config",
    "load_training_config",
    "resolve_all_dataset_paths",
    "resolve_testing_paths",
    "resolve_training_paths",
    "resolve_unique_file",
]
