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


def resolve_training_paths(
    project_root: Path | None = None,
    version: str | None = None,
    require_exists: bool = True,
    config_path: Path | None = None,
    external_data_root: Path | None = None,
) -> dict[str, Path]:
    """Resolve deterministic training dataset file paths from config.

    Supports an optional `external_data_root` override (for future external
    storage migration) without modifying core code or falling back silently.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    cfg = load_training_config(project_root=root, config_path=config_path)

    selected_version = version or cfg["active_version"]
    versions = cfg["versions"]
    if selected_version not in versions:
        raise KeyError(f"Unknown training dataset version: {selected_version!r}")

    v_spec = versions[selected_version]
    base_root = external_data_root.resolve() if external_data_root is not None else root
    base_dir = base_root / v_spec["directory"]

    if require_exists and not base_dir.is_dir():
        raise FileNotFoundError(
            f"Required training dataset directory missing for version {selected_version!r}: {base_dir}"
        )

    resolved: dict[str, Path] = {"directory": base_dir}
    for key, filename in v_spec["files"].items():
        path = base_dir / filename
        if require_exists:
            # Verify exact file existence and reject ambiguous case/duplicate matches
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
) -> dict[str, dict[str, Path]]:
    """Resolve both active training and active official v2 testing paths."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    train_paths = resolve_training_paths(
        project_root=root,
        require_exists=require_exists,
        external_data_root=external_data_root,
    )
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
