"""Versioned testing dataset path and policy resolver.

Enforces explicit selection of the official v2 testing dataset configuration
(configs/testing_dataset_config.json) and prohibits silent fallback to the
archived v1 testing directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_REL_PATH = Path("configs") / "testing_dataset_config.json"


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing configs/testing_dataset_config.json."""
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / DEFAULT_CONFIG_REL_PATH).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate project root containing {DEFAULT_CONFIG_REL_PATH.as_posix()}."
    )


def load_testing_config(
    project_root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Load and validate the versioned testing dataset configuration."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    cfg_file = config_path.resolve() if config_path is not None else (root / DEFAULT_CONFIG_REL_PATH)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Testing dataset config not found: {cfg_file}")

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if cfg.get("allow_fallback_to_v1", True) is not False:
        raise ValueError("Configuration must explicitly set allow_fallback_to_v1 to false.")

    active_version = cfg.get("active_version")
    versions = cfg.get("versions", {})
    if active_version not in versions:
        raise ValueError(f"Active testing version {active_version!r} is missing from config.")
    if versions[active_version].get("status") != "active_official":
        raise ValueError(
            f"Active testing version {active_version!r} does not have status 'active_official'."
        )
    return cfg


def resolve_testing_paths(
    project_root: Path | None = None,
    version: str | None = None,
    require_exists: bool = True,
    config_path: Path | None = None,
) -> dict[str, Path]:
    """Resolve testing CSV file paths for the requested (default: active v2) version.

    Never falls back to archived v1 files if an active v2 file is absent.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    cfg = load_testing_config(project_root=root, config_path=config_path)

    selected_version = version or cfg["active_version"]
    versions = cfg["versions"]
    if selected_version not in versions:
        raise KeyError(f"Unknown testing dataset version: {selected_version!r}")

    v_spec = versions[selected_version]
    base_dir = root / v_spec["directory"]

    resolved: dict[str, Path] = {"directory": base_dir}
    for key, filename in v_spec["files"].items():
        path = base_dir / filename
        if require_exists and not path.is_file():
            raise FileNotFoundError(
                f"Required testing file missing for version {selected_version!r}: {path}. "
                "Silent fallback to archived v1 is prohibited."
            )
        resolved[key] = path

    for extra_key in ("source_archive", "readme_document"):
        if extra_key in v_spec:
            extra_path = root / v_spec[extra_key]
            if require_exists and not extra_path.is_file():
                raise FileNotFoundError(
                    f"Required reference artifact missing for version {selected_version!r}: {extra_path}"
                )
            resolved[extra_key] = extra_path

    return resolved
