"""Unit tests for versioned testing dataset configuration and no-fallback enforcement."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.data.testing_config import (
    find_project_root,
    load_testing_config,
    resolve_testing_paths,
)


def test_active_config_enforces_v2_and_blocks_v1_fallback() -> None:
    root = find_project_root(Path(__file__).resolve())
    cfg = load_testing_config(project_root=root)

    assert cfg["active_version"] == "v2_20261214"
    assert cfg["allow_fallback_to_v1"] is False
    assert cfg["authoritative_prediction_universe"] == "submission_template"
    assert cfg["template_join_keys"] == ["Env", "Hybrid"]
    assert cfg["target_column"] == "Yield_Mg_ha"
    assert cfg["policies"]["prohibit_silent_v1_fallback"] is True
    assert cfg["policies"]["exclude_non_template_auxiliary_rows_via_left_join"] is True
    assert cfg["policies"]["require_non_constant_within_env_predictions"] is True


def test_missing_v2_file_raises_without_v1_fallback(tmp_path: Path) -> None:
    root = find_project_root(Path(__file__).resolve())
    real_cfg = root / "configs" / "testing_dataset_config.json"
    fake_cfg_dir = tmp_path / "configs"
    fake_cfg_dir.mkdir(parents=True)
    fake_cfg = fake_cfg_dir / "testing_dataset_config.json"
    fake_cfg.write_text(real_cfg.read_text(encoding="utf-8"), encoding="utf-8")

    # Populate ONLY archived v1 directory; leave active v2 directory absent
    v1_dir = tmp_path / "data" / "raw" / "testing" / "Testing_Data"
    v1_dir.mkdir(parents=True)
    (v1_dir / "1_Submission_Template_2026.csv").write_text("Env,Hybrid,Yield_Mg_ha\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Silent fallback to archived v1 is prohibited"):
        resolve_testing_paths(project_root=tmp_path, require_exists=True, config_path=fake_cfg)


def test_local_v2_extracted_files_resolve_to_v2_directory() -> None:
    root = find_project_root(Path(__file__).resolve())
    v2_dir = root / "data" / "raw" / "testing" / "Testing_Data_v2_20261214"
    if not v2_dir.exists():
        pytest.skip("Local raw testing files are not present in this checkout.")

    paths = resolve_testing_paths(project_root=root, require_exists=True)
    assert paths["directory"].name == "Testing_Data_v2_20261214"
    for key in (
        "submission_template",
        "metadata",
        "soil",
        "weather_full_year",
        "weather_seasons_only",
        "ec",
    ):
        assert paths[key].is_file()
        assert paths[key].parent == v2_dir
