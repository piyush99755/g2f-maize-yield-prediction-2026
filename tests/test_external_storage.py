"""Synthetic unit tests for external storage, missing-drive safety, cache budgets, and migration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.external_storage import (
    EXTERNAL_STORAGE_SUBDIRS,
    CacheBudgetExceededError,
    ExternalStorageUnavailableError,
    StorageBoundaryError,
    check_cache_budget,
    ensure_within_storage_root,
    initialize_external_storage_layout,
    load_effective_storage_config,
    migrate_raw_datasets_copy_only,
    resolve_active_raw_data_root,
    resolve_external_storage_root,
    resolve_safe_cache_dir,
)
from src.data.paths import resolve_all_dataset_paths
from src.data.runtime_guard import ResourceConstraintError, ResourceSnapshot, check_resource_budget


def test_initialize_layout_and_storage_boundary_enforcement(tmp_path: Path) -> None:
    ext_root = tmp_path / "G2F_ML_Storage"
    layout = initialize_external_storage_layout(ext_root)
    for name in EXTERNAL_STORAGE_SUBDIRS:
        assert (ext_root / name).is_dir()
        assert layout[name] == (ext_root / name).resolve()

    # Path inside storage root passes
    safe = ensure_within_storage_root(ext_root / "cache" / "item.bin", ext_root)
    assert safe == (ext_root / "cache" / "item.bin").resolve()

    # Escape attempt fails cleanly
    with pytest.raises(StorageBoundaryError, match="outside designated project storage root"):
        ensure_within_storage_root(ext_root / ".." / "outside.bin", ext_root)

    with pytest.raises(StorageBoundaryError, match="Invalid storage subdirectory"):
        initialize_external_storage_layout(ext_root, subdirs=("../escape",))


def test_missing_external_drive_never_falls_back_silently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("G2F_EXTERNAL_STORAGE_ROOT", raising=False)

    # Mock a disconnected/missing root directory
    missing_root = tmp_path / "DISCONNECTED_DRIVE" / "G2F_ML_Storage"
    cfg = {
        "external_storage_enabled": True,
        "external_storage_root": str(missing_root),
        "use_external_raw_data": True,
        "use_persistent_cache": True,
        "max_cache_size_mb": 100.0,
    }

    with pytest.raises(ExternalStorageUnavailableError, match="Silent fallback"):
        resolve_external_storage_root(cfg, require_exists=True)

    with pytest.raises(ExternalStorageUnavailableError, match="Silent fallback"):
        resolve_active_raw_data_root(cfg)

    with pytest.raises(ExternalStorageUnavailableError, match="Silent fallback"):
        resolve_safe_cache_dir(cfg)

    # Enabled with empty path also fails clearly
    with pytest.raises(ExternalStorageUnavailableError, match="empty"):
        resolve_external_storage_root(
            {"external_storage_enabled": True, "external_storage_root": ""},
            require_exists=True,
        )

    # When external_raw_data is disabled, active raw root returns None cleanly
    assert resolve_active_raw_data_root({"use_external_raw_data": False, "external_storage_enabled": False}) is None

    # Local config override loaded cleanly without touching tracked config
    rt_dir = tmp_path / "configs"
    rt_dir.mkdir()
    rt_file = rt_dir / "runtime_config.json"
    rt_file.write_text(
        json.dumps(
            {
                "compute": {"max_num_threads": 4},
                "storage": {
                    "use_persistent_cache": False,
                    "external_storage_root": None,
                    "local_storage_config_path": "configs/local_storage.json",
                    "external_storage_env_var": "G2F_EXTERNAL_STORAGE_ROOT",
                },
                "resource_guards": {
                    "hard_stop_free_disk_mb": 1536,
                    "min_free_disk_margin_mb": 1536,
                    "min_free_external_disk_margin_mb": 5120,
                    "min_free_ram_margin_mb": 1024,
                    "always_check_internal_system_drive": True,
                    "abort_on_insufficient_resources": True,
                },
            }
        ),
        encoding="utf-8",
    )
    local_file = rt_dir / "local_storage.json"
    local_file.write_text(
        json.dumps(
            {
                "external_storage_enabled": True,
                "external_storage_root": str(missing_root),
                "use_external_raw_data": True,
                "use_persistent_cache": False,
                "max_cache_size_mb": 512,
            }
        ),
        encoding="utf-8",
    )
    eff = load_effective_storage_config(
        project_root=tmp_path,
        runtime_config_path=rt_file,
        local_config_path=local_file,
    )
    assert eff["local_config_loaded"] is True
    assert eff["external_storage_enabled"] is True
    assert eff["use_external_raw_data"] is True
    assert eff["use_persistent_cache"] is False
    assert eff["max_cache_size_mb"] == 512


def test_explicit_cache_enablement_and_disk_budget_enforcement(tmp_path: Path) -> None:
    ext_root = tmp_path / "G2F_ML_Storage"
    layout = initialize_external_storage_layout(ext_root)
    cache_dir = layout["cache"]

    # Persistent caching disabled -> returns None
    assert resolve_safe_cache_dir(
        {"use_persistent_cache": False, "external_storage_enabled": True, "external_storage_root": str(ext_root)}
    ) is None

    # Write a 1 MiB file into cache
    (cache_dir / "existing.bin").write_bytes(b"x" * (1024 * 1024))

    # Write within 2.0 MiB budget succeeds
    info = check_cache_budget(cache_dir, 0.5, storage_root=ext_root, max_cache_size_mb=2.0)
    assert info["projected_cache_mb"] == pytest.approx(1.5, abs=0.01)

    # Write exceeding 2.0 MiB budget raises CacheBudgetExceededError
    with pytest.raises(CacheBudgetExceededError, match="exceeding configured budget"):
        check_cache_budget(cache_dir, 1.5, storage_root=ext_root, max_cache_size_mb=2.0)

    # Escaping cache directory raises StorageBoundaryError
    with pytest.raises(StorageBoundaryError):
        check_cache_budget(tmp_path / "outside", 0.1, storage_root=ext_root, max_cache_size_mb=10.0)


def test_copy_only_migration_sha256_provenance_and_no_source_deletion(tmp_path: Path) -> None:
    import hashlib

    src_raw = tmp_path / "data" / "raw"
    (src_raw / "training").mkdir(parents=True)
    (src_raw / "testing" / "Testing_Data_v2_20261214").mkdir(parents=True)

    f1 = src_raw / "training" / "train.csv"
    f1.write_text("Env,Yield_Mg_ha\nE1,10.0\n", encoding="utf-8")
    f2 = src_raw / "testing" / "Testing_Data_v2_20261214" / "sub.csv"
    f2.write_text("Env,Hybrid,Yield_Mg_ha\nE2,H1,\n", encoding="utf-8")
    (src_raw / "training" / ".gitkeep").write_text("", encoding="utf-8")

    known_f2_sha = hashlib.sha256(f2.read_bytes()).hexdigest()
    ext_root = tmp_path / "G2F_ML_Storage"

    rt_cfg = {
        "compute": {"max_num_threads": 4},
        "storage": {"use_persistent_cache": False},
        "resource_guards": {
            "hard_stop_free_disk_mb": 10.0,
            "min_free_disk_margin_mb": 10.0,
            "min_free_external_disk_margin_mb": 10.0,
            "min_free_ram_margin_mb": 10.0,
            "always_check_internal_system_drive": False,
            "abort_on_insufficient_resources": True,
        },
    }

    manifest = migrate_raw_datasets_copy_only(
        source_raw_dir=src_raw,
        external_storage_root=ext_root,
        previously_recorded_digests={"testing/Testing_Data_v2_20261214/sub.csv": known_f2_sha},
        min_free_external_disk_margin_mb=10.0,
        runtime_cfg=rt_cfg,
        project_root=tmp_path,
    )

    assert manifest["status"] == "verified"
    assert manifest["source_file_count"] == 2
    assert manifest["dest_verified_count"] == 2
    assert manifest["copied_count"] == 2
    assert manifest["mismatch_count"] == 0
    assert manifest["previously_verified_count"] == 1
    assert manifest["newly_established_baseline_count"] == 1
    assert manifest["source_files_deleted"] is False
    assert manifest["vcf_400k_extracted"] is False
    assert f1.is_file() and f2.is_file()  # originals preserved
    assert (ext_root / "raw" / "training" / "train.csv").is_file()
    assert (ext_root / "raw" / "testing" / "Testing_Data_v2_20261214" / "sub.csv").is_file()
    assert not (ext_root / "raw" / "training" / ".gitkeep").exists()

    # Re-running migration skips overwrite when identical and still verifies
    manifest2 = migrate_raw_datasets_copy_only(
        source_raw_dir=src_raw,
        external_storage_root=ext_root,
        previously_recorded_digests={"testing/Testing_Data_v2_20261214/sub.csv": known_f2_sha},
        min_free_external_disk_margin_mb=10.0,
        runtime_cfg=rt_cfg,
        project_root=tmp_path,
    )
    assert manifest2["copied_count"] == 0
    assert manifest2["already_identical_count"] == 2
    assert manifest2["status"] == "verified"

    # Tampering destination triggers explicit refusal to overwrite
    (ext_root / "raw" / "training" / "train.csv").write_text("CORRUPTED", encoding="utf-8")
    with pytest.raises(RuntimeError, match="different content"):
        migrate_raw_datasets_copy_only(
            source_raw_dir=src_raw,
            external_storage_root=ext_root,
            min_free_external_disk_margin_mb=10.0,
            runtime_cfg=rt_cfg,
            project_root=tmp_path,
        )


def test_external_disk_reserve_and_no_v1_fallback(tmp_path: Path) -> None:
    # Distinct external target path guard uses min_free_external_disk_margin_mb
    rt_cfg = {
        "resource_guards": {
            "hard_stop_free_disk_mb": 1536,
            "min_free_disk_margin_mb": 1536,
            "min_free_external_disk_margin_mb": 5120,
            "min_free_ram_margin_mb": 1024,
            "always_check_internal_system_drive": True,
            "abort_on_insufficient_resources": True,
        }
    }
    snap_low_ram = ResourceSnapshot(
        disk_free_mb=80000.0,
        disk_total_mb=950000.0,
        ram_free_mb=1100.0,
        ram_total_mb=16228.0,
        internal_disk_free_mb=9000.0,
        internal_disk_total_mb=475000.0,
    )
    with pytest.raises(ResourceConstraintError, match="RAM safety reserve"):
        check_resource_budget(
            estimated_ram_mb=350.0,
            estimated_disk_mb=0.0,
            cfg=rt_cfg,
            snapshot=snap_low_ram,
            task_name="ram_test",
        )

    # Active v2 testing config missing on external_raw_root MUST NOT silently fall back to v1
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "training_dataset_config.json").write_text(
        json.dumps(
            {
                "active_version": "train_syn",
                "versions": {
                    "train_syn": {
                        "status": "active_official",
                        "directory": "data/raw/training/sub",
                        "files": {"trait": "trait.csv"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "testing_dataset_config.json").write_text(
        json.dumps(
            {
                "active_version": "v2_20261214",
                "allow_fallback_to_v1": False,
                "versions": {
                    "v2_20261214": {
                        "status": "active_official",
                        "directory": "data/raw/testing/Testing_Data_v2_20261214",
                        "files": {"submission_template": "1_Submission_Template_2026.csv"},
                    },
                    "v1_20261129_archived": {
                        "status": "archived_historical_baseline_only",
                        "directory": "data/raw/testing/Testing_Data",
                        "files": {"submission_template": "1_Submission_Template_2026.csv"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    ext_raw = tmp_path / "ext_raw"
    (ext_raw / "training" / "sub").mkdir(parents=True)
    (ext_raw / "training" / "sub" / "trait.csv").write_text("Env\nE1\n", encoding="utf-8")
    # Provide ONLY v1 on external raw — v2 is missing
    (ext_raw / "testing" / "Testing_Data").mkdir(parents=True)
    (ext_raw / "testing" / "Testing_Data" / "1_Submission_Template_2026.csv").write_text("Env,Hybrid,Yield_Mg_ha\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="v2_20261214"):
        resolve_all_dataset_paths(
            project_root=tmp_path,
            require_exists=True,
            external_raw_root=ext_raw,
        )
