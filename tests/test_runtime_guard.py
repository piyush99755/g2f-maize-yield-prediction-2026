"""Unit tests for temporary resource-constrained runtime config and hardware guard."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.data.runtime_guard import (
    ResourceConstraintError,
    ResourceSnapshot,
    check_resource_budget,
    find_project_root,
    load_runtime_config,
    measure_system_resources,
    resolve_cache_dir,
)


def test_default_runtime_config_enforces_resource_constrained_policy() -> None:
    root = find_project_root(Path(__file__).resolve())
    cfg = load_runtime_config(project_root=root)

    assert cfg["execution_mode"] == "resource_constrained_cpu"
    assert cfg["compute"]["device"] == "cpu"
    assert cfg["compute"]["use_existing_dependencies_only"] is True
    assert cfg["compute"]["allow_new_package_installs"] is False
    assert cfg["compute"]["allow_pretrained_downloads"] is False
    assert cfg["compute"]["allow_dense_plot_or_pair_covariance"] is False
    assert cfg["storage"]["use_persistent_cache"] is False
    assert cfg["storage"]["external_storage_root"] is None
    assert cfg["storage"]["allow_raw_duplication"] is False
    assert cfg["storage"]["allow_400k_vcf_extraction"] is False
    assert resolve_cache_dir(cfg, project_root=root) is None


def test_external_storage_can_be_enabled_via_config_without_code_changes(tmp_path: Path) -> None:
    cfg = {
        "compute": {},
        "storage": {
            "use_persistent_cache": True,
            "external_storage_root": str(tmp_path / "external_hdd"),
            "local_cache_subdir": "data/processed/cache",
        },
        "resource_guards": {},
    }
    cache_dir = resolve_cache_dir(cfg, project_root=tmp_path)
    assert cache_dir == tmp_path / "external_hdd" / "cache"


def test_check_resource_budget_aborts_on_insufficient_disk_or_ram() -> None:
    root = find_project_root(Path(__file__).resolve())
    cfg = load_runtime_config(project_root=root)

    low_disk = ResourceSnapshot(disk_free_mb=400.0, disk_total_mb=100000.0, ram_free_mb=4000.0, ram_total_mb=16000.0)
    with pytest.raises(ResourceConstraintError, match="hard stop floor"):
        check_resource_budget(estimated_ram_mb=100.0, estimated_disk_mb=10.0, cfg=cfg, snapshot=low_disk)

    low_ram = ResourceSnapshot(disk_free_mb=2500.0, disk_total_mb=100000.0, ram_free_mb=700.0, ram_total_mb=16000.0)
    with pytest.raises(ResourceConstraintError, match="estimated peak RAM"):
        check_resource_budget(estimated_ram_mb=500.0, estimated_disk_mb=5.0, cfg=cfg, snapshot=low_ram)

    healthy = ResourceSnapshot(disk_free_mb=2500.0, disk_total_mb=100000.0, ram_free_mb=4000.0, ram_total_mb=16000.0)
    snap = check_resource_budget(estimated_ram_mb=500.0, estimated_disk_mb=20.0, cfg=cfg, snapshot=healthy)
    assert snap.disk_free_mb == 2500.0


def test_live_resource_measurement_returns_positive_disk_and_ram() -> None:
    snap = measure_system_resources(query_gpu=False)
    assert snap.disk_total_mb > 0
    assert snap.disk_free_mb >= 0
    if snap.ram_total_mb is not None:
        assert snap.ram_total_mb > 0
