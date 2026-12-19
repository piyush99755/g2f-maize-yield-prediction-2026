"""Unit tests for temporary resource-constrained runtime config and hardware guard."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from src.data.runtime_guard import (
    ResourceConstraintError,
    ResourceSnapshot,
    apply_thread_limits,
    check_resource_budget,
    find_project_root,
    load_runtime_config,
    measure_system_resources,
    resolve_cache_dir,
)


def test_default_runtime_config_enforces_upgraded_reserves_and_policy() -> None:
    root = find_project_root(Path(__file__).resolve())
    cfg = load_runtime_config(project_root=root)

    assert cfg["execution_mode"] == "resource_constrained_cpu"
    assert cfg["compute"]["device"] == "cpu"
    assert cfg["compute"]["max_num_threads"] >= 1
    assert cfg["compute"]["use_existing_dependencies_only"] is True
    assert cfg["compute"]["allow_new_package_installs"] is False
    assert cfg["compute"]["allow_pretrained_downloads"] is False
    assert cfg["compute"]["allow_dense_plot_or_pair_covariance"] is False
    assert cfg["storage"]["use_persistent_cache"] is False
    assert cfg["storage"]["external_storage_root"] is None
    assert cfg["storage"]["allow_raw_duplication"] is False
    assert cfg["storage"]["allow_400k_vcf_extraction"] is False
    assert cfg["resource_guards"]["hard_stop_free_disk_mb"] >= 1536
    assert cfg["resource_guards"]["min_free_disk_margin_mb"] >= 1536
    assert cfg["resource_guards"]["min_free_ram_margin_mb"] >= 1024
    assert cfg["resource_guards"]["always_check_internal_system_drive"] is True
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


def test_check_resource_budget_enforces_1_5gib_disk_1gib_ram_and_internal_drive() -> None:
    root = find_project_root(Path(__file__).resolve())
    cfg = load_runtime_config(project_root=root)

    # Target disk below 1.5 GiB reserve
    low_disk = ResourceSnapshot(
        disk_free_mb=1500.0,
        disk_total_mb=100000.0,
        ram_free_mb=4000.0,
        ram_total_mb=16000.0,
        internal_disk_free_mb=1500.0,
        internal_disk_total_mb=100000.0,
    )
    with pytest.raises(ResourceConstraintError, match="hard stop floor"):
        check_resource_budget(estimated_ram_mb=100.0, estimated_disk_mb=0.0, cfg=cfg, snapshot=low_disk)

    # External target drive has ample space, BUT internal system drive is below 1.5 GiB reserve
    low_internal = ResourceSnapshot(
        disk_free_mb=500000.0,
        disk_total_mb=1000000.0,
        ram_free_mb=4000.0,
        ram_total_mb=16000.0,
        internal_disk_free_mb=1200.0,
        internal_disk_total_mb=100000.0,
    )
    with pytest.raises(ResourceConstraintError, match="internal system drive"):
        check_resource_budget(estimated_ram_mb=100.0, estimated_disk_mb=10.0, cfg=cfg, snapshot=low_internal)

    # Available RAM after task falls below 1.0 GiB reserve
    low_ram = ResourceSnapshot(
        disk_free_mb=3000.0,
        disk_total_mb=100000.0,
        ram_free_mb=1300.0,
        ram_total_mb=16000.0,
        internal_disk_free_mb=3000.0,
        internal_disk_total_mb=100000.0,
    )
    with pytest.raises(ResourceConstraintError, match="RAM safety reserve"):
        check_resource_budget(estimated_ram_mb=400.0, estimated_disk_mb=5.0, cfg=cfg, snapshot=low_ram)

    # Healthy resources pass
    healthy = ResourceSnapshot(
        disk_free_mb=3000.0,
        disk_total_mb=100000.0,
        ram_free_mb=4000.0,
        ram_total_mb=16000.0,
        internal_disk_free_mb=3000.0,
        internal_disk_total_mb=100000.0,
    )
    snap = check_resource_budget(estimated_ram_mb=500.0, estimated_disk_mb=20.0, cfg=cfg, snapshot=healthy)
    assert snap.disk_free_mb == 3000.0


def test_apply_thread_limits_and_live_resource_measurement() -> None:
    root = find_project_root(Path(__file__).resolve())
    cfg = load_runtime_config(project_root=root)
    n_threads = apply_thread_limits(cfg)
    assert os.environ["OMP_NUM_THREADS"] == str(n_threads)
    assert os.environ["OPENBLAS_NUM_THREADS"] == str(n_threads)

    snap = measure_system_resources(query_gpu=False)
    assert snap.disk_total_mb > 0
    assert snap.internal_disk_total_mb is not None and snap.internal_disk_total_mb > 0
    if snap.ram_total_mb is not None:
        assert snap.ram_total_mb > 0
