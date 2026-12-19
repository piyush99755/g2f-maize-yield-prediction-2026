"""Resource-guarded sequential real-data smoke validation runner.

Never bypasses the configured internal disk (1.5 GiB) or available RAM (1.0 GiB)
safety reserves. Loads datasets one at a time, collects lightweight key sets
for cross-dataset coverage checks without creating merged tables, and releases
each dataset explicitly via gc.collect() between steps.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from src.data.integrity import (
    compare_train_test_schema_differences,
    filter_auxiliary_to_active_envs,
    validate_cross_dataset_integrity,
    validate_genotype_integrity,
    validate_submission_template_contract,
    validate_tabular_integrity,
)
from src.data.loaders import (
    load_ec,
    load_genotype_2k_numeric,
    load_metadata,
    load_soil,
    load_submission_template,
    load_training_trait,
    load_weather,
)
from src.data.paths import find_project_root, resolve_all_dataset_paths
from src.data.runtime_guard import (
    ResourceConstraintError,
    apply_thread_limits,
    check_resource_budget,
    load_runtime_config,
    measure_process_memory_mb,
    measure_system_resources,
)
from src.data.schemas import (
    TEST_EC_SCHEMA,
    TEST_METADATA_SCHEMA,
    TEST_SOIL_SCHEMA,
    TEST_WEATHER_FULL_SCHEMA,
    TEST_WEATHER_SEASONS_SCHEMA,
    TRAIT_SCHEMA,
    TRAIN_EC_SCHEMA,
    TRAIN_METADATA_SCHEMA,
    TRAIN_SOIL_SCHEMA,
    TRAIN_WEATHER_FULL_SCHEMA,
    TRAIN_WEATHER_SEASONS_SCHEMA,
)

# Provisional estimated peak RAM (MiB) per sequential dataset load (read-only: 0 MiB disk write)
ESTIMATED_PEAK_RAM_MB: dict[str, float] = {
    "train_trait": 350.0,
    "train_metadata": 25.0,
    "train_soil": 20.0,
    "train_weather_full_year": 160.0,
    "train_weather_seasons_only": 100.0,
    "train_ec": 25.0,
    "genotype_2k_numeric": 120.0,
    "submission_template": 25.0,
    "test_metadata": 20.0,
    "test_soil": 20.0,
    "test_weather_full_year": 30.0,
    "test_weather_seasons_only": 25.0,
    "test_ec": 20.0,
}


def run_real_data_smoke_validation(
    project_root: Path | None = None,
    expectations_path: Path | None = None,
) -> dict[str, Any]:
    """Execute sequential, resource-guarded smoke validation across all datasets."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    runtime_cfg = load_runtime_config(project_root=root)
    max_threads = apply_thread_limits(runtime_cfg)

    before_snap = measure_system_resources(project_root=root, query_gpu=True)
    result: dict[str, Any] = {
        "status": "pending",
        "max_num_threads": max_threads,
        "resources_before": before_snap.__dict__,
        "schema_differences": compare_train_test_schema_differences(),
        "datasets": {},
        "cross_dataset": {},
        "blocker": None,
    }

    # Pre-flight gate using highest single-dataset estimate before touching real data
    try:
        check_resource_budget(
            estimated_ram_mb=max(ESTIMATED_PEAK_RAM_MB.values()),
            estimated_disk_mb=0.0,
            cfg=runtime_cfg,
            project_root=root,
            task_name="real_data_smoke_validation_preflight",
        )
    except ResourceConstraintError as exc:
        result["status"] = "deferred_insufficient_resources"
        result["blocker"] = str(exc)
        result["resources_after"] = measure_system_resources(project_root=root, query_gpu=True).__dict__
        return result

    paths = resolve_all_dataset_paths(project_root=root, require_exists=True)
    exp_file = (
        expectations_path
        if expectations_path is not None
        else (root / "docs" / "local" / "v2_template_expectations.json")
    )
    if not exp_file.is_file():
        exp_file = None

    train_keys: dict[str, set[str]] = {}
    test_keys: dict[str, set[str]] = {}
    trait_hybrids: set[str] = set()
    test_hybrids: set[str] = set()
    geno_hybrids: set[str] = set()

    def _run_tabular_step(name: str, loader_fn: Any, schema: Any) -> tuple[set[str], set[str]]:
        check_resource_budget(
            estimated_ram_mb=ESTIMATED_PEAK_RAM_MB[name],
            estimated_disk_mb=0.0,
            cfg=runtime_cfg,
            project_root=root,
            task_name=f"load_{name}",
        )
        t0 = time.perf_counter()
        df = loader_fn()
        elapsed = time.perf_counter() - t0
        rep = validate_tabular_integrity(df, schema)
        rss_now, rss_peak = measure_process_memory_mb()
        envs = set(df["Env"].dropna().astype(str)) if "Env" in df.columns else set()
        hybs = set(df["Hybrid"].dropna().astype(str)) if "Hybrid" in df.columns else set()
        result["datasets"][name] = {
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "load_seconds": round(elapsed, 4),
            "estimated_ram_mb": ESTIMATED_PEAK_RAM_MB[name],
            "object_memory_mb": rep.metrics["memory_mb"],
            "measured_process_rss_mb": rss_now,
            "measured_process_peak_rss_mb": rss_peak,
            "ok": rep.ok,
            "errors": rep.errors,
            "warnings": rep.warnings,
            "encoding": df.attrs.get("encoding"),
        }
        del df
        gc.collect()
        return envs, hybs

    # Sequential training datasets
    tr_envs, trait_hybrids = _run_tabular_step(
        "train_trait", lambda: load_training_trait(paths["training"]["trait"]), TRAIT_SCHEMA
    )
    train_keys["trait"] = tr_envs
    train_keys["metadata"], _ = _run_tabular_step(
        "train_metadata", lambda: load_metadata("train", paths["training"]["metadata"]), TRAIN_METADATA_SCHEMA
    )
    train_keys["soil"], _ = _run_tabular_step(
        "train_soil", lambda: load_soil("train", paths["training"]["soil"]), TRAIN_SOIL_SCHEMA
    )
    train_keys["weather_full_year"], _ = _run_tabular_step(
        "train_weather_full_year",
        lambda: load_weather("train", "full_year", paths["training"]["weather_full_year"]),
        TRAIN_WEATHER_FULL_SCHEMA,
    )
    train_keys["weather_seasons_only"], _ = _run_tabular_step(
        "train_weather_seasons_only",
        lambda: load_weather("train", "seasons_only", paths["training"]["weather_seasons_only"]),
        TRAIN_WEATHER_SEASONS_SCHEMA,
    )
    train_keys["ec"], _ = _run_tabular_step(
        "train_ec", lambda: load_ec("train", paths["training"]["ec"]), TRAIN_EC_SCHEMA
    )

    # Sequential 2k genotype dataset
    check_resource_budget(
        estimated_ram_mb=ESTIMATED_PEAK_RAM_MB["genotype_2k_numeric"],
        estimated_disk_mb=0.0,
        cfg=runtime_cfg,
        project_root=root,
        task_name="load_genotype_2k_numeric",
    )
    t0 = time.perf_counter()
    geno = load_genotype_2k_numeric(paths["training"]["genotype_2k_numeric"], verify_roundtrip=True)
    elapsed = time.perf_counter() - t0
    g_rep = validate_genotype_integrity(geno)
    rss_now, rss_peak = measure_process_memory_mb()
    geno_hybrids = set(str(h) for h in geno.hybrid_ids)
    result["datasets"]["genotype_2k_numeric"] = {
        "shape": list(geno.shape),
        "load_seconds": round(elapsed, 4),
        "estimated_ram_mb": ESTIMATED_PEAK_RAM_MB["genotype_2k_numeric"],
        "object_memory_mb": g_rep.metrics["memory_mb"],
        "measured_process_rss_mb": rss_now,
        "measured_process_peak_rss_mb": rss_peak,
        "ok": g_rep.ok,
        "errors": g_rep.errors,
        "warnings": g_rep.warnings,
        "missing_pct": g_rep.metrics["missing_pct"],
    }
    del geno
    gc.collect()

    # Sequential v2 testing datasets (submission template anchored first)
    check_resource_budget(
        estimated_ram_mb=ESTIMATED_PEAK_RAM_MB["submission_template"],
        estimated_disk_mb=0.0,
        cfg=runtime_cfg,
        project_root=root,
        task_name="load_submission_template",
    )
    t0 = time.perf_counter()
    sub_df = load_submission_template(paths["testing"]["submission_template"])
    elapsed = time.perf_counter() - t0
    sub_rep = validate_submission_template_contract(
        sub_df,
        genotype_hybrid_ids=geno_hybrids,
        expectations_path=exp_file,
    )
    rss_now, rss_peak = measure_process_memory_mb()
    active_test_envs = set(sub_df["Env"].astype(str))
    test_hybrids = set(sub_df["Hybrid"].astype(str))
    result["datasets"]["submission_template"] = {
        "shape": [int(sub_df.shape[0]), int(sub_df.shape[1])],
        "load_seconds": round(elapsed, 4),
        "estimated_ram_mb": ESTIMATED_PEAK_RAM_MB["submission_template"],
        "object_memory_mb": sub_rep.metrics["memory_mb"],
        "measured_process_rss_mb": rss_now,
        "measured_process_peak_rss_mb": rss_peak,
        "ok": sub_rep.ok,
        "errors": sub_rep.errors,
        "warnings": sub_rep.warnings,
        "metrics": sub_rep.metrics,
    }
    del sub_df
    gc.collect()

    test_keys["metadata"], _ = _run_tabular_step(
        "test_metadata", lambda: load_metadata("test", paths["testing"]["metadata"]), TEST_METADATA_SCHEMA
    )
    # Also verify non-template soil env exclusion without modifying raw file
    check_resource_budget(
        estimated_ram_mb=ESTIMATED_PEAK_RAM_MB["test_soil"],
        estimated_disk_mb=0.0,
        cfg=runtime_cfg,
        project_root=root,
        task_name="load_test_soil",
    )
    t0 = time.perf_counter()
    soil_te = load_soil("test", paths["testing"]["soil"])
    elapsed = time.perf_counter() - t0
    soil_rep = validate_tabular_integrity(soil_te, TEST_SOIL_SCHEMA)
    _, excluded_soil_envs = filter_auxiliary_to_active_envs(soil_te, active_test_envs)
    if excluded_soil_envs:
        soil_rep.warnings.append(
            f"Excluded {len(excluded_soil_envs)} non-template env(s) via template-anchored filter: {excluded_soil_envs}"
        )
    rss_now, rss_peak = measure_process_memory_mb()
    test_keys["soil"] = set(soil_te["Env"].dropna().astype(str))
    result["datasets"]["test_soil"] = {
        "shape": [int(soil_te.shape[0]), int(soil_te.shape[1])],
        "load_seconds": round(elapsed, 4),
        "estimated_ram_mb": ESTIMATED_PEAK_RAM_MB["test_soil"],
        "object_memory_mb": soil_rep.metrics["memory_mb"],
        "measured_process_rss_mb": rss_now,
        "measured_process_peak_rss_mb": rss_peak,
        "ok": soil_rep.ok,
        "errors": soil_rep.errors,
        "warnings": soil_rep.warnings,
        "excluded_non_template_envs": excluded_soil_envs,
    }
    del soil_te
    gc.collect()

    test_keys["weather_full_year"], _ = _run_tabular_step(
        "test_weather_full_year",
        lambda: load_weather("test", "full_year", paths["testing"]["weather_full_year"]),
        TEST_WEATHER_FULL_SCHEMA,
    )
    test_keys["weather_seasons_only"], _ = _run_tabular_step(
        "test_weather_seasons_only",
        lambda: load_weather("test", "seasons_only", paths["testing"]["weather_seasons_only"]),
        TEST_WEATHER_SEASONS_SCHEMA,
    )
    test_keys["ec"], _ = _run_tabular_step(
        "test_ec", lambda: load_ec("test", paths["testing"]["ec"]), TEST_EC_SCHEMA
    )

    # Lightweight key-set cross-dataset coverage checks (ZERO merged tables)
    tr_cross = validate_cross_dataset_integrity(
        authoritative_envs=train_keys["trait"],
        authoritative_hybrids=trait_hybrids,
        modality_env_sets={k: v for k, v in train_keys.items() if k != "trait"},
        genotype_hybrids=geno_hybrids,
        required_complete_env_modalities=(),
        require_100pct_genotype_coverage=False,
        split_label="training",
    )
    te_cross = validate_cross_dataset_integrity(
        authoritative_envs=active_test_envs,
        authoritative_hybrids=test_hybrids,
        modality_env_sets=test_keys,
        genotype_hybrids=geno_hybrids,
        required_complete_env_modalities=("metadata", "weather_full_year", "weather_seasons_only"),
        require_100pct_genotype_coverage=True,
        split_label="testing_v2",
    )
    result["cross_dataset"] = {
        "training": {"ok": tr_cross.ok, "errors": tr_cross.errors, "warnings": tr_cross.warnings, "metrics": tr_cross.metrics},
        "testing_v2": {"ok": te_cross.ok, "errors": te_cross.errors, "warnings": te_cross.warnings, "metrics": te_cross.metrics},
    }
    all_ok = all(v["ok"] for v in result["datasets"].values()) and tr_cross.ok and te_cross.ok
    result["status"] = "passed" if all_ok else "failed_integrity"
    result["resources_after"] = measure_system_resources(project_root=root, query_gpu=True).__dict__
    return result


if __name__ == "__main__":
    print(json.dumps(run_real_data_smoke_validation(), indent=2))
