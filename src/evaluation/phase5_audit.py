"""Resource-gated Phase 5 real-data rolling fold & v2 template universe audit runner.

Applies numerical thread limits strictly BEFORE importing numpy/pandas/scipy-backed
modules. Performs ZERO model training and ZERO official submission predictions.
Writes fold composition diagnostics strictly locally under Gitignored ``docs/local/``.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from src.data.paths import find_project_root, load_testing_config, resolve_all_dataset_paths
from src.data.runtime_guard import (
    ResourceConstraintError,
    apply_thread_limits,
    check_resource_budget,
    load_runtime_config,
    measure_process_memory_mb,
    measure_system_resources,
)


def run_phase_5_validation_audit(
    project_root: Path | None = None,
    *,
    outer_years: tuple[int, ...] = (2020, 2022, 2024),
    confirmation_year: int | None = 2024,
    estimated_peak_ram_mb: float = 550.0,
) -> dict[str, Any]:
    """Audit historical rolling folds and official v2 submission template universe."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    rt_cfg = load_runtime_config(project_root=root)

    # CRITICAL: Apply thread limits strictly BEFORE numerical library imports
    max_threads = apply_thread_limits(rt_cfg)
    before_snap = measure_system_resources(project_root=root, query_gpu=True)

    result: dict[str, Any] = {
        "status": "pending",
        "max_num_threads": max_threads,
        "thread_limits_applied_before_numeric_import": True,
        "resources_before": before_snap.__dict__,
        "blocker": None,
    }

    try:
        check_resource_budget(
            estimated_ram_mb=estimated_peak_ram_mb,
            estimated_disk_mb=0.0,
            cfg=rt_cfg,
            project_root=root,
            task_name="phase_5_rolling_fold_audit",
        )
    except ResourceConstraintError as exc:
        result["status"] = "deferred_insufficient_resources"
        result["blocker"] = str(exc)
        result["resources_after"] = measure_system_resources(project_root=root, query_gpu=True).__dict__
        return result

    from src.data.genotypes import GenomicPreprocessor
    from src.data.integrity import validate_submission_template_contract
    from src.data.loaders import (
        load_genotype_2k_numeric,
        load_submission_template,
        load_training_trait,
    )
    from src.evaluation.metrics import UNDEFINED_ENV_POLICY_NOTES
    from src.evaluation.validation import (
        Phase43AblationGuardrails,
        build_rolling_outer_folds,
        verify_fold_isolation,
    )

    t0_total = time.perf_counter()
    paths = resolve_all_dataset_paths(project_root=root, require_exists=True)
    test_cfg = load_testing_config(config_path=root / "configs" / "testing_dataset_config.json")

    t0 = time.perf_counter()
    trait_df = load_training_trait(paths["training"]["trait"])
    geno = load_genotype_2k_numeric(paths["training"]["genotype_2k_numeric"], verify_roundtrip=True)
    sub_df = load_submission_template(paths["testing"]["submission_template"])
    load_sec = time.perf_counter() - t0

    # Verify official v2 template universe separately (zero v1 fallback, row order preserved)
    exp_path = root / "docs" / "local" / "v2_template_expectations.json"
    geno_hyb_set = set(str(h) for h in geno.hybrid_ids)
    sub_rep = validate_submission_template_contract(
        sub_df,
        genotype_hybrid_ids=geno_hyb_set,
        expectations_path=exp_path if exp_path.is_file() else None,
    )

    # Also compute active v2 test hybrid overlap against ALL valid historical trait observations
    # (for direct pair-level denominator comparison with historical rolling folds!)
    valid_hist_hybs = set(
        trait_df.loc[trait_df["Yield_Mg_ha"].notna(), "Hybrid"].dropna().astype(str).unique().tolist()
    )
    sub_unseen_mask = ~sub_df["Hybrid"].astype(str).isin(valid_hist_hybs)
    sub_unique_hybs = sorted(sub_df["Hybrid"].astype(str).unique().tolist())
    sub_unseen_hybs = [h for h in sub_unique_hybs if h not in valid_hist_hybs]
    env_sizes_v2 = sub_df.groupby("Env").size().to_numpy()
    v2_template_summary: dict[str, Any] = {
        "active_version": test_cfg["active_version"],
        "allow_fallback_to_v1": bool(test_cfg["allow_fallback_to_v1"]),
        "contract_ok": sub_rep.ok,
        "errors": sub_rep.errors,
        "warnings": sub_rep.warnings,
        "metrics": sub_rep.metrics,
        "env_size_min": int(env_sizes_v2.min()),
        "env_size_median": pd_median_safe(env_sizes_v2),
        "env_size_max": int(env_sizes_v2.max()),
        "pairs_seen_valid_hist_yield": int((~sub_unseen_mask).sum()),
        "pairs_unseen_valid_hist_yield": int(sub_unseen_mask.sum()),
        "pairs_unseen_pct": round(100.0 * float(sub_unseen_mask.mean()), 2),
        "unique_hybrids_unseen_valid_hist_yield": len(sub_unseen_hybs),
        "unique_hybrids_unseen_pct": round(100.0 * len(sub_unseen_hybs) / len(sub_unique_hybs), 2),
    }
    del sub_df
    gc.collect()

    # Construct rolling outer historical folds (ZERO model fitting!)
    t0 = time.perf_counter()
    folds = build_rolling_outer_folds(
        trait_df,
        geno,
        outer_years=outer_years,
        confirmation_year=confirmation_year,
    )
    fold_build_sec = time.perf_counter() - t0

    fold_manifests: list[dict[str, Any]] = []
    isolation_checks: list[dict[str, Any]] = []
    refit_geno_checks: list[dict[str, Any]] = []

    for bundle in folds:
        iso = verify_fold_isolation(bundle)
        isolation_checks.append(iso)

        # Verify fold-local genomic preprocessor refits strictly on unique training hybrids
        # (proving Year <= 2023 dev ref is NOT reused across folds!)
        t_g = time.perf_counter()
        tr_hybs = bundle.train_env_hybrid_df["Hybrid"].astype(str).unique().tolist()
        pp = GenomicPreprocessor(exclude_monomorphic=True, exclude_all_missing=True).fit(geno, tr_hybs)
        g_sec = time.perf_counter() - t_g
        refit_geno_checks.append(
            {
                "fold_id": bundle.spec.fold_id,
                "n_unique_train_hybrids_input": len(tr_hybs),
                "n_train_hybrids_in_geno": pp.state.n_training_hybrids_found,
                "n_train_hybrids_missing_geno": pp.state.n_training_hybrids_missing_genotype,
                "n_retained_markers": len(pp.state.retained_marker_ids),
                "excluded_marker_counts": pp.state.excluded_marker_counts,
                "vanraden_denom_c_a": round(pp.state.vanraden_denom_c_a, 6),
                "fit_seconds": round(g_sec, 4),
            }
        )
        fold_manifests.append(bundle.diagnostics)

    del trait_df, geno, folds
    gc.collect()

    rss_final, peak_final = measure_process_memory_mb()
    total_sec = time.perf_counter() - t0_total
    after_snap = measure_system_resources(
        target_path=Path(paths["training"]["directory"]), query_gpu=True
    )

    result.update(
        {
            "status": "passed" if sub_rep.ok else "failed_template_contract",
            "models_trained": False,
            "official_predictions_generated": False,
            "metric_policy_notes": UNDEFINED_ENV_POLICY_NOTES,
            "phase_4_3_ablation_guardrails": Phase43AblationGuardrails().__dict__,
            "v2_template_universe": v2_template_summary,
            "outer_folds": fold_manifests,
            "isolation_checks": isolation_checks,
            "fold_local_genotype_refit_checks": refit_geno_checks,
            "timings_seconds": {
                "load_inputs": round(load_sec, 4),
                "build_outer_folds": round(fold_build_sec, 4),
                "total": round(total_sec, 4),
            },
            "memory_mb": {
                "rss_final": rss_final,
                "peak_final": peak_final,
            },
            "resources_after": after_snap.__dict__,
        }
    )
    return result


def pd_median_safe(arr: Any) -> float:
    import numpy as np

    return float(np.median(arr))


if __name__ == "__main__":
    print(json.dumps(run_phase_5_validation_audit(), indent=2))
