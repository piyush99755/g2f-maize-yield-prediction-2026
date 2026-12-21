"""Resource-guarded real-data Phase 4.2 phenotype & BLUE feasibility audit runner.

Executes ONLY when live resource guards pass (internal >= 1.5 GiB disk, available
RAM >= 1.0 GiB + peak estimate). Applies numerical thread limits strictly before
importing numpy/pandas/scipy-backed modules. Reconciles historical trait counts,
replication distribution, simple means/variance/SE, within-environment transforms,
and fixed-effect BLUE connectedness/estimability diagnostics across all environments.
Never modifies raw data, never persists large intermediate tables, and never trains models.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from src.data.paths import find_project_root, resolve_all_dataset_paths
from src.data.runtime_guard import (
    ResourceConstraintError,
    apply_thread_limits,
    check_resource_budget,
    load_runtime_config,
    measure_process_memory_mb,
    measure_system_resources,
)


def run_phenotype_and_blue_audit(
    project_root: Path | None = None,
    *,
    estimated_peak_ram_mb: float = 550.0,
) -> dict[str, Any]:
    """Run read-only Phase 4.2 real-data phenotype & BLUE feasibility diagnostics."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    rt_cfg = load_runtime_config(project_root=root)

    # Apply thread limits strictly BEFORE importing numerical libraries
    max_threads = apply_thread_limits(rt_cfg)
    before_snap = measure_system_resources(project_root=root, query_gpu=True)

    result: dict[str, Any] = {
        "status": "pending",
        "max_num_threads": max_threads,
        "resources_before": before_snap.__dict__,
        "blocker": None,
    }

    try:
        check_resource_budget(
            estimated_ram_mb=estimated_peak_ram_mb,
            estimated_disk_mb=0.0,
            cfg=rt_cfg,
            project_root=root,
            task_name="phase_4_2_real_data_phenotype_audit",
        )
    except ResourceConstraintError as exc:
        result["status"] = "deferred_insufficient_resources"
        result["blocker"] = str(exc)
        result["resources_after"] = measure_system_resources(project_root=root, query_gpu=True).__dict__
        return result

    import numpy as np
    import pandas as pd

    from src.data.loaders import load_training_trait
    from src.data.phenotypes import (
        BLUP_DEFERRED_NOTES,
        aggregate_env_hybrid_phenotypes,
        compute_candidate_precision_weights,
        estimate_within_environment_blues,
        transform_within_environment_targets,
    )

    paths = resolve_all_dataset_paths(project_root=root, require_exists=True)
    trait_path = paths["training"]["trait"]

    t_total_0 = time.perf_counter()
    t0 = time.perf_counter()
    trait_df = load_training_trait(trait_path)
    load_sec = time.perf_counter() - t0
    rss_after_load, peak_after_load = measure_process_memory_mb()

    # 1. Aggregation & target audit
    t0 = time.perf_counter()
    agg_res = aggregate_env_hybrid_phenotypes(trait_df)
    agg_sec = time.perf_counter() - t0

    agg_df = agg_res.aggregated_df
    var_valid = agg_df["yield_var"].dropna().to_numpy(dtype=np.float64)
    se_valid = agg_df["yield_se"].dropna().to_numpy(dtype=np.float64)
    mean_vals = agg_df["yield_mean"].to_numpy(dtype=np.float64)

    # 2. Within-environment transformations (pair-level default & plot-level comparison)
    t0 = time.perf_counter()
    pair_tx = transform_within_environment_targets(
        agg_df, env_col="Env", target_col="yield_mean", granularity_basis="pair"
    )
    plot_valid_mask = trait_df["Yield_Mg_ha"].notna() & np.isfinite(
        trait_df["Yield_Mg_ha"].to_numpy(dtype=np.float64, na_value=np.nan)
    )
    plot_tx = transform_within_environment_targets(
        trait_df.loc[plot_valid_mask, ["Env", "Yield_Mg_ha"]],
        env_col="Env",
        target_col="Yield_Mg_ha",
        granularity_basis="plot",
    )
    tx_sec = time.perf_counter() - t0

    # Check mean/std consistency & zero Inf
    def _summarize_tx(tx_res: Any) -> dict[str, Any]:
        tdf = tx_res.transformed_df
        return {
            "diagnostics": tx_res.diagnostics,
            "any_inf_original": bool(np.isinf(tdf["yield_original"].to_numpy(dtype=np.float64)).any()),
            "any_inf_centered": bool(np.isinf(tdf["yield_env_centered"].to_numpy(dtype=np.float64)).any()),
            "any_inf_standardized": bool(np.isinf(tdf["yield_env_standardized"].to_numpy(dtype=np.float64)).any()),
            "standardized_non_nan_count": int(tdf["yield_env_standardized"].notna().sum()),
            "standardized_nan_count": int(tdf["yield_env_standardized"].isna().sum()),
            "mean_of_centered_abs_max_by_env": float(
                tdf.groupby("Env")["yield_env_centered"].mean().abs().max()
            )
            if len(tdf)
            else None,
            "std_of_valid_standardized_dev_max": float(
                (
                    tdf.loc[tdf["yield_env_standardized"].notna()]
                    .groupby("Env")["yield_env_standardized"]
                    .std(ddof=1)
                    - 1.0
                )
                .abs()
                .max()
            )
            if int(tdf["yield_env_standardized"].notna().sum()) > 0
            else None,
        }

    # 3. Fixed-effect BLUE feasibility audit across every historical environment
    t0 = time.perf_counter()
    blue_res = estimate_within_environment_blues(
        trait_df,
        allow_stratum_downgrade=True,
        allow_fallback_to_mean=True,
    )
    blue_sec = time.perf_counter() - t0

    # Release raw plot-level DataFrame immediately before weight summary
    del trait_df
    gc.collect()

    # 4. Candidate precision weights invariant check
    w_df = compute_candidate_precision_weights(agg_df, blue_df=blue_res.blue_df)
    any_inf_weights = any(
        bool(np.isinf(w_df[c].to_numpy(dtype=np.float64, na_value=np.nan)).any())
        for c in w_df.columns
        if pd.api.types.is_numeric_dtype(w_df[c].dtype)
    )

    diag_df = blue_res.env_diagnostics_df
    b_df = blue_res.blue_df

    # Detailed BLUE diagnostics
    non_fallback_env = diag_df.loc[~diag_df["fallback_used"]]
    fallback_env = diag_df.loc[diag_df["fallback_used"]]

    # Inspect every attempted stratum across all environments for connectedness vs residual_df stats
    finest_connected = 0
    finest_disconnected = 0
    finest_other_fail: dict[str, int] = {}
    for attempts in diag_df["attempted_strata"]:
        if not attempts:
            continue
        a0 = attempts[0]
        if int(a0["n_connected_components"]) == 1:
            finest_connected += 1
        else:
            finest_disconnected += 1
        if not a0["ok"]:
            r = str(a0["failure_reason"])
            finest_other_fail[r] = finest_other_fail.get(r, 0) + 1

    # Differences (BLUE - simple mean) on solved blocking environments (non-fallback, blocking != None)
    solved_mask = (~b_df["is_fallback_to_mean"]) & (b_df["blocking_stratum_used"].notna())
    diff_arr = b_df.loc[solved_mask, "blue_minus_mean"].to_numpy(dtype=np.float64)
    abs_diff_arr = np.abs(diff_arr)

    cond_vals = diag_df["condition_number"].dropna().to_numpy(dtype=np.float64)
    res_df_vals = diag_df["residual_df"].to_numpy(dtype=np.int64)

    stratum_counts = (
        diag_df["blocking_stratum_used"].fillna("NONE_OR_FALLBACK").value_counts().to_dict()
    )
    fallback_reason_counts = (
        fallback_env["fallback_reason"].fillna("unknown").value_counts().to_dict()
        if len(fallback_env)
        else {}
    )
    pair_status_counts = b_df["blue_status"].value_counts().to_dict()

    # Quantify non-estimable hybrid contrasts (pairs in fallback environments where blocking failed)
    # and undefined BLUE standard errors
    undefined_blue_se_pairs = int(b_df["blue_se"].isna().sum())
    fallback_pairs = int(b_df["is_fallback_to_mean"].sum())

    # Collect top-20 largest |BLUE - mean| env summaries & all fallback envs for local audit
    fallback_env_list = fallback_env[
        ["Env", "n_plots", "n_hybrids", "n_blocks", "n_connected_components", "residual_df", "fallback_reason"]
    ].to_dict(orient="records")

    coarser_env_list = diag_df.loc[
        diag_df["blue_status"] == "blue_estimated_coarser_stratum",
        ["Env", "n_plots", "n_hybrids", "n_blocks", "residual_df", "blocking_stratum_used", "condition_number"],
    ].to_dict(orient="records")

    rss_final, peak_final = measure_process_memory_mb()
    total_sec = time.perf_counter() - t_total_0

    result.update(
        {
            "status": "passed",
            "trait_source_path": str(trait_path),
            "timings_seconds": {
                "load_trait": round(load_sec, 4),
                "aggregate_env_hybrid": round(agg_sec, 4),
                "within_env_transforms": round(tx_sec, 4),
                "blue_estimation": round(blue_sec, 4),
                "total": round(total_sec, 4),
            },
            "memory_mb": {
                "rss_after_load": rss_after_load,
                "peak_after_load": peak_after_load,
                "rss_final": rss_final,
                "peak_final": peak_final,
            },
            "target_audit": agg_res.target_audit.to_dict(),
            "aggregation_audit": agg_res.audit,
            "simple_stats_summary": {
                "yield_mean_min": float(np.min(mean_vals)),
                "yield_mean_p05": float(np.percentile(mean_vals, 5)),
                "yield_mean_median": float(np.median(mean_vals)),
                "yield_mean_mean": float(np.mean(mean_vals)),
                "yield_mean_p95": float(np.percentile(mean_vals, 95)),
                "yield_mean_max": float(np.max(mean_vals)),
                "valid_var_pair_count": int(len(var_valid)),
                "zero_var_pair_count": int(np.sum(var_valid == 0.0)),
                "yield_var_median": float(np.median(var_valid)) if len(var_valid) else None,
                "yield_var_p95": float(np.percentile(var_valid, 95)) if len(var_valid) else None,
                "yield_se_median": float(np.median(se_valid)) if len(se_valid) else None,
                "yield_se_p95": float(np.percentile(se_valid, 95)) if len(se_valid) else None,
                "single_replicate_var_all_nan": bool(
                    agg_df.loc[agg_df["is_single_replicate"], "yield_var"].isna().all()
                ),
                "single_replicate_se_all_nan": bool(
                    agg_df.loc[agg_df["is_single_replicate"], "yield_se"].isna().all()
                ),
            },
            "within_env_transforms": {
                "pair_basis": _summarize_tx(pair_tx),
                "plot_basis": _summarize_tx(plot_tx),
            },
            "weights_audit": {
                "row_count": int(len(w_df)),
                "any_infinite_weight": any_inf_weights,
                "non_null_counts": {
                    c: int(w_df[c].notna().sum())
                    for c in (
                        "weight_equal",
                        "weight_replicate_count",
                        "weight_sqrt_replicate_count",
                        "raw_inv_se2_defined",
                        "weight_env_pooled_precision",
                        "weight_blue_inv_se2",
                    )
                },
            },
            "blue_audit": {
                "summary": blue_res.summary,
                "selected_stratum_counts": {str(k): int(v) for k, v in stratum_counts.items()},
                "pair_status_counts": {str(k): int(v) for k, v in pair_status_counts.items()},
                "finest_stratum_connected_envs": finest_connected,
                "finest_stratum_disconnected_envs": finest_disconnected,
                "finest_stratum_failure_counts": finest_other_fail,
                "coarser_downgrade_env_count": len(coarser_env_list),
                "fallback_env_count": int(len(fallback_env)),
                "fallback_pair_count": fallback_pairs,
                "undefined_blue_se_pair_count": undefined_blue_se_pairs,
                "non_fallback_env_count": int(len(non_fallback_env)),
                "fallback_reason_counts": {str(k): int(v) for k, v in fallback_reason_counts.items()},
                "residual_df_summary": {
                    "min": int(np.min(res_df_vals)),
                    "p05": float(np.percentile(res_df_vals, 5)),
                    "median": float(np.median(res_df_vals)),
                    "p95": float(np.percentile(res_df_vals, 95)),
                    "max": int(np.max(res_df_vals)),
                    "zero_or_negative_count": int(np.sum(res_df_vals <= 0)),
                },
                "condition_number_summary": {
                    "min": float(np.min(cond_vals)) if len(cond_vals) else None,
                    "median": float(np.median(cond_vals)) if len(cond_vals) else None,
                    "p95": float(np.percentile(cond_vals, 95)) if len(cond_vals) else None,
                    "max": float(np.max(cond_vals)) if len(cond_vals) else None,
                },
                "blue_minus_mean_on_blocking_solved_pairs": {
                    "n_pairs": int(len(diff_arr)),
                    "min": float(np.min(diff_arr)) if len(diff_arr) else None,
                    "p01": float(np.percentile(diff_arr, 1)) if len(diff_arr) else None,
                    "p05": float(np.percentile(diff_arr, 5)) if len(diff_arr) else None,
                    "p25": float(np.percentile(diff_arr, 25)) if len(diff_arr) else None,
                    "median": float(np.median(diff_arr)) if len(diff_arr) else None,
                    "mean": float(np.mean(diff_arr)) if len(diff_arr) else None,
                    "p75": float(np.percentile(diff_arr, 75)) if len(diff_arr) else None,
                    "p95": float(np.percentile(diff_arr, 95)) if len(diff_arr) else None,
                    "p99": float(np.percentile(diff_arr, 99)) if len(diff_arr) else None,
                    "max": float(np.max(diff_arr)) if len(diff_arr) else None,
                    "abs_median": float(np.median(abs_diff_arr)) if len(abs_diff_arr) else None,
                    "abs_p95": float(np.percentile(abs_diff_arr, 95)) if len(abs_diff_arr) else None,
                    "abs_max": float(np.max(abs_diff_arr)) if len(abs_diff_arr) else None,
                    "frac_abs_gt_0_1": float(np.mean(abs_diff_arr > 0.1)) if len(abs_diff_arr) else None,
                    "frac_abs_gt_0_5": float(np.mean(abs_diff_arr > 0.5)) if len(abs_diff_arr) else None,
                    "frac_abs_gt_1_0": float(np.mean(abs_diff_arr > 1.0)) if len(abs_diff_arr) else None,
                },
                "coarser_downgrade_envs": coarser_env_list,
                "fallback_envs": fallback_env_list,
            },
            "blup_status": dict(BLUP_DEFERRED_NOTES),
            "resources_after": measure_system_resources(project_root=root, query_gpu=True).__dict__,
        }
    )
    return result


if __name__ == "__main__":
    print(json.dumps(run_phenotype_and_blue_audit(), indent=2))
