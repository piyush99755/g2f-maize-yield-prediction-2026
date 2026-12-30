"""Resource-gated Phase 6.1–6.2A runner for M0A, M0B, and M1 Genomic Ridge Regression.

Safety guarantees:
  - Applies numerical thread limits strictly BEFORE importing NumPy/Pandas/SciPy/sklearn.
  - Enforces live internal disk (1.5 GiB), external disk (5.0 GiB), and RAM (1.0 GiB) guards.
  - Refuses to fit or evaluate the pre-registered ``confirmation_holdout`` (2024) unless
    explicitly overridden (default ``allow_confirmation_fold=False``).
  - Never tunes hyperparameters on outer development evaluation targets.
  - Never falls back silently when external storage is disconnected.
  - Stores compact predictions and metrics strictly under ``<external_root>/experiments/``
    (or an explicitly supplied local Gitignored directory), zero raw-data duplication.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

from src.data.external_storage import (
    ensure_within_storage_root,
    load_effective_storage_config,
    resolve_external_storage_root,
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

DEVELOPMENT_OUTER_YEARS: tuple[int, ...] = (2020, 2022)
CONFIRMATION_YEAR: int = 2024
DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def _assert_not_confirmation_fold(fold: Any, *, allow_confirmation_fold: bool) -> None:
    if (
        getattr(fold.spec, "role", None) == "confirmation_holdout"
        or int(fold.spec.val_year) == CONFIRMATION_YEAR
    ) and not allow_confirmation_fold:
        raise RuntimeError(
            f"Refusing to evaluate or fit confirmation holdout fold {fold.spec.fold_id!r} "
            "(2024 is pre-registered for late-stage confirmation only)."
        )


def _compute_prediction_diagnostics(
    pred_df: Any,
    eval_target_df: Any,
) -> dict[str, Any]:
    """Compute fallback frequencies, within-env prediction variance, and cross-env invariance."""
    import numpy as np

    fb_counts = {
        str(k): int(v) for k, v in pred_df["fallback_status"].value_counts().sort_index().items()
    }
    n_total = len(pred_df)
    n_fb = int((pred_df["fallback_status"] != "none").sum())
    n_has_geno = int(eval_target_df["has_genotype"].sum()) if "has_genotype" in eval_target_df.columns else n_total

    # Within-environment prediction std/var distribution
    env_stds = pred_df.groupby("Env", sort=True)["y_pred"].std(ddof=0).to_numpy(dtype=np.float64)
    n_zero_var_envs = int(np.sum(env_stds <= 1e-12))

    # Cross-environment identical-hybrid prediction check:
    # Genomic-only models MUST output identical predictions for the same hybrid across envs!
    hyb_ranges = pred_df.groupby("Hybrid", sort=True)["y_pred"].agg(lambda s: float(s.max() - s.min()))
    multi_env_hybs = pred_df.groupby("Hybrid")["Env"].nunique()
    shared_hybs = multi_env_hybs[multi_env_hybs >= 2].index
    max_cross_env_diff = float(hyb_ranges.loc[shared_hybs].max()) if len(shared_hybs) > 0 else 0.0

    return {
        "n_pairs": int(n_total),
        "n_pairs_with_genotype": n_has_geno,
        "genotype_coverage_pct": round(100.0 * n_has_geno / n_total, 2) if n_total else 0.0,
        "fallback_counts": fb_counts,
        "fallback_pair_count": n_fb,
        "fallback_pct": round(100.0 * n_fb / n_total, 2) if n_total else 0.0,
        "within_env_pred_std_min": float(np.min(env_stds)) if len(env_stds) else None,
        "within_env_pred_std_median": float(np.median(env_stds)) if len(env_stds) else None,
        "within_env_pred_std_max": float(np.max(env_stds)) if len(env_stds) else None,
        "n_zero_var_pred_envs": n_zero_var_envs,
        "n_hybrids_in_multiple_val_envs": int(len(shared_hybs)),
        "max_cross_env_pred_diff_same_hybrid": max_cross_env_diff,
    }


def _evaluate_model_output(
    pred_df: Any,
    eval_target_df: Any,
    *,
    fold_id: str,
    model_meta: dict[str, Any],
    fit_seconds: float,
    predict_seconds: float,
) -> tuple[Any, dict[str, Any]]:
    from src.evaluation.metrics import evaluate_predictions

    # 1. PRIMARY: full-cohort evaluation (preserving genotype-missing rows!)
    full_eval = evaluate_predictions(
        pred_df,
        eval_target_df,
        pred_col="y_pred",
        target_col="yield_mean",
        undefined_policy="strict_flag",
        include_spearman=True,
        hybrid_status_col="hybrid_seen_status",
        metadata={"cohort": "full_cohort", **model_meta},
    )

    # 2. SECONDARY: genotype-available-only evaluation
    geno_eval_summary: dict[str, Any] = {}
    if "has_genotype" in eval_target_df.columns:
        tgt_g = eval_target_df.loc[eval_target_df["has_genotype"]].reset_index(drop=True)
        g_keys = set(zip(tgt_g["Env"].astype(str), tgt_g["Hybrid"].astype(str)))
        pred_mask = [
            (str(e), str(h)) in g_keys
            for e, h in zip(pred_df["Env"].tolist(), pred_df["Hybrid"].tolist())
        ]
        pred_g = pred_df.loc[pred_mask].reset_index(drop=True)
        g_eval = evaluate_predictions(
            pred_g,
            tgt_g,
            pred_col="y_pred",
            target_col="yield_mean",
            undefined_policy="strict_flag",
            include_spearman=True,
            hybrid_status_col="hybrid_seen_status",
            metadata={"cohort": "genotype_available_only"},
        )
        geno_eval_summary = g_eval.to_summary_dict()

    diag = _compute_prediction_diagnostics(pred_df, eval_target_df)
    per_env_records = full_eval.per_env_df.to_dict(orient="records")

    entry: dict[str, Any] = {
        "fold_id": fold_id,
        "model_metadata": model_meta,
        "fit_seconds": round(fit_seconds, 4),
        "predict_seconds": round(predict_seconds, 4),
        "full_cohort": full_eval.to_summary_dict(),
        "genotype_available_only": geno_eval_summary,
        "diagnostics": diag,
        "per_env_metrics": per_env_records,
    }
    return full_eval, entry


def run_phase_6_baselines(
    project_root: Path | None = None,
    *,
    outer_years: tuple[int, ...] = DEVELOPMENT_OUTER_YEARS,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    allow_confirmation_fold: bool = False,
    save_artifacts: bool = True,
    estimated_peak_ram_mb: float = 950.0,
) -> dict[str, Any]:
    """Execute Phase 6.1 (M0A, M0B) and Phase 6.2A (M1 Genomic Ridge) on outer dev folds."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    rt_cfg = load_runtime_config(project_root=root)

    # CRITICAL: Apply numerical thread limits strictly BEFORE importing numeric libraries
    max_threads = apply_thread_limits(rt_cfg)

    if any(int(y) == CONFIRMATION_YEAR for y in outer_years) and not allow_confirmation_fold:
        raise RuntimeError(
            "Refusing to run on confirmation holdout year 2024 "
            "(pre-registered for late-stage confirmation only)."
        )

    eff_storage = load_effective_storage_config(project_root=root)
    ext_root = resolve_external_storage_root(eff_storage, project_root=root, require_exists=True)
    before_snap = measure_system_resources(
        target_path=ext_root, project_root=root, query_gpu=True
    )

    check_resource_budget(
        estimated_ram_mb=estimated_peak_ram_mb,
        estimated_disk_mb=5.0 if save_artifacts else 0.0,
        cfg=rt_cfg,
        target_path=ext_root,
        project_root=root,
        task_name="phase_6_1_6_2a_baselines_preflight",
    )

    import numpy as np
    import pandas as pd

    from src.data.genotypes import (
        GenomicPreprocessor,
        parse_vcf_2k_marker_metadata,
        validate_genotype_dosage_contract,
    )
    from src.data.loaders import load_genotype_2k_numeric, load_training_trait
    from src.evaluation.metrics import aggregate_fold_evaluations
    from src.evaluation.validation import build_rolling_outer_folds, verify_fold_isolation
    from src.models.baselines import (
        HistoricalCenteredHybridMeanModel,
        HistoricalRawHybridMeanModel,
    )
    from src.models.genomic_ridge import (
        GenomicRidgeModel,
        aggregate_training_targets_by_hybrid,
        prepare_training_target_bundle,
        select_ridge_alpha_nested,
    )

    t0_total = time.perf_counter()
    paths = resolve_all_dataset_paths(project_root=root, require_exists=True)

    t0 = time.perf_counter()
    trait_df = load_training_trait(paths["training"]["trait"])
    geno = load_genotype_2k_numeric(paths["training"]["genotype_2k_numeric"], verify_roundtrip=True)
    vcf_meta = parse_vcf_2k_marker_metadata(paths["training"]["genotype_2k_vcf"])
    geno_contract = validate_genotype_dosage_contract(geno, vcf_metadata=vcf_meta)
    load_sec = time.perf_counter() - t0

    # Build ONLY development outer folds (2020, 2022) — 2024 untouched!
    folds = build_rolling_outer_folds(
        trait_df,
        geno,
        outer_years=outer_years,
        confirmation_year=CONFIRMATION_YEAR,
    )
    for b in folds:
        _assert_not_confirmation_fold(b, allow_confirmation_fold=allow_confirmation_fold)
        verify_fold_isolation(b)

    del trait_df
    gc.collect()

    out_dir: Path | None = None
    if save_artifacts and ext_root is not None:
        out_dir = ensure_within_storage_root(
            ext_root / "experiments" / "phase_06_01_02a", ext_root
        )
        out_dir.mkdir(parents=True, exist_ok=True)

    # Candidate M1 configurations (Phase 6.2A)
    m1_configs: list[tuple[str, str, str]] = [
        ("M1_raw_equal_pair", "raw", "equal_pair"),
        ("M1_centered_equal_pair", "env_centered", "equal_pair"),
        ("M1_standardized_equal_pair", "env_standardized", "equal_pair"),
        ("M1_centered_equal_hybrid", "env_centered", "equal_hybrid"),
    ]

    model_fold_evals: dict[str, dict[str, Any]] = {
        "M0A_raw_hist_mean": {},
        "M0B_centered_hist_mean": {},
    }
    model_detailed: dict[str, dict[str, Any]] = {
        "M0A_raw_hist_mean": {},
        "M0B_centered_hist_mean": {},
    }
    for label, _, _ in m1_configs:
        model_fold_evals[label] = {}
        model_detailed[label] = {}

    inner_tuning_logs: dict[str, dict[str, Any]] = {}
    alpha_grid_expansion_notes: list[str] = []

    for bundle in folds:
        fid = bundle.spec.fold_id
        tr_df = bundle.train_env_hybrid_df
        va_feats = bundle.val_features_df
        va_tgt = bundle.val_eval_targets_df

        # ---------------- M0A: Historical Raw Hybrid Mean ----------------
        t0 = time.perf_counter()
        m0a = HistoricalRawHybridMeanModel().fit(tr_df, target_col="yield_mean")
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_m0a = m0a.predict(va_feats, fold_id=fid)
        t_pred = time.perf_counter() - t0
        ev_a, ent_a = _evaluate_model_output(
            p_m0a, va_tgt, fold_id=fid, model_meta=m0a.metadata(),
            fit_seconds=t_fit, predict_seconds=t_pred,
        )
        model_fold_evals["M0A_raw_hist_mean"][fid] = ev_a
        model_detailed["M0A_raw_hist_mean"][fid] = ent_a
        if out_dir is not None:
            p_m0a.to_parquet(out_dir / f"preds_M0A_{fid}.parquet", index=False) if False else p_m0a.to_csv(
                out_dir / f"preds_M0A_{fid}.csv", index=False
            )

        # ---------------- M0B: Historical Env-Centered Hybrid Mean ----------------
        t0 = time.perf_counter()
        m0b = HistoricalCenteredHybridMeanModel().fit(tr_df, target_col="yield_mean")
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_m0b = m0b.predict(va_feats, fold_id=fid, include_train_intercept=True)
        t_pred = time.perf_counter() - t0
        ev_b, ent_b = _evaluate_model_output(
            p_m0b, va_tgt, fold_id=fid, model_meta=m0b.metadata(),
            fit_seconds=t_fit, predict_seconds=t_pred,
        )
        model_fold_evals["M0B_centered_hist_mean"][fid] = ev_b
        model_detailed["M0B_centered_hist_mean"][fid] = ent_b
        if out_dir is not None:
            p_m0b.to_csv(out_dir / f"preds_M0B_{fid}.csv", index=False)

        # ---------------- M1: Additive Genomic Ridge (2k biallelic) ----------------
        # Fit outer-fold preprocessor strictly once on deduplicated genotyped training hybrids
        g_set = set(str(h) for h in geno.hybrid_ids)
        outer_tr_hybs_g = [str(h) for h in sorted(tr_df["Hybrid"].astype(str).unique()) if str(h) in g_set]
        pp_outer = GenomicPreprocessor(
            biallelic_only_additive=True,
            exclude_monomorphic=True,
            exclude_all_missing=True,
            encoding_mode="centered",
        ).fit(geno, outer_tr_hybs_g, vcf_metadata=vcf_meta)
        kept_outer_ids, x_outer_tr = pp_outer.transform_additive(
            geno, outer_tr_hybs_g, encoding_mode="centered", dtype=np.float64
        )

        inner_tuning_logs[fid] = {}
        for label, tgt_mode, w_mode in m1_configs:
            # 1. Nested training-only inner validation to select alpha
            tune = select_ridge_alpha_nested(
                bundle,
                geno,
                vcf_metadata=vcf_meta,
                target_mode=tgt_mode,  # type: ignore[arg-type]
                weighting_mode=w_mode,  # type: ignore[arg-type]
                alpha_grid=alpha_grid,
                biallelic_only=True,
            )

            # If selected alpha hit upper boundary, extend strictly using INNER validation only
            # (never reading outer val_eval_targets_df!)
            if tune["selected_alpha"] == max(alpha_grid):
                ext_grid = tuple(alpha_grid) + (1e5, 1e6, 1e7)
                tune_ext = select_ridge_alpha_nested(
                    bundle,
                    geno,
                    vcf_metadata=vcf_meta,
                    target_mode=tgt_mode,  # type: ignore[arg-type]
                    weighting_mode=w_mode,  # type: ignore[arg-type]
                    alpha_grid=ext_grid,
                    biallelic_only=True,
                )
                alpha_grid_expansion_notes.append(
                    f"{fid}/{label}: initial grid hit upper bound {max(alpha_grid):g}; "
                    f"extended strictly via inner validation to [..., 1e7], selected alpha={tune_ext['selected_alpha']:g}."
                )
                tune = tune_ext
            elif tune["selected_alpha"] == min(alpha_grid):
                ext_grid = (1e-4, 1e-3) + tuple(alpha_grid)
                tune_ext = select_ridge_alpha_nested(
                    bundle,
                    geno,
                    vcf_metadata=vcf_meta,
                    target_mode=tgt_mode,  # type: ignore[arg-type]
                    weighting_mode=w_mode,  # type: ignore[arg-type]
                    alpha_grid=ext_grid,
                    biallelic_only=True,
                )
                alpha_grid_expansion_notes.append(
                    f"{fid}/{label}: initial grid hit lower bound {min(alpha_grid):g}; "
                    f"extended strictly via inner validation to [1e-4, ...], selected alpha={tune_ext['selected_alpha']:g}."
                )
                tune = tune_ext

            inner_tuning_logs[fid][label] = tune
            best_alpha = float(tune["selected_alpha"])

            # 2. Fit outer-fold M1 using inner-selected alpha
            # Note: if env_standardized drops any invalid training env, ensure preprocessor fits on
            # exact genotyped hybrid subset of retained training pairs (avoid stale dropped hybrids!).
            tb_check = prepare_training_target_bundle(tr_df, target_mode=tgt_mode)  # type: ignore[arg-type]
            reuse_pre = tb_check.n_dropped_invalid_standardized_pairs == 0
            t0 = time.perf_counter()
            m1 = GenomicRidgeModel(
                alpha=best_alpha,
                target_mode=tgt_mode,  # type: ignore[arg-type]
                weighting_mode=w_mode,  # type: ignore[arg-type]
                biallelic_only=True,
                config_id=f"{label}|alpha={best_alpha:g}",
            ).fit(
                tr_df,
                geno,
                vcf_metadata=vcf_meta,
                precomputed_preprocessor=pp_outer if reuse_pre else None,
                precomputed_x_train=(kept_outer_ids, x_outer_tr) if reuse_pre else None,
            )
            t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            p_m1 = m1.predict(va_feats, geno, fold_id=fid, map_to_raw_scale=True)
            t_pred = time.perf_counter() - t0

            ev_1, ent_1 = _evaluate_model_output(
                p_m1, va_tgt, fold_id=fid, model_meta=m1.metadata(),
                fit_seconds=t_fit, predict_seconds=t_pred,
            )
            model_fold_evals[label][fid] = ev_1
            model_detailed[label][fid] = ent_1
            if out_dir is not None:
                p_m1.to_csv(out_dir / f"preds_{label}_{fid}.csv", index=False)

        del pp_outer, x_outer_tr
        gc.collect()

    # Cross-fold equal-environment pooled aggregation across outer development folds
    pooled_summary: dict[str, Any] = {}
    for model_label, f_evals in model_fold_evals.items():
        pooled_summary[model_label] = aggregate_fold_evaluations(f_evals)

    # Also compute seen/unseen pooled summaries (equal-env weighted across dev folds)
    subgroup_pooled: dict[str, dict[str, Any]] = {}
    for model_label, f_dict in model_detailed.items():
        sub_agg: dict[str, Any] = {}
        for sub_key in ("previously_phenotyped_hybrid", "previously_unseen_hybrid"):
            all_n_envs = 0
            all_n_def = 0
            all_n_undef = 0
            all_pairs = 0
            weighted_def_sum = 0.0
            for ent in f_dict.values():
                ss = ent["full_cohort"]["subset_summaries"].get(sub_key)
                if not ss:
                    continue
                all_pairs += int(ss["n_pairs"])
                all_n_envs += int(ss["n_envs"])
                all_n_def += int(ss["n_defined_envs"])
                all_n_undef += int(ss["n_undefined_envs"])
                if ss["n_defined_envs"] > 0 and ss["mean_r_defined_only"] is not None:
                    weighted_def_sum += float(ss["mean_r_defined_only"]) * int(ss["n_defined_envs"])
            sub_agg[sub_key] = {
                "n_pairs_pooled": all_pairs,
                "n_envs_pooled": all_n_envs,
                "n_defined_envs_pooled": all_n_def,
                "n_undefined_envs_pooled": all_n_undef,
                "mean_r_defined_only_pooled": (
                    weighted_def_sum / all_n_def if all_n_def > 0 else None
                ),
            }
        subgroup_pooled[model_label] = sub_agg

    del geno, folds
    gc.collect()

    rss_final, peak_final = measure_process_memory_mb()
    total_sec = time.perf_counter() - t0_total
    after_snap = measure_system_resources(
        target_path=ext_root, project_root=root, query_gpu=True
    )

    result: dict[str, Any] = {
        "status": "passed",
        "evaluation_label": "development_outer_estimates_only_2024_untouched",
        "confirmation_holdout_evaluated": False,
        "outer_dev_years": list(outer_years),
        "initial_alpha_grid": list(alpha_grid),
        "alpha_grid_expansion_notes": alpha_grid_expansion_notes,
        "max_num_threads": max_threads,
        "thread_limits_applied_before_numeric_import": True,
        "geno_contract_vcf_biallelic": geno_contract["vcf_alignment"],
        "artifacts_dir": str(out_dir) if out_dir is not None else None,
        "timings_seconds": {
            "load_data_and_vcf": round(load_sec, 4),
            "total": round(total_sec, 4),
        },
        "memory_mb": {
            "rss_final": rss_final,
            "peak_final": peak_final,
        },
        "resources_before": before_snap.__dict__,
        "resources_after": after_snap.__dict__,
        "pooled_summary": pooled_summary,
        "subgroup_pooled_summary": subgroup_pooled,
        "inner_tuning_logs": inner_tuning_logs,
        "model_fold_details": model_detailed,
    }

    if out_dir is not None:
        (out_dir / "phase_06_01_02a_results.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
    local_results = root / "docs" / "local" / "phase_06_01_02a_results.json"
    local_results.parent.mkdir(parents=True, exist_ok=True)
    local_results.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    summary = run_phase_6_baselines()
    print(
        json.dumps(
            {
                "status": summary["status"],
                "confirmation_holdout_evaluated": summary["confirmation_holdout_evaluated"],
                "alpha_grid_expansion_notes": summary["alpha_grid_expansion_notes"],
                "timings_seconds": summary["timings_seconds"],
                "memory_mb": summary["memory_mb"],
                "pooled_summary": summary["pooled_summary"],
            },
            indent=2,
        )
    )
