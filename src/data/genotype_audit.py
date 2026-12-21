"""Resource-gated Phase 4.3 real-data genotype diagnostics and extreme BLUE follow-up.

Runs sequentially with numerical thread limits applied strictly BEFORE importing
numpy/pandas/scipy-backed modules. Uses an explicitly designated development-only
historical reference subset (NOT a final competition validation split) to benchmark
fit/transform, imputation, additive/dominance encodings, and progressively larger
GRM blocks without persisting full genomic matrices or modifying raw data.

Also executes the Phase 4.2 scientific follow-up inspecting the largest absolute
|BLUE - simple_mean| adjustments (replication counts, chosen block strata, residual
degrees of freedom, block-effect estimates, SEs, and condition numbers) without
removing, clipping, or relabeling any phenotype.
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


def run_phase_4_3_real_data_audit(
    project_root: Path | None = None,
    *,
    dev_ref_max_year: int = 2023,
    grm_benchmark_sizes: tuple[int, ...] = (256, 512, 1024, 2048),
) -> dict[str, Any]:
    """Execute resource-gated Phase 4.3 genotype diagnostics + Phase 4.2 extreme BLUE follow-up."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    rt_cfg = load_runtime_config(project_root=root)

    # CRITICAL: apply thread limits strictly BEFORE importing numerical libraries
    max_threads = apply_thread_limits(rt_cfg)
    before_snap = measure_system_resources(project_root=root, query_gpu=True)

    result: dict[str, Any] = {
        "status": "pending",
        "max_num_threads": max_threads,
        "thread_limits_applied_before_numeric_import": True,
        "dev_reference_subset_note": (
            f"Development-only historical reference subset (valid-yield hybrids in Year <= {dev_ref_max_year}); "
            "NOT a final competition validation split."
        ),
        "resources_before": before_snap.__dict__,
        "blocker": None,
    }

    try:
        check_resource_budget(
            estimated_ram_mb=550.0,
            estimated_disk_mb=0.0,
            cfg=rt_cfg,
            project_root=root,
            task_name="phase_4_3_genotype_and_blue_audit_preflight",
        )
    except ResourceConstraintError as exc:
        result["status"] = "deferred_insufficient_resources"
        result["blocker"] = str(exc)
        result["resources_after"] = measure_system_resources(project_root=root, query_gpu=True).__dict__
        return result

    import numpy as np
    import pandas as pd

    from src.data.genotypes import (
        GenomicPreprocessor,
        audit_exact_hybrid_coverage,
        audit_parent_aware_feasibility,
        compute_additive_cross_grm,
        compute_additive_grm_diagonal,
        compute_marker_qc,
        compute_vanraden_additive_grm,
        compute_vitezica_dominance_grm,
        parse_vcf_2k_marker_metadata,
        validate_genotype_dosage_contract,
    )
    from src.data.loaders import (
        load_genotype_2k_numeric,
        load_submission_template,
        load_training_trait,
    )
    from src.data.phenotypes import (
        _build_nested_blocking_candidates,
        _solve_connected_blue_schur,
        estimate_within_environment_blues,
        select_valid_yield_observations,
    )

    paths = resolve_all_dataset_paths(project_root=root, require_exists=True)

    # ------------------------------------------------------------------
    # Step A: Load trait & v2 template IDs for coverage + parent + BLUE follow-up
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    trait_df = load_training_trait(paths["training"]["trait"])
    sub_df = load_submission_template(paths["testing"]["submission_template"])
    load_trait_sec = time.perf_counter() - t0

    all_trait_hybrids = sorted(trait_df["Hybrid"].dropna().astype(str).unique().tolist())
    valid_sel = select_valid_yield_observations(trait_df).valid_df
    valid_yield_hybrids = sorted(valid_sel["Hybrid"].dropna().astype(str).unique().tolist())
    dev_ref_hybrids = sorted(
        valid_sel.loc[valid_sel["Year"] <= dev_ref_max_year, "Hybrid"].dropna().astype(str).unique().tolist()
    )
    dev_eval_hybrids_raw = sorted(
        set(
            valid_sel.loc[valid_sel["Year"] > dev_ref_max_year, "Hybrid"].dropna().astype(str).unique().tolist()
        )
        - set(dev_ref_hybrids)
    )
    test_hybrids = sorted(sub_df["Hybrid"].dropna().astype(str).unique().tolist())
    del sub_df
    gc.collect()

    # ------------------------------------------------------------------
    # Step B: Load 2k numeric genotype + stream small 2k VCF fixed metadata
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    geno = load_genotype_2k_numeric(paths["training"]["genotype_2k_numeric"], verify_roundtrip=True)
    geno_load_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    vcf_meta = parse_vcf_2k_marker_metadata(paths["training"]["genotype_2k_vcf"])
    vcf_meta_sec = time.perf_counter() - t0

    dosage_contract = validate_genotype_dosage_contract(geno, vcf_metadata=vcf_meta)
    hybrid_coverage = audit_exact_hybrid_coverage(
        geno,
        historical_trait_hybrids=all_trait_hybrids,
        valid_yield_hybrids=valid_yield_hybrids,
        test_template_hybrids=test_hybrids,
    )
    parent_feasibility = audit_parent_aware_feasibility(
        trait_df,
        test_hybrid_ids=test_hybrids,
        genotype_hybrid_ids=[str(h) for h in geno.hybrid_ids],
    )

    # Full-panel read-only marker & hybrid QC (duplicate profiling + VCF biallelic split)
    t0 = time.perf_counter()
    full_qc = compute_marker_qc(geno, vcf_metadata=vcf_meta, compute_duplicates=True)
    full_qc_sec = time.perf_counter() - t0

    mdf = full_qc.marker_df
    hdf = full_qc.hybrid_df
    geno_qc_summary = {
        **full_qc.summary,
        "qc_runtime_seconds": round(full_qc_sec, 4),
        "marker_missing_rate_quantiles": {
            q: float(np.nanpercentile(mdf["missing_rate"].to_numpy(dtype=np.float64), p))
            for q, p in [("p00", 0), ("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99), ("p100", 100)]
        },
        "hybrid_missing_rate_quantiles": {
            q: float(np.nanpercentile(hdf["missing_rate"].to_numpy(dtype=np.float64), p))
            for q, p in [("p00", 0), ("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99), ("p100", 100)]
        },
        "n_markers_gt_20pct_missing": int((mdf["missing_rate"] > 0.20).sum()),
        "n_markers_gt_50pct_missing": int((mdf["missing_rate"] > 0.50).sum()),
        "n_biallelic_maf_lt_0_01": int((mdf["biallelic_maf"] < 0.01).sum()),
        "n_biallelic_maf_lt_0_05": int((mdf["biallelic_maf"] < 0.05).sum()),
        "multiallelic_nonmajor_freq_summary": {
            "count": int(mdf["collapsed_nonmajor_freq"].notna().sum()),
            "min": float(mdf["collapsed_nonmajor_freq"].min())
            if int(mdf["collapsed_nonmajor_freq"].notna().sum())
            else None,
            "median": float(mdf["collapsed_nonmajor_freq"].median())
            if int(mdf["collapsed_nonmajor_freq"].notna().sum())
            else None,
            "max": float(mdf["collapsed_nonmajor_freq"].max())
            if int(mdf["collapsed_nonmajor_freq"].notna().sum())
            else None,
        },
        "chromosome_marker_counts": {
            str(k): int(v) for k, v in mdf["chrom"].value_counts().sort_index().items()
        },
    }

    # ------------------------------------------------------------------
    # Step C: Dev-only inductive fit/transform + encoding + GRM benchmarks
    # ------------------------------------------------------------------
    geno_id_set = set(str(h) for h in geno.hybrid_ids)
    dev_eval_hybrids = [h for h in dev_eval_hybrids_raw if h in geno_id_set]

    t0 = time.perf_counter()
    pp = GenomicPreprocessor(
        max_marker_missing_rate=None,
        min_maf=None,
        exclude_monomorphic=True,
        exclude_all_missing=True,
        exclude_multiallelic_for_dominance=True,
        encoding_mode="centered",
    ).fit(geno, dev_ref_hybrids, vcf_metadata=vcf_meta)
    fit_sec = time.perf_counter() - t0
    st = pp.state

    t0 = time.perf_counter()
    _, x_unc = pp.transform_additive(geno, st.training_hybrid_ids, encoding_mode="uncentered", dtype=np.float32)
    unc_sec = time.perf_counter() - t0
    unc_mb = round(x_unc.nbytes / (1024 * 1024), 4)
    del x_unc

    t0 = time.perf_counter()
    _, x_ctr = pp.transform_additive(geno, st.training_hybrid_ids, encoding_mode="centered", dtype=np.float32)
    ctr_sec = time.perf_counter() - t0
    ctr_mb = round(x_ctr.nbytes / (1024 * 1024), 4)
    del x_ctr

    t0 = time.perf_counter()
    _, x_std = pp.transform_additive(geno, st.training_hybrid_ids, encoding_mode="standardized", dtype=np.float32)
    std_sec = time.perf_counter() - t0
    std_mb = round(x_std.nbytes / (1024 * 1024), 4)
    del x_std

    t0 = time.perf_counter()
    _, dom_mkrs, d_vit = pp.transform_dominance(geno, st.training_hybrid_ids, mode="vitezica", dtype=np.float32)
    dom_sec = time.perf_counter() - t0
    dom_mb = round(d_vit.nbytes / (1024 * 1024), 4)
    del d_vit

    t0 = time.perf_counter()
    _, _, d_het = pp.transform_dominance(geno, st.training_hybrid_ids, mode="simple_het", dtype=np.float32)
    het_sec = time.perf_counter() - t0
    del d_het
    gc.collect()

    # Cross-kernel transform on test hybrids (zero leakage — uses frozen dev_ref params)
    _, te_diag = compute_additive_grm_diagonal(pp, geno, test_hybrids)

    # Progressively larger GRM benchmarks (float64 & resource-gated)
    grm_benchmarks: list[dict[str, Any]] = []
    sizes_to_run = [n for n in grm_benchmark_sizes if n <= len(st.training_hybrid_ids)]
    for n_sub in sizes_to_run:
        sub_ids = st.training_hybrid_ids[:n_sub]
        est_mb = (n_sub * n_sub * 8) / (1024 * 1024) + 120.0
        entry: dict[str, Any] = {"n_hybrids": n_sub, "estimated_kernel_plus_buf_mb": round(est_mb, 2)}
        try:
            check_resource_budget(
                estimated_ram_mb=est_mb,
                estimated_disk_mb=0.0,
                cfg=rt_cfg,
                project_root=root,
                task_name=f"grm_bench_{n_sub}",
            )
            t0 = time.perf_counter()
            ga = compute_vanraden_additive_grm(
                pp,
                geno,
                train_hybrid_ids=sub_ids,
                block_size=512,
                out_dtype=np.float64,
                check_psd_eig=(n_sub <= 1024),
                enforce_resource_guard=True,
            )
            ta = time.perf_counter() - t0

            t0 = time.perf_counter()
            gd = compute_vitezica_dominance_grm(
                pp,
                geno,
                train_hybrid_ids=sub_ids,
                block_size=512,
                out_dtype=np.float64,
                check_psd_eig=(n_sub <= 1024),
                enforce_resource_guard=True,
            )
            td = time.perf_counter() - t0

            t0 = time.perf_counter()
            gc_te = compute_additive_cross_grm(
                pp,
                geno,
                test_hybrids,
                train_hybrid_ids=sub_ids,
                block_size=512,
                out_dtype=np.float64,
                enforce_resource_guard=True,
            )
            tc = time.perf_counter() - t0

            rss_now, peak_now = measure_process_memory_mb()
            entry.update(
                {
                    "status": "passed",
                    "additive_grm_seconds": round(ta, 4),
                    "additive_diag": ga.diagnostics,
                    "dominance_grm_seconds": round(td, 4),
                    "dominance_diag": gd.diagnostics,
                    "test_cross_grm_seconds": round(tc, 4),
                    "test_cross_shape": list(gc_te.matrix.shape),
                    "test_cross_all_finite": gc_te.diagnostics["all_finite"],
                    "measured_rss_mb": rss_now,
                    "measured_peak_rss_mb": peak_now,
                }
            )
            del ga, gd, gc_te
            gc.collect()
        except ResourceConstraintError as exc:
            entry["status"] = "skipped_resource_guard"
            entry["reason"] = str(exc)
        grm_benchmarks.append(entry)

    # Full dev-reference GRM (float32, resource-gated) ONLY if guard permits
    n_dev = len(st.training_hybrid_ids)
    est_full_mb = (n_dev * n_dev * 4) / (1024 * 1024) + 250.0
    full_grm_bench: dict[str, Any] = {
        "n_hybrids": n_dev,
        "dtype": "float32",
        "estimated_ram_mb": round(est_full_mb, 2),
    }
    try:
        check_resource_budget(
            estimated_ram_mb=est_full_mb,
            estimated_disk_mb=0.0,
            cfg=rt_cfg,
            project_root=root,
            task_name="grm_bench_full_dev_ref_f32",
        )
        t0 = time.perf_counter()
        ga_full = compute_vanraden_additive_grm(
            pp,
            geno,
            block_size=512,
            out_dtype=np.float32,
            check_psd_eig=False,
            enforce_resource_guard=True,
        )
        ta_full = time.perf_counter() - t0
        rss_now, peak_now = measure_process_memory_mb()
        full_grm_bench.update(
            {
                "status": "passed",
                "seconds": round(ta_full, 4),
                "diagnostics": ga_full.diagnostics,
                "measured_rss_mb": rss_now,
                "measured_peak_rss_mb": peak_now,
            }
        )
        del ga_full
        gc.collect()
    except ResourceConstraintError as exc:
        full_grm_bench["status"] = "skipped_resource_guard"
        full_grm_bench["reason"] = str(exc)

    del geno
    gc.collect()

    # ------------------------------------------------------------------
    # Step D: Phase 4.2 scientific follow-up — top extreme |BLUE - mean| pairs
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    blue_res = estimate_within_environment_blues(trait_df, allow_stratum_downgrade=True, allow_fallback_to_mean=True)
    b_df = blue_res.blue_df
    d_df = blue_res.env_diagnostics_df.set_index("Env")

    solved = b_df.loc[(~b_df["is_fallback_to_mean"]) & (b_df["blocking_stratum_used"].notna())].copy()
    solved["abs_diff"] = solved["blue_minus_mean"].abs()
    top_extreme = solved.sort_values("abs_diff", ascending=False).head(15)

    extreme_records: list[dict[str, Any]] = []
    block_cache: dict[str, dict[str, Any]] = {}
    for _, row in top_extreme.iterrows():
        env = str(row["Env"])
        hyb = str(row["Hybrid"])
        env_diag = d_df.loc[env]
        if env not in block_cache:
            env_valid = valid_sel.loc[valid_sel["Env"].astype(str) == env]
            cands, _ = _build_nested_blocking_candidates(env_valid, "Experiment", "Replicate", "Block")
            chosen_name = str(env_diag["blocking_stratum_used"])
            match = [c for c in cands if c[0] == chosen_name]
            if match:
                _, b_codes, n_blk = match[0]
                h_codes, _ = pd.factorize(env_valid["Hybrid"].astype(str), sort=True)
                ok_s, s_info = _solve_connected_blue_schur(
                    env_valid["Yield_Mg_ha"].to_numpy(dtype=np.float64),
                    h_codes.astype(np.int64),
                    b_codes,
                    int(env_diag["n_hybrids"]),
                    n_blk,
                )
                if ok_s:
                    beta = s_info["beta_full"]
                    block_cache[env] = {
                        "block_effect_min": float(np.min(beta)),
                        "block_effect_max": float(np.max(beta)),
                        "block_effect_range": float(np.max(beta) - np.min(beta)),
                        "block_effect_std": float(np.std(beta, ddof=0)),
                    }
                else:
                    block_cache[env] = {}
            else:
                block_cache[env] = {}

        extreme_records.append(
            {
                "Env": env,
                "Hybrid": hyb,
                "n_valid_replicates": int(row["n_valid_replicates"]),
                "yield_mean": round(float(row["yield_mean"]), 4),
                "yield_blue": round(float(row["yield_blue"]), 4),
                "blue_minus_mean": round(float(row["blue_minus_mean"]), 4),
                "blue_se": round(float(row["blue_se"]), 4),
                "blocking_stratum_used": str(row["blocking_stratum_used"]),
                "env_n_plots": int(env_diag["n_plots"]),
                "env_n_hybrids": int(env_diag["n_hybrids"]),
                "env_n_blocks": int(env_diag["n_blocks"]),
                "env_residual_df": int(env_diag["residual_df"]),
                "env_condition_number": round(float(env_diag["condition_number"]), 2)
                if env_diag["condition_number"] is not None
                else None,
                "env_residual_mse": round(float(env_diag["residual_mse"]), 4)
                if env_diag["residual_mse"] is not None
                else None,
                **block_cache[env],
            }
        )
    blue_followup_sec = time.perf_counter() - t0

    # Summary of extreme pairs by replicate count & env concentration
    gt_2 = solved.loc[solved["abs_diff"] > 2.0]
    extreme_followup_summary = {
        "runtime_seconds": round(blue_followup_sec, 4),
        "n_pairs_abs_diff_gt_2_0": int(len(gt_2)),
        "abs_diff_gt_2_0_by_replicate_count": {
            str(k): int(v) for k, v in gt_2["n_valid_replicates"].value_counts().sort_index().items()
        },
        "top_envs_with_abs_diff_gt_2_0": {
            str(k): int(v) for k, v in gt_2["Env"].value_counts().head(10).items()
        },
        "top_15_extreme_pairs": extreme_records,
        "phenotypes_modified_or_clipped": False,
    }

    del trait_df, valid_sel, blue_res
    gc.collect()

    after_snap = measure_system_resources(target_path=Path(paths["training"]["directory"]), query_gpu=True)
    result.update(
        {
            "status": "passed",
            "timings_seconds": {
                "load_trait_and_template": round(load_trait_sec, 4),
                "load_genotype_2k_numeric": round(geno_load_sec, 4),
                "parse_vcf_2k_metadata": round(vcf_meta_sec, 4),
                "full_panel_qc": round(full_qc_sec, 4),
                "preprocessor_fit_dev_ref": round(fit_sec, 4),
                "transform_uncentered_f32": round(unc_sec, 4),
                "transform_centered_f32": round(ctr_sec, 4),
                "transform_standardized_f32": round(std_sec, 4),
                "transform_dominance_vitezica_f32": round(dom_sec, 4),
                "transform_dominance_simple_het_f32": round(het_sec, 4),
                "blue_extreme_followup": round(blue_followup_sec, 4),
            },
            "dosage_contract": dosage_contract,
            "hybrid_coverage": hybrid_coverage,
            "parent_feasibility": parent_feasibility,
            "full_panel_qc": geno_qc_summary,
            "dev_reference_fit": {
                "dev_ref_max_year": dev_ref_max_year,
                "n_dev_ref_hybrids_input": len(dev_ref_hybrids),
                "n_dev_ref_hybrids_in_geno": st.n_training_hybrids_found,
                "n_dev_ref_hybrids_missing_geno": st.n_training_hybrids_missing_genotype,
                "n_unseen_post_cutoff_hybrids_in_geno": len(dev_eval_hybrids),
                "n_retained_additive_markers": len(st.retained_marker_ids),
                "n_retained_dominance_markers": len(dom_mkrs),
                "excluded_marker_counts": st.excluded_marker_counts,
                "vanraden_denom_c_a": st.vanraden_denom_c_a,
                "dominance_denom_c_d": st.dominance_denom_c_d,
                "transformed_memory_mb_f32": {
                    "uncentered": unc_mb,
                    "centered": ctr_mb,
                    "standardized": std_mb,
                    "dominance_vitezica": dom_mb,
                },
                "test_hybrid_additive_diag_summary": {
                    "n_test_hybrids": len(te_diag),
                    "min": float(np.min(te_diag)),
                    "median": float(np.median(te_diag)),
                    "max": float(np.max(te_diag)),
                },
            },
            "grm_benchmarks": grm_benchmarks,
            "full_dev_reference_grm_benchmark": full_grm_bench,
            "extreme_blue_followup": extreme_followup_summary,
            "resources_after": after_snap.__dict__,
        }
    )
    return result


if __name__ == "__main__":
    print(json.dumps(run_phase_4_3_real_data_audit(), indent=2))
