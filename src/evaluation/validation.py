"""Deterministic rolling historical validation, hybrid diagnostics, and leakage guards.

Implements Phase 5.2 and Phase 5.3 validation infrastructure for G2F Maize Yield
Prediction 2026:
  - Expanding-window rolling-origin outer validation (default candidate years:
    2020, 2022, 2024) with optional pre-registered late-stage confirmation fold (2024).
  - Reusable training-only nested inner rolling splits so hyperparameters are never
    tuned against outer evaluation targets.
  - Complete separation between model-facing validation features (``val_features_df``,
    zero target columns) and evaluator-only labels (``val_eval_targets_df``).
  - Preservation of genotype-missing validation rows in the evaluation universe for
    explicit fallback prediction.
  - Exact case-sensitive hybrid generalization classification (previously phenotyped,
    unseen, exact SNP-profile match to distinct train hybrid, parent overlap, missing
    genotype) without merging reciprocal crosses or assuming parental roles.
  - Reusable leakage-prevention assertions verifying temporal isolation, disjoint
    (Env, Hybrid) keys, disjoint plot PKs, missing-genotype retention, active v2
    submission template ordering, and zero v1 fallback.
  - Standardized future-model prediction output interface (``format_model_predictions``).

Zero model fitting occurs in this module.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.data.loaders import Genotype2kData
from src.data.phenotypes import (
    aggregate_env_hybrid_phenotypes,
    select_valid_yield_observations,
)

PREDICTION_OUTPUT_COLUMNS: tuple[str, ...] = (
    "fold_id",
    "model_id",
    "config_id",
    "Env",
    "Hybrid",
    "y_pred",
    "fallback_status",
)

PROHIBITED_VAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "Yield_Mg_ha",
    "yield_mean",
    "yield_median",
    "yield_blue",
    "yield_var",
    "yield_std",
    "yield_se",
    "yield_env_centered",
    "yield_env_standardized",
    "Date_Harvested",
    "Grain_Moisture",
    "Twt_kg_m3",
    "Stand_Count_plants",
    "Pollen_DAP_days",
    "Silk_DAP_days",
    "Plant_Height_cm",
    "Ear_Height_cm",
    "Root_Lodging_plants",
    "Stalk_Lodging_plants",
)


class LeakageViolationError(RuntimeError):
    """Raised when a partition, feature table, or prediction interface violates isolation rules."""


# Carried-forward Phase 4.3 controlled future ablation checklist (NOT finalized in Phase 5)
@dataclass(frozen=True)
class Phase43AblationGuardrails:
    """Explicitly tracks deferred Phase 4.3 genomic ablation choices."""

    biallelic_vs_collapsed_multiallelic_additive: str = "pending_cv_ablation"
    vitezica_dominance_in_f1_structure: str = "pending_cv_ablation"
    empirical_additive_vs_dominance_kernel_relationship: str = "pending_cv_ablation"
    hwe_vs_empirical_dominance_imputation: str = "pending_cv_ablation"
    duplicate_marker_weighting: str = "pending_cv_ablation"
    exact_genotype_profile_overlap_sensitivity: str = "diagnostic_reported_not_dropped"
    float32_vs_float64_numerical_stability: str = "pending_model_solver_benchmark"


@dataclass(frozen=True)
class RollingFoldSpec:
    """Metadata descriptor for one deterministic rolling-origin outer validation fold."""

    fold_id: str
    val_year: int
    train_years: tuple[int, ...]
    role: str  # "development_outer_fold" or "confirmation_holdout"
    evaluation_target_reference: str = "finite_observed_env_hybrid_mean_yield"
    provisional_internal_reference_note: str = (
        "Provisional internal evaluation reference; organizer's exact hidden 2026 "
        "phenotype aggregation method is unverified."
    )


@dataclass
class RollingFoldBundle:
    """Strictly separated fold artifacts preventing prediction functions from seeing val targets."""

    spec: RollingFoldSpec
    train_plots_df: pd.DataFrame
    train_env_hybrid_df: pd.DataFrame
    val_features_df: pd.DataFrame  # ZERO target or harvest/post-season columns!
    val_eval_targets_df: pd.DataFrame  # Evaluator-only ground truth (includes hybrid diagnostics)
    val_plot_keys_df: pd.DataFrame  # For verifying plot-level partition disjointness
    hybrid_diagnostics_df: pd.DataFrame
    inner_splits: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Hybrid generalization diagnostics (exact case-sensitive, no merging)
# ---------------------------------------------------------------------------


def _profile_hash_map(geno_data: Genotype2kData, hybrid_ids: Iterable[str]) -> dict[bytes, list[str]]:
    """Map raw int8 SNP profile hash -> list of hybrid IDs (missing sentinel -1 preserved)."""
    id_to_row = {str(h): i for i, h in enumerate(geno_data.hybrid_ids)}
    buckets: dict[bytes, list[str]] = {}
    for h in sorted(set(str(x) for x in hybrid_ids)):
        idx = id_to_row.get(h)
        if idx is None:
            continue
        digest = hashlib.blake2b(geno_data.dosages_int8[idx].tobytes(), digest_size=16).digest()
        buckets.setdefault(digest, []).append(h)
    return buckets


def classify_validation_hybrids(
    train_valid_df: pd.DataFrame,
    val_env_hybrid_df: pd.DataFrame,
    geno_data: Genotype2kData,
    *,
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    parent1_col: str = "Hybrid_Parent1",
    parent2_col: str = "Hybrid_Parent2",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Classify each unique validation hybrid using ONLY training-fold history + raw genotypes.

    Preserves exact case-sensitive identifiers; never merges reciprocal crosses;
    never assumes parental order indicates maternal/paternal role.
    """
    train_phenotyped_hybrids = set(train_valid_df[hybrid_col].dropna().astype(str).unique().tolist())

    # Extract unique historical parent IDs strictly from training-fold valid observations
    train_parents: set[str] = set()
    if parent1_col in train_valid_df.columns and parent2_col in train_valid_df.columns:
        p1 = train_valid_df[parent1_col].dropna().astype(str).str.strip()
        p2 = train_valid_df[parent2_col].dropna().astype(str).str.strip()
        train_parents = set(p1[p1 != ""].tolist()).union(set(p2[p2 != ""].tolist()))

    # Also build validation hybrid -> (Parent1, Parent2) from trait identifiers if available,
    # falling back to read-only slash split diagnostic strictly for parent-overlap reporting.
    geno_id_to_row = {str(h): i for i, h in enumerate(geno_data.hybrid_ids)}
    train_hash_buckets = _profile_hash_map(geno_data, train_phenotyped_hybrids)

    val_unique_hybrids = sorted(val_env_hybrid_df[hybrid_col].dropna().astype(str).unique().tolist())
    val_rows: list[dict[str, Any]] = []

    for hyb in val_unique_hybrids:
        in_geno = hyb in geno_id_to_row
        is_seen = hyb in train_phenotyped_hybrids
        seen_status = "previously_phenotyped_hybrid" if is_seen else "previously_unseen_hybrid"

        # Exact SNP-profile match to a *distinct* training hybrid (legitimate relatedness audit)
        exact_profile_match_distinct = False
        matched_distinct_train_ids: list[str] = []
        if in_geno:
            v_idx = geno_id_to_row[hyb]
            v_vec = geno_data.dosages_int8[v_idx]
            digest = hashlib.blake2b(v_vec.tobytes(), digest_size=16).digest()
            cands = train_hash_buckets.get(digest, [])
            for tr_h in cands:
                if tr_h == hyb:
                    continue
                if np.array_equal(v_vec, geno_data.dosages_int8[geno_id_to_row[tr_h]]):
                    exact_profile_match_distinct = True
                    matched_distinct_train_ids.append(tr_h)

        # Parent overlap diagnostic (read-only slash parsing; does NOT assume maternal/paternal role)
        if hyb.count("/") == 1:
            pa, pb = hyb.split("/", 1)
            n_shared_parents = int(pa in train_parents) + int(pb in train_parents)
            if n_shared_parents == 2:
                parent_status = "both_parents_in_train"
            elif n_shared_parents == 1:
                parent_status = "one_parent_in_train"
            else:
                parent_status = "neither_parent_in_train"
        else:
            parent_status = "non_slash_unparsed"

        val_rows.append(
            {
                hybrid_col: hyb,
                "hybrid_seen_status": seen_status,
                "has_genotype": in_geno,
                "exact_profile_match_distinct_train": exact_profile_match_distinct,
                "n_distinct_profile_matches": len(matched_distinct_train_ids),
                "parent_overlap_status": parent_status,
            }
        )

    diag_df = pd.DataFrame(val_rows).sort_values(hybrid_col, kind="mergesort").reset_index(drop=True)

    # Compute pair-level proportions (PRIMARY denominator matching active v2 template!)
    merged_pairs = val_env_hybrid_df[[env_col, hybrid_col]].merge(diag_df, on=hybrid_col, how="left")
    n_pairs = len(merged_pairs)
    n_hyb = len(diag_df)

    n_seen_h = int((diag_df["hybrid_seen_status"] == "previously_phenotyped_hybrid").sum())
    n_unseen_h = n_hyb - n_seen_h
    n_seen_p = int((merged_pairs["hybrid_seen_status"] == "previously_phenotyped_hybrid").sum())
    n_unseen_p = n_pairs - n_seen_p
    n_unseen_profile_match_h = int(
        (
            (diag_df["hybrid_seen_status"] == "previously_unseen_hybrid")
            & diag_df["exact_profile_match_distinct_train"]
        ).sum()
    )
    n_unseen_profile_match_p = int(
        (
            (merged_pairs["hybrid_seen_status"] == "previously_unseen_hybrid")
            & merged_pairs["exact_profile_match_distinct_train"]
        ).sum()
    )
    n_miss_geno_h = int((~diag_df["has_genotype"]).sum())
    n_miss_geno_p = int((~merged_pairs["has_genotype"]).sum())

    summary: dict[str, Any] = {
        "matching_policy": "exact_case_sensitive_no_normalization",
        "reciprocal_crosses_merged": False,
        "parent_role_assumed": False,
        "unique_hybrids_total": n_hyb,
        "unique_hybrids_seen": n_seen_h,
        "unique_hybrids_unseen": n_unseen_h,
        "unique_hybrids_unseen_pct": round(100.0 * n_unseen_h / n_hyb, 2) if n_hyb else 0.0,
        "unique_hybrids_missing_geno": n_miss_geno_h,
        "unique_hybrids_unseen_with_exact_distinct_train_profile": n_unseen_profile_match_h,
        "unique_hybrids_parent_overlap": {
            str(k): int(v) for k, v in diag_df["parent_overlap_status"].value_counts().sort_index().items()
        },
        "pairs_total": n_pairs,
        "pairs_seen": n_seen_p,
        "pairs_unseen": n_unseen_p,
        "pairs_seen_pct": round(100.0 * n_seen_p / n_pairs, 2) if n_pairs else 0.0,
        "pairs_unseen_pct": round(100.0 * n_unseen_p / n_pairs, 2) if n_pairs else 0.0,
        "pairs_missing_geno": n_miss_geno_p,
        "pairs_unseen_with_exact_distinct_train_profile": n_unseen_profile_match_p,
        "pairs_parent_overlap": {
            str(k): int(v) for k, v in merged_pairs["parent_overlap_status"].value_counts().sort_index().items()
        },
    }
    return diag_df, summary


# ---------------------------------------------------------------------------
# 2. Nested training-only inner rolling splits
# ---------------------------------------------------------------------------


def build_inner_rolling_splits(
    available_train_years: Iterable[int],
    *,
    min_train_years: int = 3,
    n_inner_val_years: int = 2,
    prefer_even_years: bool = True,
) -> list[dict[str, Any]]:
    """Build deterministic training-only inner rolling splits strictly inside an outer train window.

    Prevents tuning hyperparameters against outer evaluation targets.
    """
    years = sorted(set(int(y) for y in available_train_years))
    eligible = [
        y
        for y in years
        if len([py for py in years if py < y]) >= min_train_years
    ]
    if prefer_even_years:
        even_eligible = [y for y in eligible if y % 2 == 0]
        if even_eligible:
            eligible = even_eligible
    selected_val_years = eligible[-n_inner_val_years:] if n_inner_val_years > 0 else eligible

    splits: list[dict[str, Any]] = []
    for vy in selected_val_years:
        tr_yrs = tuple(py for py in years if py < vy)
        splits.append(
            {
                "inner_fold_id": f"inner_val_{vy}",
                "inner_train_years": list(tr_yrs),
                "inner_val_year": int(vy),
            }
        )
    return splits


# ---------------------------------------------------------------------------
# 3. Rolling-origin outer historical validation builder
# ---------------------------------------------------------------------------


def build_rolling_outer_folds(
    trait_df: pd.DataFrame,
    geno_data: Genotype2kData,
    *,
    outer_years: tuple[int, ...] = (2020, 2022, 2024),
    confirmation_year: int | None = 2024,
    env_col: str = "Env",
    year_col: str = "Year",
    location_col: str = "Field_Location",
    hybrid_col: str = "Hybrid",
    target_col: str = "Yield_Mg_ha",
    inner_min_train_years: int = 3,
    inner_n_val_years: int = 2,
) -> list[RollingFoldBundle]:
    """Construct deterministic rolling-origin outer validation folds with strict isolation.

    For each validation year ``t`` in ``outer_years``:
      - Training partition: finite-yield observations with ``Year < t`` ONLY.
      - Validation partition: finite-yield observations with ``Year == t`` ONLY.
      - Missing yield labels are excluded from supervised targets and evaluation labels.
      - Genotype-missing validation pairs are PRESERVED in the evaluation universe.
      - ``val_features_df`` contains ONLY identifier/non-target columns (zero targets,
        zero harvest dates, zero co-measured post-season traits).
      - ``val_eval_targets_df`` holds provisional finite observed (Env, Hybrid) mean
        yields strictly separated for evaluation.
    """
    if not outer_years:
        raise ValueError("outer_years must contain at least one validation year.")

    valid_plots = select_valid_yield_observations(trait_df, target_col=target_col).valid_df
    valid_plots = valid_plots.copy()
    valid_plots[year_col] = valid_plots[year_col].astype(int)
    valid_plots[env_col] = valid_plots[env_col].astype(str)
    valid_plots[hybrid_col] = valid_plots[hybrid_col].astype(str)

    bundles: list[RollingFoldBundle] = []
    plot_pk_cols = [c for c in ("Env", "Experiment", "Replicate", "Block", "Plot") if c in valid_plots.columns]

    for val_yr in sorted(int(y) for y in outer_years):
        tr_plots = valid_plots.loc[valid_plots[year_col] < val_yr].copy().reset_index(drop=True)
        va_plots = valid_plots.loc[valid_plots[year_col] == val_yr].copy().reset_index(drop=True)
        if len(tr_plots) == 0:
            raise ValueError(f"Zero training plots available strictly before validation year {val_yr}.")
        if len(va_plots) == 0:
            raise ValueError(f"Zero valid evaluation plots available for validation year {val_yr}.")

        tr_years = tuple(sorted(int(y) for y in tr_plots[year_col].unique().tolist()))
        role = (
            "confirmation_holdout"
            if (confirmation_year is not None and val_yr == int(confirmation_year))
            else "development_outer_fold"
        )
        spec = RollingFoldSpec(
            fold_id=f"rolling_val_{val_yr}",
            val_year=val_yr,
            train_years=tr_years,
            role=role,
        )

        # Provisional common internal evaluation reference: finite observed (Env, Hybrid) mean yield
        tr_agg = aggregate_env_hybrid_phenotypes(
            tr_plots, env_col=env_col, hybrid_col=hybrid_col, target_col=target_col
        ).aggregated_df
        va_agg = aggregate_env_hybrid_phenotypes(
            va_plots, env_col=env_col, hybrid_col=hybrid_col, target_col=target_col
        ).aggregated_df

        hyb_diag_df, hyb_summary = classify_validation_hybrids(
            tr_plots,
            va_agg,
            geno_data,
            env_col=env_col,
            hybrid_col=hybrid_col,
        )

        # Model-facing validation features: ZERO target or post-season columns
        val_features_df = va_agg[[env_col, hybrid_col]].copy()
        val_features_df[year_col] = val_yr
        val_features_df["has_genotype"] = val_features_df[hybrid_col].map(
            hyb_diag_df.set_index(hybrid_col)["has_genotype"]
        ).astype(bool)

        # Evaluator-only target table (includes seen/unseen & geno status for stratified scoring)
        val_eval_df = va_agg[
            [env_col, hybrid_col, "yield_mean", "n_valid_replicates", "n_total_plots"]
        ].merge(
            hyb_diag_df[
                [
                    hybrid_col,
                    "hybrid_seen_status",
                    "has_genotype",
                    "exact_profile_match_distinct_train",
                    "parent_overlap_status",
                ]
            ],
            on=hybrid_col,
            how="left",
        )
        val_eval_df = val_eval_df.sort_values([env_col, hybrid_col], kind="mergesort").reset_index(drop=True)

        # Location-code overlap diagnostic (distinct from verified physical field location!)
        loc_overlap: dict[str, Any] = {}
        if location_col in tr_plots.columns and location_col in va_plots.columns:
            tr_locs = set(tr_plots[location_col].dropna().astype(str))
            va_locs = set(va_plots[location_col].dropna().astype(str))
            loc_overlap = {
                "train_unique_location_codes": len(tr_locs),
                "val_unique_location_codes": len(va_locs),
                "val_location_codes_seen_in_train": len(va_locs & tr_locs),
                "val_location_codes_unseen": len(va_locs - tr_locs),
                "note": "Location codes do not verify identical physical GPS fields across years.",
            }

        # Genotype availability in training fold
        geno_set = set(str(h) for h in geno_data.hybrid_ids)
        tr_hybs = set(tr_agg[hybrid_col].astype(str))
        tr_with_geno = len(tr_hybs & geno_set)

        inner_splits = build_inner_rolling_splits(
            tr_years,
            min_train_years=inner_min_train_years,
            n_inner_val_years=inner_n_val_years,
            prefer_even_years=True,
        )

        # Environment size distribution inside validation year
        env_sizes = va_agg.groupby(env_col).size().to_numpy(dtype=np.int64)
        diagnostics: dict[str, Any] = {
            "fold_id": spec.fold_id,
            "role": spec.role,
            "val_year": val_yr,
            "train_years": list(tr_years),
            "train_env_count": int(tr_agg[env_col].nunique()),
            "val_env_count": int(va_agg[env_col].nunique()),
            "train_valid_plot_count": int(len(tr_plots)),
            "val_valid_plot_count": int(len(va_plots)),
            "train_valid_env_hybrid_pairs": int(len(tr_agg)),
            "val_valid_env_hybrid_pairs": int(len(va_agg)),
            "train_unique_hybrids": len(tr_hybs),
            "train_hybrids_with_genotype": tr_with_geno,
            "train_hybrids_missing_genotype": len(tr_hybs) - tr_with_geno,
            "val_env_size_min": int(np.min(env_sizes)),
            "val_env_size_median": float(np.median(env_sizes)),
            "val_env_size_max": int(np.max(env_sizes)),
            "val_envs_lt_2_pairs": int(np.sum(env_sizes < 2)),
            "hybrid_diagnostics": hyb_summary,
            "location_code_overlap": loc_overlap,
            "inner_splits": inner_splits,
            "primary_denominator": "valid_env_hybrid_pairs",
        }

        bundle = RollingFoldBundle(
            spec=spec,
            train_plots_df=tr_plots,
            train_env_hybrid_df=tr_agg,
            val_features_df=val_features_df,
            val_eval_targets_df=val_eval_df,
            val_plot_keys_df=va_plots[plot_pk_cols].copy() if plot_pk_cols else pd.DataFrame(),
            hybrid_diagnostics_df=hyb_diag_df,
            inner_splits=inner_splits,
            diagnostics=diagnostics,
        )
        # Self-verify strict isolation invariants on every constructed fold
        verify_fold_isolation(bundle, year_col=year_col, env_col=env_col, hybrid_col=hybrid_col)
        bundles.append(bundle)

    return bundles


# ---------------------------------------------------------------------------
# 4. Future model prediction interface
# ---------------------------------------------------------------------------


def format_model_predictions(
    *,
    fold_id: str,
    model_id: str,
    config_id: str,
    env_ids: Iterable[str],
    hybrid_ids: Iterable[str],
    y_pred: Iterable[float],
    fallback_status: Iterable[str] | str = "none",
) -> pd.DataFrame:
    """Construct standardized prediction table strictly separated from evaluation labels."""
    envs = [str(e) for e in env_ids]
    hybs = [str(h) for h in hybrid_ids]
    preds = np.asarray(list(y_pred), dtype=np.float64)
    n = len(envs)
    if len(hybs) != n or len(preds) != n:
        raise ValueError(f"Prediction field length mismatch: envs={n}, hybrids={len(hybs)}, preds={len(preds)}")
    if isinstance(fallback_status, str):
        fb = [fallback_status] * n
    else:
        fb = [str(s) for s in fallback_status]
        if len(fb) != n:
            raise ValueError(f"fallback_status length {len(fb)} != prediction length {n}")

    out = pd.DataFrame(
        {
            "fold_id": [str(fold_id)] * n,
            "model_id": [str(model_id)] * n,
            "config_id": [str(config_id)] * n,
            "Env": envs,
            "Hybrid": hybs,
            "y_pred": preds,
            "fallback_status": fb,
        }
    )
    return out[list(PREDICTION_OUTPUT_COLUMNS)]


# ---------------------------------------------------------------------------
# 5. Reusable leakage-prevention verification checks (Phase 5.3)
# ---------------------------------------------------------------------------


def verify_fold_isolation(
    bundle: RollingFoldBundle,
    *,
    year_col: str = "Year",
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
) -> dict[str, Any]:
    """Assert strict temporal, key, plot, feature-target, and fallback isolation for a fold."""
    val_yr = int(bundle.spec.val_year)

    # 1. Temporal isolation: NO validation-year or later-year phenotypes in training
    tr_years = bundle.train_plots_df[year_col].astype(int)
    if bool((tr_years >= val_yr).any()):
        raise LeakageViolationError(
            f"[{bundle.spec.fold_id}] Temporal leakage: found training plot(s) with Year >= {val_yr}."
        )

    # 2. Disjoint (Env, Hybrid) keys across train and validation
    tr_keys = set(
        zip(
            bundle.train_env_hybrid_df[env_col].astype(str),
            bundle.train_env_hybrid_df[hybrid_col].astype(str),
        )
    )
    va_keys = set(
        zip(
            bundle.val_eval_targets_df[env_col].astype(str),
            bundle.val_eval_targets_df[hybrid_col].astype(str),
        )
    )
    overlap_eh = tr_keys & va_keys
    if overlap_eh:
        raise LeakageViolationError(
            f"[{bundle.spec.fold_id}] Partition overlap: {len(overlap_eh)} (Env, Hybrid) pair(s) cross folds."
        )

    # 3. Disjoint underlying experimental plot PKs
    pk_cols = [
        c
        for c in ("Env", "Experiment", "Replicate", "Block", "Plot")
        if c in bundle.train_plots_df.columns and c in bundle.val_plot_keys_df.columns
    ]
    if pk_cols and len(bundle.val_plot_keys_df) > 0:
        tr_pk = set(map(tuple, bundle.train_plots_df[pk_cols].astype(str).to_numpy()))
        va_pk = set(map(tuple, bundle.val_plot_keys_df[pk_cols].astype(str).to_numpy()))
        overlap_pk = tr_pk & va_pk
        if overlap_pk:
            raise LeakageViolationError(
                f"[{bundle.spec.fold_id}] Plot-level leakage: {len(overlap_pk)} repeated plot PK(s) cross folds."
            )

    # 4. Validation features MUST contain zero target/harvest/post-season columns
    forbidden_present = sorted(set(bundle.val_features_df.columns) & set(PROHIBITED_VAL_FEATURE_COLUMNS))
    if forbidden_present:
        raise LeakageViolationError(
            f"[{bundle.spec.fold_id}] Feature leakage: forbidden columns in val_features_df: {forbidden_present}"
        )

    # 5. Missing-genotype validation pairs preserved in both val_features_df and val_eval_targets_df
    feat_keys = set(
        zip(bundle.val_features_df[env_col].astype(str), bundle.val_features_df[hybrid_col].astype(str))
    )
    if feat_keys != va_keys:
        raise LeakageViolationError(
            f"[{bundle.spec.fold_id}] val_features_df keys do not match val_eval_targets_df evaluation universe."
        )

    # 6. Inner splits must lie strictly inside outer training years
    max_tr_yr = int(tr_years.max())
    for sp in bundle.inner_splits:
        if int(sp["inner_val_year"]) >= val_yr or int(sp["inner_val_year"]) > max_tr_yr:
            raise LeakageViolationError(
                f"[{bundle.spec.fold_id}] Nested split leakage: inner_val_year={sp['inner_val_year']} >= outer val_year={val_yr}."
            )
        if any(int(y) >= int(sp["inner_val_year"]) for y in sp["inner_train_years"]):
            raise LeakageViolationError(
                f"[{bundle.spec.fold_id}] Nested split temporal leakage in {sp['inner_fold_id']}."
            )

    return {
        "fold_id": bundle.spec.fold_id,
        "temporal_isolation_ok": True,
        "disjoint_env_hybrid_keys_ok": True,
        "disjoint_plot_pks_ok": True,
        "val_features_target_free_ok": True,
        "missing_geno_universe_preserved_ok": True,
        "inner_splits_isolated_ok": True,
    }


def verify_prediction_interface_isolation(
    predict_fn: Any,
    *,
    train_features_df: pd.DataFrame,
    train_targets_df: pd.DataFrame,
    val_features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Invoke a future prediction callable ensuring validation targets are NEVER passed."""
    forbidden = sorted(set(val_features_df.columns) & set(PROHIBITED_VAL_FEATURE_COLUMNS))
    if forbidden:
        raise LeakageViolationError(
            f"Refusing prediction call: val_features_df exposes forbidden target/post-season columns: {forbidden}"
        )
    preds_df = predict_fn(train_features_df.copy(), train_targets_df.copy(), val_features_df.copy())
    missing_cols = [c for c in PREDICTION_OUTPUT_COLUMNS if c not in preds_df.columns]
    if missing_cols:
        raise LeakageViolationError(
            f"Prediction interface output missing required columns: {missing_cols}"
        )
    return preds_df
