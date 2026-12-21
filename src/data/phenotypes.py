"""Reusable, leakage-safe phenotype preparation and replication-aware aggregation.

Implements Phase 4.2 phenotype preparation primitives for the G2F Maize Yield Prediction
2026 pipeline using existing NumPy/SciPy/Pandas dependencies only, with zero persistent
dataset caching and zero mutation of caller-supplied DataFrames.

Supported phenotype preparation strategies (all kept as candidates pending Phase 4 CV):
  1. Valid target selection with explicit missing / malformed / nonfinite auditing.
  2. Deterministic simple Env-Hybrid aggregation with unbiased sample variance & SE
     (preserving NaN rather than 0 for single-observation groups; separating all-missing
     groups from supervised labels).
  3. Within-environment target transformations (original scale, centered, standardized)
     supporting pair-level (default) and plot-level statistics plus explicit weighting,
     with safe NaN handling for zero-variance and single-observation environments.
  4. Lightweight within-environment fixed-effect BLUE candidate using identifiable
     sum-to-zero block contrasts, exact bipartite connectedness checks, Schur-complement
     Cholesky solving (no arbitrary pseudoinverse estimates), exact BLUE standard errors,
     and clearly labeled fallback to simple means when adjustment is not defensible.
  5. Candidate replication and precision weight computation (strictly finite; never
     producing infinite inverse-variance weights for zero-variance or n=1 groups).
  6. Separate training phenotype preparation and held-out evaluation target construction
     for strict fold isolation.

Stage-1 BLUP (REML mixed-effects) preparation is intentionally NOT implemented in this
phase due to double-shrinkage risks and is documented in ``BLUP_DEFERRED_NOTES``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import linalg

from src.data.schemas import EXPLICIT_MISSING_TOKENS

# Documented Stage-1 BLUP deferral rationale (Requirement 8 — no REML solver in Phase 4.2)
BLUP_DEFERRED_NOTES: dict[str, Any] = {
    "implemented_in_phase_4_2": False,
    "status": "deferred_optional_experiment",
    "potential_benefits": [
        "Shrinks noisy single-replicate or sparsely replicated hybrid estimates toward the environment mean.",
        "Can recover inter-block information when incomplete blocks are treated as random effects.",
    ],
    "double_shrinkage_risks": [
        "Stage-1 BLUP shrinks hybrid estimates assuming independent hybrid effects (covariance I_H).",
        "Feeding Stage-1 BLUPs into Stage-2 genomic Ridge/GBLUP shrinks them a second time using GRM G, "
        "distorting variance ratios and biasing breeding-value estimates unless deregressed "
        "(e.g., Garrick et al., 2009; Piepho et al., 2012).",
        "Using raw Stage-1 BLUEs (fixed hybrids within environment) avoids double shrinkage while "
        "preserving exact estimable within-environment contrasts.",
    ],
}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetSelectionAudit:
    """Explicit audit counts for valid vs. excluded target observations."""

    total_rows: int
    valid_count: int
    missing_count: int
    malformed_count: int
    nonfinite_count: int
    nonpositive_valid_count: int
    excluded_total_count: int
    target_column: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_count": self.valid_count,
            "missing_count": self.missing_count,
            "malformed_count": self.malformed_count,
            "nonfinite_count": self.nonfinite_count,
            "nonpositive_valid_count": self.nonpositive_valid_count,
            "excluded_total_count": self.excluded_total_count,
            "target_column": self.target_column,
        }


@dataclass
class TargetSelectionResult:
    """Output of valid finite yield selection without modifying raw input."""

    valid_df: pd.DataFrame
    excluded_df: pd.DataFrame
    audit: TargetSelectionAudit


@dataclass
class EnvHybridAggregationResult:
    """Output of deterministic (Env, Hybrid) aggregation."""

    aggregated_df: pd.DataFrame
    all_missing_groups_df: pd.DataFrame
    target_audit: TargetSelectionAudit
    replication_distribution: dict[int, int]
    audit: dict[str, Any]


@dataclass
class WithinEnvTransformResult:
    """Output of within-environment target transformations plus training-only diagnostics."""

    transformed_df: pd.DataFrame
    env_params_df: pd.DataFrame
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class BlueDesignDiagnostics:
    """Per-environment experimental design & estimability diagnostics for BLUE estimation."""

    env: str
    n_plots: int
    n_hybrids: int
    n_blocks: int
    n_connected_components: int
    rank_design: int
    residual_df: int
    condition_number: float | None
    residual_mse: float | None
    blocking_stratum_used: str | None
    blue_status: str
    fallback_used: bool
    fallback_reason: str | None
    missing_or_partial_factors: tuple[str, ...] = field(default_factory=tuple)
    attempted_strata: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "Env": self.env,
            "n_plots": self.n_plots,
            "n_hybrids": self.n_hybrids,
            "n_blocks": self.n_blocks,
            "n_connected_components": self.n_connected_components,
            "rank_design": self.rank_design,
            "residual_df": self.residual_df,
            "condition_number": self.condition_number,
            "residual_mse": self.residual_mse,
            "blocking_stratum_used": self.blocking_stratum_used,
            "blue_status": self.blue_status,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "missing_or_partial_factors": list(self.missing_or_partial_factors),
            "attempted_strata": list(self.attempted_strata),
        }


@dataclass
class BlueEstimationResult:
    """Output of within-environment fixed-effect BLUE estimation."""

    blue_df: pd.DataFrame
    env_diagnostics_df: pd.DataFrame
    summary: dict[str, Any]


@dataclass
class PhenotypePreparationBundle:
    """Fold-isolated training phenotype preparation outputs across candidate representations."""

    aggregation: EnvHybridAggregationResult
    blue: BlueEstimationResult | None
    weights_df: pd.DataFrame
    mean_transforms: WithinEnvTransformResult
    blue_transforms: WithinEnvTransformResult | None
    blup_status: dict[str, Any]


@dataclass
class EvaluationTargetBundle:
    """Strictly separate held-out evaluation target table (zero training-side parameter fitting)."""

    targets_df: pd.DataFrame
    all_missing_groups_df: pd.DataFrame
    target_audit: TargetSelectionAudit
    audit: dict[str, Any]


# ---------------------------------------------------------------------------
# 1. Valid target selection
# ---------------------------------------------------------------------------


def _classify_target_values(
    series: pd.Series,
    missing_tokens: tuple[str, ...] = EXPLICIT_MISSING_TOKENS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify each target element into valid, missing, malformed, or nonfinite.

    Returns:
        parsed_values (float64 array; NaN for excluded rows),
        valid_mask, missing_mask, malformed_mask, nonfinite_mask
    """
    n = len(series)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        return empty_f, empty_b, empty_b, empty_b, empty_b

    # Fast path for purely numeric non-boolean dtypes (e.g., float64 from load_training_trait)
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        missing_mask = series.isna().to_numpy(dtype=bool, copy=True)
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        nonfinite_mask = (~missing_mask) & (~np.isfinite(arr))
        malformed_mask = np.zeros(n, dtype=bool)
        valid_mask = (~missing_mask) & np.isfinite(arr)
        parsed = np.where(valid_mask, arr, np.nan)
        return parsed, valid_mask, missing_mask, malformed_mask, nonfinite_mask

    # General object / string / mixed dtype path
    missing_set = set(missing_tokens)
    parsed = np.full(n, np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    missing_mask = np.zeros(n, dtype=bool)
    malformed_mask = np.zeros(n, dtype=bool)
    nonfinite_mask = np.zeros(n, dtype=bool)

    for idx, raw_val in enumerate(series.tolist()):
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            missing_mask[idx] = True
            continue
        if isinstance(raw_val, (bool, np.bool_)):
            malformed_mask[idx] = True
            continue
        if pd.isna(raw_val):
            missing_mask[idx] = True
            continue
        if isinstance(raw_val, str):
            stripped = raw_val.strip()
            if stripped in missing_set or stripped.lower() == "nan":
                missing_mask[idx] = True
                continue
            try:
                num = float(stripped)
            except ValueError:
                malformed_mask[idx] = True
                continue
        elif isinstance(raw_val, (int, float, np.integer, np.floating)):
            num = float(raw_val)
        else:
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                malformed_mask[idx] = True
                continue

        if math.isnan(num):
            missing_mask[idx] = True
        elif not math.isfinite(num):
            nonfinite_mask[idx] = True
        else:
            parsed[idx] = num
            valid_mask[idx] = True

    return parsed, valid_mask, missing_mask, malformed_mask, nonfinite_mask


def select_valid_yield_observations(
    trait_df: pd.DataFrame,
    *,
    target_col: str = "Yield_Mg_ha",
    missing_tokens: tuple[str, ...] = EXPLICIT_MISSING_TOKENS,
) -> TargetSelectionResult:
    """Select finite observed target rows without imputing or removing biological outliers.

    Preserves the caller's DataFrame untouched, retains all experimental identifier columns,
    and explicitly audits missing, malformed, and nonfinite exclusions.
    """
    if target_col not in trait_df.columns:
        raise KeyError(f"Required target column {target_col!r} not found in trait DataFrame.")

    parsed, valid_mask, missing_mask, malformed_mask, nonfinite_mask = _classify_target_values(
        trait_df[target_col], missing_tokens=missing_tokens
    )

    valid_df = trait_df.loc[valid_mask].copy()
    valid_df[target_col] = parsed[valid_mask].astype(np.float64, copy=False)

    excluded_mask = ~valid_mask
    excluded_df = trait_df.loc[excluded_mask].copy()
    reasons = np.empty(len(trait_df), dtype=object)
    reasons[valid_mask] = "valid"
    reasons[missing_mask] = "missing"
    reasons[malformed_mask] = "malformed"
    reasons[nonfinite_mask] = "nonfinite"
    excluded_df["exclusion_reason"] = reasons[excluded_mask]

    nonpositive_valid = int(np.sum(parsed[valid_mask] <= 0.0)) if int(valid_mask.sum()) > 0 else 0

    audit = TargetSelectionAudit(
        total_rows=int(len(trait_df)),
        valid_count=int(valid_mask.sum()),
        missing_count=int(missing_mask.sum()),
        malformed_count=int(malformed_mask.sum()),
        nonfinite_count=int(nonfinite_mask.sum()),
        nonpositive_valid_count=nonpositive_valid,
        excluded_total_count=int(excluded_mask.sum()),
        target_column=target_col,
    )
    return TargetSelectionResult(valid_df=valid_df, excluded_df=excluded_df, audit=audit)


# ---------------------------------------------------------------------------
# 2. Deterministic Env-Hybrid aggregation
# ---------------------------------------------------------------------------


def _require_non_missing_key_columns(df: pd.DataFrame, cols: tuple[str, ...]) -> None:
    """Ensure grouping identifier columns exist and have zero missing/blank values."""
    for col in cols:
        if col not in df.columns:
            raise KeyError(f"Required key column {col!r} not found in DataFrame.")
        s = df[col]
        null_cnt = int(s.isna().sum())
        if null_cnt > 0:
            raise ValueError(f"Key column {col!r} contains {null_cnt} missing value(s).")
        if pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
            blank_cnt = int(s.astype(str).str.strip().eq("").sum())
            if blank_cnt > 0:
                raise ValueError(f"Key column {col!r} contains {blank_cnt} blank identifier(s).")


def aggregate_env_hybrid_phenotypes(
    trait_df: pd.DataFrame,
    *,
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    target_col: str = "Yield_Mg_ha",
    missing_tokens: tuple[str, ...] = EXPLICIT_MISSING_TOKENS,
) -> EnvHybridAggregationResult:
    """Deterministically aggregate plot-level yields by (Env, Hybrid).

    - Single-observation groups explicitly retain NaN for sample variance, SD, and SE
      (never replaced with 0.0).
    - All-missing groups (n_valid_replicates == 0) are placed in ``all_missing_groups_df``
      for auditing and excluded from ``aggregated_df`` so they are never used as
      supervised labels.
    - Output rows are deterministically sorted lexicographically by (Env, Hybrid).
    """
    _require_non_missing_key_columns(trait_df, (env_col, hybrid_col))
    if target_col not in trait_df.columns:
        raise KeyError(f"Required target column {target_col!r} not found in DataFrame.")

    parsed, valid_mask, missing_mask, malformed_mask, nonfinite_mask = _classify_target_values(
        trait_df[target_col], missing_tokens=missing_tokens
    )
    nonpositive_valid = int(np.sum(parsed[valid_mask] <= 0.0)) if int(valid_mask.sum()) > 0 else 0
    target_audit = TargetSelectionAudit(
        total_rows=int(len(trait_df)),
        valid_count=int(valid_mask.sum()),
        missing_count=int(missing_mask.sum()),
        malformed_count=int(malformed_mask.sum()),
        nonfinite_count=int(nonfinite_mask.sum()),
        nonpositive_valid_count=nonpositive_valid,
        excluded_total_count=int((~valid_mask).sum()),
        target_column=target_col,
    )

    work = pd.DataFrame(
        {
            env_col: trait_df[env_col].astype(str).to_numpy(),
            hybrid_col: trait_df[hybrid_col].astype(str).to_numpy(),
            "_y": parsed,
            "_is_valid": valid_mask.astype(np.int64),
            "_is_missing": missing_mask.astype(np.int64),
            "_is_malformed": malformed_mask.astype(np.int64),
            "_is_nonfinite": nonfinite_mask.astype(np.int64),
        }
    )

    # Counts across all plots for every (Env, Hybrid) group, deterministically sorted
    counts = (
        work.groupby([env_col, hybrid_col], sort=True, as_index=False)
        .agg(
            n_total_plots=("_is_valid", "size"),
            n_valid_replicates=("_is_valid", "sum"),
            n_missing_target=("_is_missing", "sum"),
            n_malformed_target=("_is_malformed", "sum"),
            n_nonfinite_target=("_is_nonfinite", "sum"),
        )
        .sort_values([env_col, hybrid_col], kind="mergesort")
        .reset_index(drop=True)
    )

    valid_work = work.loc[valid_mask, [env_col, hybrid_col, "_y"]]
    if len(valid_work) > 0:
        stats = (
            valid_work.groupby([env_col, hybrid_col], sort=True, as_index=False)["_y"]
            .agg(
                yield_mean="mean",
                yield_median="median",
                yield_var=lambda s: float(np.var(s.to_numpy(dtype=np.float64), ddof=1)) if len(s) >= 2 else np.nan,
                yield_min="min",
                yield_max="max",
            )
            .sort_values([env_col, hybrid_col], kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        stats = pd.DataFrame(
            columns=[env_col, hybrid_col, "yield_mean", "yield_median", "yield_var", "yield_min", "yield_max"]
        )

    combined = counts.merge(stats, on=[env_col, hybrid_col], how="left", sort=True)
    combined = combined.sort_values([env_col, hybrid_col], kind="mergesort").reset_index(drop=True)

    # Guarantee float64 precision and explicit NaN for n < 2 variance / std / SE
    for col in ("yield_mean", "yield_median", "yield_var", "yield_min", "yield_max"):
        combined[col] = combined[col].astype(np.float64)

    n_valid_arr = combined["n_valid_replicates"].to_numpy(dtype=np.int64)
    var_arr = combined["yield_var"].to_numpy(dtype=np.float64)
    var_arr = np.where(n_valid_arr >= 2, var_arr, np.nan)
    combined["yield_var"] = var_arr
    combined["yield_std"] = np.where(n_valid_arr >= 2, np.sqrt(np.maximum(var_arr, 0.0)), np.nan)
    combined["yield_se"] = np.where(
        n_valid_arr >= 2,
        combined["yield_std"].to_numpy(dtype=np.float64) / np.sqrt(np.maximum(n_valid_arr, 1)),
        np.nan,
    )
    combined["has_valid_variance"] = n_valid_arr >= 2
    combined["is_single_replicate"] = n_valid_arr == 1

    ordered_cols = [
        env_col,
        hybrid_col,
        "yield_mean",
        "yield_median",
        "n_valid_replicates",
        "n_total_plots",
        "n_missing_target",
        "n_malformed_target",
        "n_nonfinite_target",
        "yield_var",
        "yield_std",
        "yield_min",
        "yield_max",
        "yield_se",
        "has_valid_variance",
        "is_single_replicate",
        "supervision_status",
    ]

    valid_group_mask = combined["n_valid_replicates"] >= 1
    combined["supervision_status"] = np.where(
        valid_group_mask, "valid_supervised_label", "all_missing_unsupervised"
    )
    combined = combined[ordered_cols]

    aggregated_df = combined.loc[valid_group_mask].reset_index(drop=True)
    all_missing_groups_df = combined.loc[~valid_group_mask].reset_index(drop=True)

    rep_counts = aggregated_df["n_valid_replicates"].value_counts().sort_index()
    rep_dist = {int(k): int(v) for k, v in rep_counts.items()}

    audit: dict[str, Any] = {
        "original_plot_count": int(len(trait_df)),
        "valid_observed_target_count": target_audit.valid_count,
        "unique_env_hybrid_pairs_total": int(len(combined)),
        "valid_aggregated_pair_count": int(len(aggregated_df)),
        "all_missing_pair_count": int(len(all_missing_groups_df)),
        "single_replicate_pair_count": int(aggregated_df["is_single_replicate"].sum()),
        "multi_replicate_pair_count": int(aggregated_df["has_valid_variance"].sum()),
        "unique_envs_with_valid_labels": int(aggregated_df[env_col].nunique()) if len(aggregated_df) else 0,
        "unique_hybrids_with_valid_labels": int(aggregated_df[hybrid_col].nunique()) if len(aggregated_df) else 0,
        "replication_distribution": rep_dist,
    }

    return EnvHybridAggregationResult(
        aggregated_df=aggregated_df,
        all_missing_groups_df=all_missing_groups_df,
        target_audit=target_audit,
        replication_distribution=rep_dist,
        audit=audit,
    )


# ---------------------------------------------------------------------------
# 3. Within-environment target transformations
# ---------------------------------------------------------------------------


def transform_within_environment_targets(
    df: pd.DataFrame,
    *,
    env_col: str = "Env",
    target_col: str = "yield_mean",
    granularity_basis: Literal["pair", "plot"] = "pair",
    weight_col: str | None = None,
    ddof: int = 1,
    std_tol: float = 1e-12,
) -> WithinEnvTransformResult:
    """Compute original-scale, within-environment centered, and standardized targets.

    - Defaults to ``granularity_basis="pair"`` so environment mean and SD weight each
      aggregated (Env, Hybrid) pair equally rather than overweighting heavily replicated
      checks. Supports ``granularity_basis="plot"`` and explicit non-negative ``weight_col``.
    - For weighted statistics with ``ddof=1``, uses reliability-weighted unbiased variance:
        s_w^2 = sum(w_i (y_i - mu_w)^2) / (W_1 - W_2 / W_1),
      where W_1 = sum(w_i) and W_2 = sum(w_i^2), reducing identically to standard ``ddof=1``
      sample variance when all positive weights are equal.
    - Never silently outputs Inf or fabricated 0.0 standardized targets for zero-variance
      or single-observation environments; sets ``yield_env_standardized = NaN`` and logs status.
    - Preserves ``env_params_df`` strictly for training-fold diagnostics; held-out environment
      means and SDs are unavailable at competition inference time.
    """
    if granularity_basis not in ("pair", "plot"):
        raise ValueError(f"granularity_basis must be 'pair' or 'plot', got {granularity_basis!r}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")
    if env_col not in df.columns:
        raise KeyError(f"Required environment column {env_col!r} not found.")
    if target_col not in df.columns:
        raise KeyError(f"Required target column {target_col!r} not found.")
    if weight_col is not None and weight_col not in df.columns:
        raise KeyError(f"Specified weight_col {weight_col!r} not found.")
    _require_non_missing_key_columns(df, (env_col,))

    out = df.copy()
    parsed, valid_mask, _, _, _ = _classify_target_values(out[target_col])
    out["yield_original"] = np.where(valid_mask, parsed, np.nan).astype(np.float64)
    out["yield_env_centered"] = np.full(len(out), np.nan, dtype=np.float64)
    out["yield_env_standardized"] = np.full(len(out), np.nan, dtype=np.float64)

    if weight_col is not None:
        w_all = out[weight_col].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        # Validate weights on valid target rows
        w_valid_rows = w_all[valid_mask]
        if len(w_valid_rows) > 0:
            if not np.all(np.isfinite(w_valid_rows)):
                raise ValueError(f"weight_col {weight_col!r} contains missing or nonfinite values on valid rows.")
            if np.any(w_valid_rows < 0.0):
                raise ValueError(f"weight_col {weight_col!r} contains negative weights.")
    else:
        w_all = None

    env_series = out[env_col].astype(str)
    unique_envs = sorted(env_series.unique().tolist())

    param_rows: list[dict[str, Any]] = []
    centered_arr = np.full(len(out), np.nan, dtype=np.float64)
    std_arr = np.full(len(out), np.nan, dtype=np.float64)

    for env in unique_envs:
        env_idx = np.flatnonzero(env_series.to_numpy() == env)
        n_total = int(len(env_idx))
        env_valid_local = valid_mask[env_idx]
        valid_idx = env_idx[env_valid_local]
        n_valid = int(len(valid_idx))
        n_invalid = n_total - n_valid

        if n_valid == 0:
            param_rows.append(
                {
                    env_col: env,
                    "n_total": n_total,
                    "n_valid": 0,
                    "n_missing_or_nonfinite": n_invalid,
                    "env_mean": np.nan,
                    "env_std": np.nan,
                    "granularity_basis": granularity_basis,
                    "weight_col": weight_col,
                    "ddof": ddof,
                    "standardization_valid": False,
                    "status": "no_valid_targets",
                }
            )
            continue

        y_e = parsed[valid_idx]

        if w_all is None:
            env_mean = float(np.mean(y_e))
            if n_valid > ddof:
                env_var = float(np.sum((y_e - env_mean) ** 2) / (n_valid - ddof))
                env_std = float(math.sqrt(max(env_var, 0.0)))
            else:
                env_std = float("nan")
        else:
            w_e = w_all[valid_idx]
            w1 = float(np.sum(w_e))
            if w1 <= 0.0:
                param_rows.append(
                    {
                        env_col: env,
                        "n_total": n_total,
                        "n_valid": n_valid,
                        "n_missing_or_nonfinite": n_invalid,
                        "env_mean": np.nan,
                        "env_std": np.nan,
                        "granularity_basis": granularity_basis,
                        "weight_col": weight_col,
                        "ddof": ddof,
                        "standardization_valid": False,
                        "status": "zero_total_weight",
                    }
                )
                continue
            env_mean = float(np.sum(w_e * y_e) / w1)
            sq_dev = float(np.sum(w_e * (y_e - env_mean) ** 2))
            if ddof == 0:
                env_std = float(math.sqrt(max(sq_dev / w1, 0.0)))
            else:
                w2 = float(np.sum(w_e ** 2))
                denom = w1 - (w2 / w1)
                if denom > 1e-12 * w1:
                    env_std = float(math.sqrt(max(sq_dev / denom, 0.0)))
                else:
                    env_std = float("nan")

        centered_vals = y_e - env_mean
        centered_arr[valid_idx] = centered_vals

        if n_valid == 1 or (not math.isfinite(env_std)):
            status = "single_observation_env" if n_valid == 1 else "undefined_weighted_std"
            std_valid = False
        elif env_std <= std_tol:
            status = "zero_variance_env"
            std_valid = False
        else:
            status = "ok"
            std_valid = True
            std_arr[valid_idx] = centered_vals / env_std

        param_rows.append(
            {
                env_col: env,
                "n_total": n_total,
                "n_valid": n_valid,
                "n_missing_or_nonfinite": n_invalid,
                "env_mean": env_mean,
                "env_std": env_std,
                "granularity_basis": granularity_basis,
                "weight_col": weight_col,
                "ddof": ddof,
                "standardization_valid": std_valid,
                "status": status,
            }
        )

    out["yield_env_centered"] = centered_arr
    out["yield_env_standardized"] = std_arr

    env_params_df = pd.DataFrame(param_rows)
    if len(env_params_df) > 0:
        env_params_df = env_params_df.sort_values(env_col, kind="mergesort").reset_index(drop=True)

    status_counts = (
        env_params_df["status"].value_counts().to_dict() if len(env_params_df) > 0 else {}
    )
    diagnostics: dict[str, Any] = {
        "granularity_basis": granularity_basis,
        "weight_col": weight_col,
        "ddof": ddof,
        "std_tol": std_tol,
        "n_environments": int(len(env_params_df)),
        "n_standardized_valid_envs": int(env_params_df["standardization_valid"].sum()) if len(env_params_df) else 0,
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "held_out_params_unavailable_at_inference": True,
        "restoration_requires_location_and_scale": True,
    }
    return WithinEnvTransformResult(
        transformed_df=out,
        env_params_df=env_params_df,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 4. Within-environment fixed-effect BLUE candidate (NumPy/SciPy only)
# ---------------------------------------------------------------------------


def _count_bipartite_components(
    hybrid_idx: np.ndarray,
    block_idx: np.ndarray,
    n_hybrids: int,
    n_blocks: int,
) -> tuple[int, list[int]]:
    """Count connected components of the hybrid-by-block bipartite incidence graph via BFS.

    All pairwise hybrid contrasts tau_h1 - tau_h2 are estimable in the additive fixed-effect
    model y = X_H tau + Z_B beta + e if and only if the bipartite graph has exactly 1
    connected component (Bose, 1947; Searle, 1971).
    """
    n_nodes = n_hybrids + n_blocks
    adj: list[set[int]] = [set() for _ in range(n_nodes)]
    for h, b in zip(hybrid_idx.tolist(), block_idx.tolist()):
        b_node = n_hybrids + b
        adj[h].add(b_node)
        adj[b_node].add(h)

    visited = [False] * n_nodes
    comp_sizes: list[int] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        q: deque[int] = deque([start])
        visited[start] = True
        size = 0
        while q:
            u = q.popleft()
            size += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp_sizes.append(size)
    comp_sizes.sort(reverse=True)
    return len(comp_sizes), comp_sizes


def _factor_completeness(df: pd.DataFrame, col: str) -> tuple[bool, str | None]:
    """Return (is_complete, diagnostic_note) for an experimental design factor column."""
    if col not in df.columns:
        return False, f"absent:{col}"
    s = df[col]
    n_missing = int(s.isna().sum())
    if pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
        n_missing += int(s.dropna().astype(str).str.strip().eq("").sum())
    if n_missing == len(df):
        return False, f"all_missing:{col}"
    if n_missing > 0:
        return False, f"partially_missing:{col}({n_missing}/{len(df)})"
    return True, None


def _build_nested_blocking_candidates(
    env_df: pd.DataFrame,
    experiment_col: str,
    replicate_col: str,
    block_col: str,
) -> tuple[list[tuple[str, np.ndarray, int]], tuple[str, ...]]:
    """Construct nested blocking-stratum candidates from finest to coarsest for one environment.

    Respects agricultural field-trial nesting:
      Experiment -> Experiment:Replicate -> Experiment:Replicate:Block
    Omits absent, all-missing, partially missing, or degenerate (constant) factors and
    records every excluded factor in ``missing_or_partial_factors``.
    """
    notes: list[str] = []
    exp_ok, exp_note = _factor_completeness(env_df, experiment_col)
    rep_ok, rep_note = _factor_completeness(env_df, replicate_col)
    blk_ok, blk_note = _factor_completeness(env_df, block_col)

    for note in (exp_note, rep_note, blk_note):
        if note is not None:
            notes.append(note)

    def _encode_tuple(cols: list[str]) -> tuple[np.ndarray, int]:
        keys = env_df[cols].astype(str).agg("||".join, axis=1)
        codes, uniques = pd.factorize(keys, sort=True)
        return codes.astype(np.int64, copy=False), int(len(uniques))

    raw_candidates: list[tuple[str, np.ndarray, int]] = []

    if blk_ok:
        blk_cols = ([experiment_col] if exp_ok else []) + ([replicate_col] if rep_ok else []) + [block_col]
        codes, k = _encode_tuple(blk_cols)
        if k >= 2:
            raw_candidates.append((":".join(blk_cols), codes, k))
    if rep_ok:
        rep_cols = ([experiment_col] if exp_ok else []) + [replicate_col]
        codes, k = _encode_tuple(rep_cols)
        if k >= 2:
            raw_candidates.append((":".join(rep_cols), codes, k))
    if exp_ok:
        codes, k = _encode_tuple([experiment_col])
        if k >= 2:
            raw_candidates.append((experiment_col, codes, k))

    # Deduplicate identical partitions (e.g., if Block has only 1 level per Replicate,
    # Experiment:Replicate:Block has the exact same level count as Experiment:Replicate).
    deduped: list[tuple[str, np.ndarray, int]] = []
    seen_level_counts: set[int] = set()
    # Keep coarser name when finer factor adds zero extra strata (same K)
    for name, codes, k in reversed(raw_candidates):
        if k not in seen_level_counts:
            seen_level_counts.add(k)
            deduped.append((name, codes, k))
    deduped.reverse()  # finest to coarsest

    return deduped, tuple(notes)


def _solve_connected_blue_schur(
    y: np.ndarray,
    hybrid_idx: np.ndarray,
    block_idx: np.ndarray,
    n_hybrids: int,
    n_blocks: int,
    *,
    min_residual_df: int = 1,
    max_condition_number: float = 1e10,
    rank_tol: float = 1e-10,
) -> tuple[bool, dict[str, Any]]:
    """Solve identifiable sum-to-zero fixed-effect BLUEs via Schur-complement Cholesky.

    Model:
        y = X_H tau + Z_B beta + e,   subject to sum_{k=1}^K beta_k = 0.

    Under sum(beta_k) = 0, tau_h is uniquely identifiable as the equal-block-weighted
    marginal adjusted hybrid mean (LSMEAN / BLUE), and tau_h1 - tau_h2 is invariant to
    any choice of identifiability constraint whenever the design is connected (C = 1).

    Eliminating tau using D_H = X_H^T X_H = diag(n_1, ..., n_H) yields the exact
    (K-1) x (K-1) reduced intra-block information matrix:
        A = S_BB - W^T D_H^{-1} W,   b = Z_tilde^T y - W^T y_bar_H.
    A is strictly positive definite iff C = 1.
    """
    n_plots = int(len(y))
    n_components, comp_sizes = _count_bipartite_components(
        hybrid_idx, block_idx, n_hybrids, n_blocks
    )
    rank_design = n_hybrids + n_blocks - n_components
    residual_df = n_plots - rank_design

    base_info: dict[str, Any] = {
        "n_blocks": n_blocks,
        "n_connected_components": n_components,
        "component_sizes": comp_sizes[:5],
        "rank_design": rank_design,
        "residual_df": residual_df,
        "condition_number": None,
        "residual_mse": None,
    }

    if n_blocks >= n_plots:
        base_info["failure_reason"] = "saturated_blocks_k_ge_n"
        return False, base_info

    if n_components > 1:
        base_info["failure_reason"] = "disconnected_design"
        return False, base_info

    if residual_df < min_residual_df:
        base_info["failure_reason"] = "insufficient_residual_df"
        return False, base_info

    k_red = n_blocks - 1
    d_h = np.bincount(hybrid_idx, minlength=n_hybrids).astype(np.float64)
    y_sum_h = np.bincount(hybrid_idx, weights=y, minlength=n_hybrids).astype(np.float64)
    y_bar_h = y_sum_h / d_h

    # Construct W = X_H^T Z_tilde (H x (K-1)), S_BB = Z_tilde^T Z_tilde ((K-1) x (K-1)),
    # and zt_y = Z_tilde^T y without materializing an N x (H + K - 1) dense matrix.
    # For observation in block k < K-1: Z_tilde row has +1 in col k.
    # For observation in block K-1 (last block): Z_tilde row has -1 in all K-1 cols.
    counts_hb = np.zeros((n_hybrids, n_blocks), dtype=np.float64)
    np.add.at(counts_hb, (hybrid_idx, block_idx), 1.0)
    w_mat = counts_hb[:, :k_red] - counts_hb[:, [k_red]]  # shape (H, K-1)

    n_per_block = counts_hb.sum(axis=0)  # shape (K,)
    s_bb = np.diag(n_per_block[:k_red]) + n_per_block[k_red]  # exact Z_tilde^T Z_tilde

    y_sum_b = np.bincount(block_idx, weights=y, minlength=n_blocks).astype(np.float64)
    zt_y = y_sum_b[:k_red] - y_sum_b[k_red]

    # Reduced Schur-complement system: A beta_red = b
    inv_d_w = w_mat / d_h[:, None]  # D_H^{-1} W, shape (H, K-1)
    a_mat = s_bb - (w_mat.T @ inv_d_w)
    a_mat = 0.5 * (a_mat + a_mat.T)  # enforce exact numerical symmetry
    b_vec = zt_y - (w_mat.T @ y_bar_h)

    evals = linalg.eigvalsh(a_mat)
    lam_max = float(evals[-1])
    lam_min = float(evals[0])

    if lam_max <= 0.0 or lam_min <= rank_tol * max(lam_max, 1.0):
        base_info["failure_reason"] = "rank_deficient_information_matrix"
        return False, base_info

    cond = lam_max / lam_min
    base_info["condition_number"] = float(cond)
    if cond > max_condition_number:
        base_info["failure_reason"] = "ill_conditioned_design"
        return False, base_info

    try:
        c_factor, lower = linalg.cho_factor(a_mat, lower=True, check_finite=True)
    except linalg.LinAlgError:
        base_info["failure_reason"] = "cholesky_factorization_failed"
        return False, base_info

    beta_red = linalg.cho_solve((c_factor, lower), b_vec, check_finite=True)
    beta_last = -float(np.sum(beta_red))
    beta_full = np.concatenate([beta_red, np.array([beta_last], dtype=np.float64)])

    # Unique identifiable marginal adjusted hybrid means under sum(beta_k) = 0
    tau_hat = y_bar_h - (inv_d_w @ beta_red)

    fitted = tau_hat[hybrid_idx] + beta_full[block_idx]
    residuals = y - fitted
    sse = float(max(0.0, float(np.dot(residuals, residuals))))
    mse = sse / float(residual_df)
    base_info["residual_mse"] = mse

    # Exact BLUE standard errors via block-matrix inverse:
    # Cov(tau_hat) = mse * (D_H^{-1} + (D_H^{-1} W) A^{-1} (D_H^{-1} W)^T)
    # Solve L V = (D_H^{-1} W)^T => diag(U A^{-1} U^T) = sum(V^2, axis=0)
    v_mat = linalg.solve_triangular(c_factor, inv_d_w.T, lower=True, check_finite=True)
    diag_quad = np.sum(v_mat * v_mat, axis=0)
    var_tau = mse * ((1.0 / d_h) + diag_quad)
    se_tau = np.sqrt(np.maximum(var_tau, 0.0))

    base_info.update(
        {
            "tau_hat": tau_hat,
            "se_tau": se_tau,
            "beta_full": beta_full,
            "failure_reason": None,
        }
    )
    return True, base_info


def estimate_within_environment_blues(
    trait_df: pd.DataFrame,
    *,
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    target_col: str = "Yield_Mg_ha",
    experiment_col: str = "Experiment",
    replicate_col: str = "Replicate",
    block_col: str = "Block",
    allow_stratum_downgrade: bool = True,
    allow_fallback_to_mean: bool = True,
    min_residual_df: int = 1,
    max_condition_number: float = 1e10,
    missing_tokens: tuple[str, ...] = EXPLICIT_MISSING_TOKENS,
) -> BlueEstimationResult:
    """Estimate within-environment fixed-effect adjusted hybrid means (BLUEs).

    Each environment is solved strictly independently (zero cross-environment sharing).
    Uses exact bipartite connectedness verification and identifiable sum-to-zero block
    constraints via Schur-complement Cholesky solving—never interpreting arbitrary
    pseudoinverse coefficients as valid adjusted hybrid means.

    When blocking adjustment is not mathematically defensible (disconnected design,
    rank deficiency, ill-conditioning, or insufficient residual df):
      - If ``allow_stratum_downgrade=True``, tries the next coarser complete nested
        blocking stratum (e.g., ``Experiment:Replicate`` if ``Experiment:Replicate:Block``
        is disconnected) and labels status ``blue_estimated_coarser_stratum``.
      - If no blocking stratum is defensible and ``allow_fallback_to_mean=True``, falls
        back explicitly to simple hybrid means with ``blue_status="fallback_simple_mean"``,
        ``is_fallback_to_mean=True``, and ``blue_se=NaN``.
      - If ``allow_fallback_to_mean=False``, leaves ``yield_blue=NaN`` and
        ``blue_status="failed_no_fallback"``.
    """
    _require_non_missing_key_columns(trait_df, (env_col, hybrid_col))
    selection = select_valid_yield_observations(
        trait_df, target_col=target_col, missing_tokens=missing_tokens
    )
    valid_df = selection.valid_df

    if len(valid_df) == 0:
        empty_blue = pd.DataFrame(
            columns=[
                env_col,
                hybrid_col,
                "yield_blue",
                "blue_se",
                "yield_mean",
                "blue_minus_mean",
                "n_valid_replicates",
                "blocking_stratum_used",
                "blue_status",
                "is_fallback_to_mean",
            ]
        )
        empty_diag = pd.DataFrame(
            columns=[
                env_col,
                "n_plots",
                "n_hybrids",
                "n_blocks",
                "n_connected_components",
                "rank_design",
                "residual_df",
                "condition_number",
                "residual_mse",
                "blocking_stratum_used",
                "blue_status",
                "fallback_used",
                "fallback_reason",
                "missing_or_partial_factors",
                "attempted_strata",
            ]
        )
        return BlueEstimationResult(
            blue_df=empty_blue,
            env_diagnostics_df=empty_diag,
            summary={"n_environments": 0, "status_counts": {}},
        )

    valid_df = valid_df.copy()
    valid_df[env_col] = valid_df[env_col].astype(str)
    valid_df[hybrid_col] = valid_df[hybrid_col].astype(str)

    blue_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    for env in sorted(valid_df[env_col].unique().tolist()):
        env_df = valid_df.loc[valid_df[env_col] == env]
        y = env_df[target_col].to_numpy(dtype=np.float64, copy=False)
        n_plots = int(len(env_df))

        hybrid_codes, unique_hybrids = pd.factorize(env_df[hybrid_col], sort=True)
        hybrid_idx = hybrid_codes.astype(np.int64, copy=False)
        n_hybrids = int(len(unique_hybrids))

        n_rep_h = np.bincount(hybrid_idx, minlength=n_hybrids).astype(np.int64)
        mean_h = np.bincount(hybrid_idx, weights=y, minlength=n_hybrids).astype(np.float64) / n_rep_h

        candidates, missing_notes = _build_nested_blocking_candidates(
            env_df,
            experiment_col=experiment_col,
            replicate_col=replicate_col,
            block_col=block_col,
        )

        # Case 1: Fewer than 2 hybrids OR no multi-level complete blocking factor
        if n_hybrids < 2 or not candidates:
            res_df = n_plots - n_hybrids
            if res_df >= 1:
                resid = y - mean_h[hybrid_idx]
                mse = float(max(0.0, float(np.dot(resid, resid))) / float(res_df))
                se_h = np.sqrt(np.maximum(mse / n_rep_h.astype(np.float64), 0.0))
            else:
                mse = None
                se_h = np.full(n_hybrids, np.nan, dtype=np.float64)

            status = "exact_simple_mean_single_hybrid" if n_hybrids < 2 else "exact_simple_mean_no_blocking"
            diag = BlueDesignDiagnostics(
                env=env,
                n_plots=n_plots,
                n_hybrids=n_hybrids,
                n_blocks=1,
                n_connected_components=1,
                rank_design=n_hybrids,
                residual_df=res_df,
                condition_number=1.0,
                residual_mse=mse,
                blocking_stratum_used=None,
                blue_status=status,
                fallback_used=False,
                fallback_reason=None,
                missing_or_partial_factors=missing_notes,
                attempted_strata=(),
            )
            diag_rows.append(diag.to_dict())
            for h_i, hyb in enumerate(unique_hybrids.tolist()):
                blue_rows.append(
                    {
                        env_col: env,
                        hybrid_col: str(hyb),
                        "yield_blue": float(mean_h[h_i]),
                        "blue_se": float(se_h[h_i]) if math.isfinite(float(se_h[h_i])) else np.nan,
                        "yield_mean": float(mean_h[h_i]),
                        "blue_minus_mean": 0.0,
                        "n_valid_replicates": int(n_rep_h[h_i]),
                        "blocking_stratum_used": None,
                        "blue_status": status,
                        "is_fallback_to_mean": False,
                    }
                )
            continue

        # Case 2: Try nested blocking strata from finest to coarsest
        strata_to_try = candidates if allow_stratum_downgrade else candidates[:1]
        attempted_log: list[dict[str, Any]] = []
        solved_result: dict[str, Any] | None = None
        solved_stratum: str | None = None
        solved_idx: int = -1

        for idx_s, (stratum_name, block_codes, n_blocks) in enumerate(strata_to_try):
            ok, info = _solve_connected_blue_schur(
                y=y,
                hybrid_idx=hybrid_idx,
                block_idx=block_codes,
                n_hybrids=n_hybrids,
                n_blocks=n_blocks,
                min_residual_df=min_residual_df,
                max_condition_number=max_condition_number,
            )
            attempted_log.append(
                {
                    "stratum": stratum_name,
                    "n_blocks": n_blocks,
                    "n_connected_components": info["n_connected_components"],
                    "rank_design": info["rank_design"],
                    "residual_df": info["residual_df"],
                    "condition_number": info["condition_number"],
                    "ok": ok,
                    "failure_reason": info["failure_reason"],
                }
            )
            if ok:
                solved_result = info
                solved_stratum = stratum_name
                solved_idx = idx_s
                break

        if solved_result is not None:
            status = "blue_estimated" if solved_idx == 0 else "blue_estimated_coarser_stratum"
            tau_hat = solved_result["tau_hat"]
            se_tau = solved_result["se_tau"]
            diag = BlueDesignDiagnostics(
                env=env,
                n_plots=n_plots,
                n_hybrids=n_hybrids,
                n_blocks=int(solved_result["n_blocks"]),
                n_connected_components=int(solved_result["n_connected_components"]),
                rank_design=int(solved_result["rank_design"]),
                residual_df=int(solved_result["residual_df"]),
                condition_number=solved_result["condition_number"],
                residual_mse=solved_result["residual_mse"],
                blocking_stratum_used=solved_stratum,
                blue_status=status,
                fallback_used=False,
                fallback_reason=None,
                missing_or_partial_factors=missing_notes,
                attempted_strata=tuple(attempted_log),
            )
            diag_rows.append(diag.to_dict())
            for h_i, hyb in enumerate(unique_hybrids.tolist()):
                yb = float(tau_hat[h_i])
                ym = float(mean_h[h_i])
                blue_rows.append(
                    {
                        env_col: env,
                        hybrid_col: str(hyb),
                        "yield_blue": yb,
                        "blue_se": float(se_tau[h_i]),
                        "yield_mean": ym,
                        "blue_minus_mean": yb - ym,
                        "n_valid_replicates": int(n_rep_h[h_i]),
                        "blocking_stratum_used": solved_stratum,
                        "blue_status": status,
                        "is_fallback_to_mean": False,
                    }
                )
        else:
            # No blocking stratum was defensible — never return arbitrary pseudoinverse estimates
            first_attempt = attempted_log[0]
            reasons_joined = "; ".join(
                f"{a['stratum']}:{a['failure_reason']}" for a in attempted_log
            )
            status = "fallback_simple_mean" if allow_fallback_to_mean else "failed_no_fallback"
            diag = BlueDesignDiagnostics(
                env=env,
                n_plots=n_plots,
                n_hybrids=n_hybrids,
                n_blocks=int(first_attempt["n_blocks"]),
                n_connected_components=int(first_attempt["n_connected_components"]),
                rank_design=int(first_attempt["rank_design"]),
                residual_df=int(first_attempt["residual_df"]),
                condition_number=first_attempt["condition_number"],
                residual_mse=None,
                blocking_stratum_used=None,
                blue_status=status,
                fallback_used=allow_fallback_to_mean,
                fallback_reason=reasons_joined,
                missing_or_partial_factors=missing_notes,
                attempted_strata=tuple(attempted_log),
            )
            diag_rows.append(diag.to_dict())
            for h_i, hyb in enumerate(unique_hybrids.tolist()):
                ym = float(mean_h[h_i])
                yb = ym if allow_fallback_to_mean else np.nan
                blue_rows.append(
                    {
                        env_col: env,
                        hybrid_col: str(hyb),
                        "yield_blue": yb,
                        "blue_se": np.nan,
                        "yield_mean": ym,
                        "blue_minus_mean": 0.0 if allow_fallback_to_mean else np.nan,
                        "n_valid_replicates": int(n_rep_h[h_i]),
                        "blocking_stratum_used": None,
                        "blue_status": status,
                        "is_fallback_to_mean": bool(allow_fallback_to_mean),
                    }
                )

    blue_df = (
        pd.DataFrame(blue_rows)
        .sort_values([env_col, hybrid_col], kind="mergesort")
        .reset_index(drop=True)
    )
    env_diagnostics_df = (
        pd.DataFrame(diag_rows)
        .sort_values(env_col, kind="mergesort")
        .reset_index(drop=True)
    )

    status_counts = (
        env_diagnostics_df["blue_status"].value_counts().to_dict()
        if len(env_diagnostics_df) > 0
        else {}
    )
    summary: dict[str, Any] = {
        "n_environments": int(len(env_diagnostics_df)),
        "n_env_hybrid_pairs": int(len(blue_df)),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "n_fallback_environments": int(env_diagnostics_df["fallback_used"].sum())
        if len(env_diagnostics_df)
        else 0,
        "allow_stratum_downgrade": allow_stratum_downgrade,
        "allow_fallback_to_mean": allow_fallback_to_mean,
    }
    return BlueEstimationResult(
        blue_df=blue_df,
        env_diagnostics_df=env_diagnostics_df,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 5. Candidate precision and replication weights
# ---------------------------------------------------------------------------


def compute_candidate_precision_weights(
    aggregated_df: pd.DataFrame,
    *,
    blue_df: pd.DataFrame | None = None,
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    min_variance_floor: float | None = None,
) -> pd.DataFrame:
    """Compute non-final candidate weighting columns for (Env, Hybrid) observations.

    Important statistical precautions encoded here:
      - Replicate counts (n_ij) are NOT automatically optimal statistical precision weights
        when plot error variance varies across environments or blocking designs.
      - Zero-variance (s_ij^2 == 0) and single-observation (n_ij == 1) groups NEVER receive
        infinite inverse-variance weights; undefined or zero-variance inverse-variance
        candidates are explicitly NaN unless the caller supplies a strictly positive
        ``min_variance_floor``.
      - Final weighting selection remains deferred to Phase 4 cross-validation.
    """
    required = {env_col, hybrid_col, "n_valid_replicates", "yield_var", "yield_se"}
    missing = sorted(required - set(aggregated_df.columns))
    if missing:
        raise KeyError(f"aggregated_df is missing required columns for weight calculation: {missing}")
    if min_variance_floor is not None and (not math.isfinite(min_variance_floor) or min_variance_floor <= 0.0):
        raise ValueError(f"min_variance_floor must be strictly positive and finite, got {min_variance_floor!r}")

    out = aggregated_df[[env_col, hybrid_col, "n_valid_replicates", "yield_var", "yield_se"]].copy()
    out = out.rename(
        columns={
            "yield_var": "raw_sampling_variance",
            "yield_se": "raw_standard_error",
        }
    )

    n_rep = out["n_valid_replicates"].to_numpy(dtype=np.float64)
    raw_var = out["raw_sampling_variance"].to_numpy(dtype=np.float64)
    raw_se = out["raw_standard_error"].to_numpy(dtype=np.float64)

    out["weight_equal"] = np.ones(len(out), dtype=np.float64)
    out["weight_replicate_count"] = n_rep
    out["weight_sqrt_replicate_count"] = np.sqrt(np.maximum(n_rep, 0.0))

    # Direct inverse squared SE: strictly finite; NaN for n=1 or zero-variance groups
    if min_variance_floor is None:
        valid_inv = np.isfinite(raw_se) & (raw_se > 0.0)
        inv_se2 = np.where(valid_inv, 1.0 / np.where(valid_inv, raw_se ** 2, 1.0), np.nan)
    else:
        eff_var = np.where(np.isfinite(raw_var), np.maximum(raw_var, min_variance_floor), np.nan)
        valid_inv = np.isfinite(eff_var) & (n_rep >= 2.0)
        inv_se2 = np.where(valid_inv, n_rep / np.where(valid_inv, eff_var, 1.0), np.nan)
    out["raw_inv_se2_defined"] = inv_se2

    # Environment-level pooled within-hybrid error variance:
    # s_{p,e}^2 = sum_{i: n_i >= 2} (n_i - 1) s_i^2 / sum_{i: n_i >= 2} (n_i - 1)
    env_pooled_map: dict[str, float] = {}
    for env, grp in out.groupby(env_col, sort=True):
        g_n = grp["n_valid_replicates"].to_numpy(dtype=np.float64)
        g_v = grp["raw_sampling_variance"].to_numpy(dtype=np.float64)
        df_mask = (g_n >= 2.0) & np.isfinite(g_v)
        if bool(np.any(df_mask)):
            dfs = g_n[df_mask] - 1.0
            total_df = float(np.sum(dfs))
            pooled_var = float(np.sum(dfs * g_v[df_mask]) / total_df) if total_df > 0.0 else float("nan")
        else:
            pooled_var = float("nan")
        env_pooled_map[str(env)] = pooled_var

    pooled_arr = out[env_col].astype(str).map(env_pooled_map).to_numpy(dtype=np.float64)
    out["env_pooled_error_var"] = pooled_arr
    if min_variance_floor is None:
        valid_pooled = np.isfinite(pooled_arr) & (pooled_arr > 0.0) & (n_rep >= 1.0)
        out["weight_env_pooled_precision"] = np.where(
            valid_pooled, n_rep / np.where(valid_pooled, pooled_arr, 1.0), np.nan
        )
    else:
        eff_pooled = np.where(np.isfinite(pooled_arr), np.maximum(pooled_arr, min_variance_floor), np.nan)
        valid_pooled = np.isfinite(eff_pooled) & (n_rep >= 1.0)
        out["weight_env_pooled_precision"] = np.where(
            valid_pooled, n_rep / np.where(valid_pooled, eff_pooled, 1.0), np.nan
        )

    # Optional Stage-2 BLUE inverse-variance weights (1 / blue_se^2) when BLUE SE is available
    if blue_df is not None:
        if "blue_se" not in blue_df.columns:
            raise KeyError("blue_df must contain 'blue_se' when supplied.")
        blue_sub = blue_df[[env_col, hybrid_col, "blue_se"]].copy()
        blue_sub[env_col] = blue_sub[env_col].astype(str)
        blue_sub[hybrid_col] = blue_sub[hybrid_col].astype(str)
        out[env_col] = out[env_col].astype(str)
        out[hybrid_col] = out[hybrid_col].astype(str)
        out = out.merge(blue_sub, on=[env_col, hybrid_col], how="left", sort=False)
        b_se = out["blue_se"].to_numpy(dtype=np.float64)
        if min_variance_floor is None:
            valid_b = np.isfinite(b_se) & (b_se > 0.0)
            out["weight_blue_inv_se2"] = np.where(
                valid_b, 1.0 / np.where(valid_b, b_se ** 2, 1.0), np.nan
            )
        else:
            b_var = np.where(np.isfinite(b_se), np.maximum(b_se ** 2, min_variance_floor), np.nan)
            valid_b = np.isfinite(b_var)
            out["weight_blue_inv_se2"] = np.where(
                valid_b, 1.0 / np.where(valid_b, b_var, 1.0), np.nan
            )

    # Hard safety invariant: ZERO infinite weights anywhere
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col].dtype):
            if bool(np.isinf(out[col].to_numpy(dtype=np.float64, na_value=np.nan)).any()):
                raise RuntimeError(f"Non-finite infinite weight detected in column {col!r}.")

    return out.sort_values([env_col, hybrid_col], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Fold-isolated training vs. held-out evaluation entry points
# ---------------------------------------------------------------------------


def prepare_training_phenotypes(
    train_trait_df: pd.DataFrame,
    *,
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    target_col: str = "Yield_Mg_ha",
    include_blues: bool = True,
    transform_basis: Literal["pair", "plot"] = "pair",
    transform_weight_col: str | None = None,
    allow_blue_stratum_downgrade: bool = True,
    allow_blue_fallback_to_mean: bool = True,
    min_variance_floor: float | None = None,
) -> PhenotypePreparationBundle:
    """Prepare all candidate training-side phenotype representations on an explicit training subset.

    Never touches held-out data and never writes global preprocessing artifacts.
    Supports both pair-level (default) and plot-level within-environment transformation basis.
    """
    agg = aggregate_env_hybrid_phenotypes(
        train_trait_df, env_col=env_col, hybrid_col=hybrid_col, target_col=target_col
    )

    blue_res: BlueEstimationResult | None = None
    if include_blues:
        blue_res = estimate_within_environment_blues(
            train_trait_df,
            env_col=env_col,
            hybrid_col=hybrid_col,
            target_col=target_col,
            allow_stratum_downgrade=allow_blue_stratum_downgrade,
            allow_fallback_to_mean=allow_blue_fallback_to_mean,
        )

    weights_df = compute_candidate_precision_weights(
        agg.aggregated_df,
        blue_df=blue_res.blue_df if blue_res is not None else None,
        env_col=env_col,
        hybrid_col=hybrid_col,
        min_variance_floor=min_variance_floor,
    )

    if transform_basis == "pair":
        mean_transforms = transform_within_environment_targets(
            agg.aggregated_df,
            env_col=env_col,
            target_col="yield_mean",
            granularity_basis="pair",
            weight_col=transform_weight_col,
        )
    else:
        valid_plots = select_valid_yield_observations(train_trait_df, target_col=target_col).valid_df
        mean_transforms = transform_within_environment_targets(
            valid_plots,
            env_col=env_col,
            target_col=target_col,
            granularity_basis="plot",
            weight_col=transform_weight_col,
        )

    blue_transforms: WithinEnvTransformResult | None = None
    if blue_res is not None:
        blue_transforms = transform_within_environment_targets(
            blue_res.blue_df,
            env_col=env_col,
            target_col="yield_blue",
            granularity_basis="pair",
            weight_col=transform_weight_col if transform_weight_col in blue_res.blue_df.columns else None,
        )

    return PhenotypePreparationBundle(
        aggregation=agg,
        blue=blue_res,
        weights_df=weights_df,
        mean_transforms=mean_transforms,
        blue_transforms=blue_transforms,
        blup_status=dict(BLUP_DEFERRED_NOTES),
    )


def prepare_evaluation_targets(
    eval_trait_df: pd.DataFrame,
    *,
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    target_col: str = "Yield_Mg_ha",
) -> EvaluationTargetBundle:
    """Construct held-out observed (Env, Hybrid) evaluation targets strictly separate from training.

    Produces only observed aggregated yields and replicate counts needed to evaluate
    within-environment Pearson correlation (Mean_r). Does NOT fit or expose training-side
    scaling parameters or use held-out yields to rescale predictions.
    """
    agg = aggregate_env_hybrid_phenotypes(
        eval_trait_df, env_col=env_col, hybrid_col=hybrid_col, target_col=target_col
    )
    eval_cols = [
        env_col,
        hybrid_col,
        "yield_mean",
        "yield_median",
        "n_valid_replicates",
        "n_total_plots",
        "yield_var",
        "yield_se",
    ]
    targets_df = agg.aggregated_df[eval_cols].copy()
    return EvaluationTargetBundle(
        targets_df=targets_df,
        all_missing_groups_df=agg.all_missing_groups_df.copy(),
        target_audit=agg.target_audit,
        audit=agg.audit,
    )
