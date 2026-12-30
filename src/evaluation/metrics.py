"""Official competition metric implementation and strict prediction validation.

Distinguishes explicitly verified organizer rules from unresolved EvalAI backend
edge-case behavior and our strict internal evaluation assumptions.

Verified official rule (maizegxeprediction.org/about/ & Dec 15, 2026 announcement):
  - Primary metric: equal-weight (unweighted) arithmetic average of per-environment
    Pearson correlation coefficients:
        Mean_r = (1 / E) * sum_{e=1}^E r_e
  - Predictions must vary within each environment.
  - Organizers may exclude failed or extreme locations/hybrids before final scoring.

Unresolved organizer backend behavior (NOT assumed as verified):
  - Exact EvalAI handling of constant predictions inside an environment (reject vs. 0 vs. NaN).
  - Exact EvalAI handling of constant observed targets or environments with n < 2 pairs.
  - Exact organizer Stage-1 phenotype aggregation used to compute hidden 2026 observed yields.
  - Final evaluation selection discrepancy between /about/ ("highest scoring") and the
    Dec 15 announcement ("leaderboard displays the most recent submission").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED_KEY_COLS: tuple[str, str] = ("Env", "Hybrid")

UNDEFINED_ENV_POLICY_NOTES: dict[str, Any] = {
    "verified_official_metric": (
        "Equal-weight (unweighted) arithmetic mean of per-location Pearson correlation "
        "coefficients (Mean_r = (1/E) * sum_e r_e) between submitted and observed 2026 values."
    ),
    "verified_official_constraints": [
        "Predictions must vary within each environment.",
        "Organizers may drop failed/extreme locations or hybrids prior to final evaluation.",
    ],
    "unresolved_official_behaviors": [
        "Backend behavior on constant predictions inside an environment (error vs. 0 vs. NaN vs. drop).",
        "Backend behavior on constant observed targets inside an environment.",
        "Backend behavior on environments containing fewer than 2 valid observations.",
        "Backend behavior on missing or nonfinite submission values.",
        "Exact organizer phenotype aggregation method (simple mean vs. BLUE/BLUP/spatial adjustment).",
        "Final scoring selection discrepancy: highest submission (/about/) vs. most-recent display (Dec 15).",
    ],
    "internal_default_policy": "strict_flag",
    "internal_policy_rationale": (
        "Under 'strict_flag', any undefined environment sets primary_valid=False and "
        "primary_mean_r=None so invalid models can never masquerade as valid high scores. "
        "Diagnostic alternatives ('defined_only' and 'undefined_as_zero') are computed and "
        "explicitly labeled as internal diagnostics—never as verified official behavior."
    ),
}


class EvaluationContractError(ValueError):
    """Raised when prediction or evaluation target tables violate alignment/integrity contracts."""


@dataclass(frozen=True)
class EnvironmentMetricRecord:
    """Per-environment primary and secondary diagnostic metrics."""

    env: str
    n_obs: int
    pearson_r: float | None
    r_status: str
    spearman_r: float | None
    rmse: float
    mae: float
    mean_bias: float
    true_std: float
    pred_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "Env": self.env,
            "n_obs": self.n_obs,
            "pearson_r": self.pearson_r,
            "r_status": self.r_status,
            "spearman_r": self.spearman_r,
            "rmse": self.rmse,
            "mae": self.mae,
            "mean_bias": self.mean_bias,
            "true_std": self.true_std,
            "pred_std": self.pred_std,
        }


@dataclass
class EvaluationResult:
    """Complete evaluation summary separating primary Mean_r from secondary diagnostics."""

    primary_mean_r: float | None
    primary_valid: bool
    undefined_policy: str
    n_total_envs: int
    n_defined_envs: int
    n_undefined_envs: int
    undefined_envs: tuple[str, ...]
    mean_r_defined_only: float | None
    mean_r_undefined_as_zero: float | None
    global_pearson_r: float | None
    global_r_status: str
    rmse: float
    mae: float
    mean_bias: float
    n_total_pairs: int
    per_env_df: pd.DataFrame
    subset_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "primary_mean_r": self.primary_mean_r,
            "primary_valid": self.primary_valid,
            "undefined_policy": self.undefined_policy,
            "n_total_envs": self.n_total_envs,
            "n_defined_envs": self.n_defined_envs,
            "n_undefined_envs": self.n_undefined_envs,
            "undefined_envs": list(self.undefined_envs),
            "diagnostic_mean_r_defined_only": self.mean_r_defined_only,
            "diagnostic_mean_r_undefined_as_zero": self.mean_r_undefined_as_zero,
            "secondary_global_pearson_r": self.global_pearson_r,
            "secondary_global_r_status": self.global_r_status,
            "secondary_rmse": self.rmse,
            "secondary_mae": self.mae,
            "secondary_mean_bias": self.mean_bias,
            "n_total_pairs": self.n_total_pairs,
            "subset_summaries": self.subset_summaries,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Safe correlation primitives
# ---------------------------------------------------------------------------


def pearson_r_safe(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    std_tol: float = 1e-12,
) -> tuple[float | None, str]:
    """Compute exact Pearson r with explicit edge-case status codes (no silent NaN masking).

    Status codes:
      - ``ok``: valid Pearson r in [-1, 1]
      - ``insufficient_n_lt_2``: fewer than 2 observations
      - ``nonfinite_input``: NaN or Inf encountered
      - ``constant_target``: observed values have zero variance
      - ``constant_prediction``: predicted values have zero variance
      - ``both_constant``: both vectors have zero variance
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
        raise EvaluationContractError(
            f"pearson_r_safe expects matching 1D arrays, got {yt.shape} and {yp.shape}."
        )
    if len(yt) < 2:
        return None, "insufficient_n_lt_2"
    if not (bool(np.all(np.isfinite(yt))) and bool(np.all(np.isfinite(yp)))):
        return None, "nonfinite_input"

    dt = yt - np.mean(yt)
    dp = yp - np.mean(yp)
    norm_t = float(math.sqrt(float(np.dot(dt, dt))))
    norm_p = float(math.sqrt(float(np.dot(dp, dp))))
    scale_t = norm_t / math.sqrt(float(len(yt)))
    scale_p = norm_p / math.sqrt(float(len(yp)))

    const_t = scale_t <= std_tol
    const_p = scale_p <= std_tol
    if const_t and const_p:
        return None, "both_constant"
    if const_t:
        return None, "constant_target"
    if const_p:
        return None, "constant_prediction"

    r_val = float(np.dot(dt, dp) / (norm_t * norm_p))
    # Clamp strictly within [-1.0, 1.0] against 1e-16 floating-point overshoot
    r_val = max(-1.0, min(1.0, r_val))
    return r_val, "ok"


def _spearman_r_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2:
        return None
    if not (bool(np.all(np.isfinite(y_true))) and bool(np.all(np.isfinite(y_pred)))):
        return None
    if float(np.std(y_true)) <= 1e-12 or float(np.std(y_pred)) <= 1e-12:
        return None
    res = stats.spearmanr(y_true, y_pred)
    val = float(res.statistic)
    return val if math.isfinite(val) else None


# ---------------------------------------------------------------------------
# Strict alignment & validation
# ---------------------------------------------------------------------------


def _validate_unique_nonnull_keys(df: pd.DataFrame, label: str) -> None:
    for col in REQUIRED_KEY_COLS:
        if col not in df.columns:
            raise EvaluationContractError(f"[{label}] Missing required identifier column {col!r}.")
        s = df[col]
        if int(s.isna().sum()) > 0:
            raise EvaluationContractError(f"[{label}] Column {col!r} contains missing identifiers.")
        if int(s.astype(str).str.strip().eq("").sum()) > 0:
            raise EvaluationContractError(f"[{label}] Column {col!r} contains blank identifiers.")
    dup_count = int(df.duplicated(subset=list(REQUIRED_KEY_COLS), keep=False).sum())
    if dup_count > 0:
        raise EvaluationContractError(
            f"[{label}] Detected {dup_count} row(s) with duplicate (Env, Hybrid) keys."
        )


def validate_and_align_predictions(
    pred_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    pred_col: str = "y_pred",
    target_col: str = "yield_mean",
    extra_target_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Explicitly align predictions to evaluation targets using unique (Env, Hybrid) keys.

    Rejects:
      - Missing required identifier or value columns
      - Missing/blank identifiers
      - Duplicate prediction or target keys
      - Missing (omitted) prediction keys
      - Unexpected (extra) prediction keys
      - Missing (NaN) or nonfinite (Inf) predictions or targets
      - Wrong row count / shape mismatch

    Order-invariant: shuffled prediction row orders are aligned cleanly on (Env, Hybrid)
    without mutating caller DataFrames.
    """
    if not isinstance(pred_df, pd.DataFrame) or not isinstance(target_df, pd.DataFrame):
        raise EvaluationContractError("Both pred_df and target_df must be pandas DataFrames.")
    if pred_col not in pred_df.columns:
        raise EvaluationContractError(f"[predictions] Missing prediction column {pred_col!r}.")
    if target_col not in target_df.columns:
        raise EvaluationContractError(f"[targets] Missing target column {target_col!r}.")
    if len(target_df) == 0:
        raise EvaluationContractError("[targets] Evaluation target table is empty.")

    _validate_unique_nonnull_keys(pred_df, "predictions")
    _validate_unique_nonnull_keys(target_df, "targets")

    p_keys = set(zip(pred_df["Env"].astype(str), pred_df["Hybrid"].astype(str)))
    t_keys = set(zip(target_df["Env"].astype(str), target_df["Hybrid"].astype(str)))

    missing_keys = t_keys - p_keys
    extra_keys = p_keys - t_keys
    if missing_keys:
        sample = sorted(missing_keys)[:5]
        raise EvaluationContractError(
            f"[predictions] Missing {len(missing_keys)} required (Env, Hybrid) prediction key(s); sample={sample}"
        )
    if extra_keys:
        sample = sorted(extra_keys)[:5]
        raise EvaluationContractError(
            f"[predictions] Unexpected {len(extra_keys)} extra (Env, Hybrid) prediction key(s); sample={sample}"
        )
    if len(pred_df) != len(target_df):
        raise EvaluationContractError(
            f"Prediction shape mismatch: len(pred_df)={len(pred_df)} vs len(target_df)={len(target_df)}."
        )

    keep_t_cols = ["Env", "Hybrid", target_col, *[c for c in extra_target_cols if c in target_df.columns]]
    t_work = target_df[keep_t_cols].copy()
    p_work = pred_df[["Env", "Hybrid", pred_col]].copy()
    t_work["Env"] = t_work["Env"].astype(str)
    t_work["Hybrid"] = t_work["Hybrid"].astype(str)
    p_work["Env"] = p_work["Env"].astype(str)
    p_work["Hybrid"] = p_work["Hybrid"].astype(str)

    # Validate numeric finiteness explicitly before merge
    try:
        p_vals = p_work[pred_col].to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise EvaluationContractError(f"[predictions] Non-numeric values in {pred_col!r}: {exc}") from exc
    if int(np.isnan(p_vals).sum()) > 0:
        raise EvaluationContractError(
            f"[predictions] Column {pred_col!r} contains {int(np.isnan(p_vals).sum())} missing/NaN value(s)."
        )
    if not bool(np.all(np.isfinite(p_vals))):
        raise EvaluationContractError(f"[predictions] Column {pred_col!r} contains nonfinite (+/-Inf) value(s).")
    p_work[pred_col] = p_vals

    try:
        t_vals = t_work[target_col].to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise EvaluationContractError(f"[targets] Non-numeric values in {target_col!r}: {exc}") from exc
    if not bool(np.all(np.isfinite(t_vals))):
        raise EvaluationContractError(
            f"[targets] Column {target_col!r} contains missing or nonfinite value(s)."
        )
    t_work[target_col] = t_vals

    aligned = t_work.merge(p_work, on=["Env", "Hybrid"], how="inner", validate="one_to_one")
    aligned = aligned.sort_values(["Env", "Hybrid"], kind="mergesort").reset_index(drop=True)
    return aligned


# ---------------------------------------------------------------------------
# Full evaluation engine
# ---------------------------------------------------------------------------


def _evaluate_aligned_subset(
    sub_df: pd.DataFrame,
    *,
    target_col: str,
    pred_col: str,
    include_spearman: bool,
) -> dict[str, Any]:
    if len(sub_df) == 0:
        return {
            "n_pairs": 0,
            "n_envs": 0,
            "n_defined_envs": 0,
            "n_undefined_envs": 0,
            "undefined_envs": [],
            "primary_valid": False,
            "primary_mean_r": None,
            "mean_r_defined_only": None,
            "mean_r_undefined_as_zero": None,
            "global_pearson_r": None,
            "rmse": None,
            "mae": None,
        }
    r_vals: list[float] = []
    zero_vals: list[float] = []
    undefined_envs: list[str] = []
    n_envs = 0
    for env, grp in sub_df.groupby("Env", sort=True):
        n_envs += 1
        r, status = pearson_r_safe(
            grp[target_col].to_numpy(dtype=np.float64),
            grp[pred_col].to_numpy(dtype=np.float64),
        )
        if status == "ok" and r is not None:
            r_vals.append(r)
            zero_vals.append(r)
        else:
            undefined_envs.append(str(env))
            zero_vals.append(0.0)

    yt = sub_df[target_col].to_numpy(dtype=np.float64)
    yp = sub_df[pred_col].to_numpy(dtype=np.float64)
    err = yp - yt
    gr, g_status = pearson_r_safe(yt, yp)
    n_undef = len(undefined_envs)
    mean_def = float(np.mean(r_vals)) if r_vals else None
    mean_zero = float(np.mean(zero_vals)) if zero_vals else None
    out: dict[str, Any] = {
        "n_pairs": int(len(sub_df)),
        "n_envs": n_envs,
        "n_defined_envs": len(r_vals),
        "n_undefined_envs": n_undef,
        "undefined_envs": undefined_envs,
        "primary_valid": n_undef == 0 and n_envs > 0,
        "primary_mean_r": mean_def if (n_undef == 0 and n_envs > 0) else None,
        "mean_r_defined_only": mean_def,
        "mean_r_undefined_as_zero": mean_zero,
        "global_pearson_r": gr,
        "global_r_status": g_status,
        "rmse": float(math.sqrt(float(np.mean(err * err)))),
        "mae": float(np.mean(np.abs(err))),
        "mean_bias": float(np.mean(err)),
    }
    if include_spearman:
        out["global_spearman_r"] = _spearman_r_safe(yt, yp)
    return out


def evaluate_predictions(
    pred_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    pred_col: str = "y_pred",
    target_col: str = "yield_mean",
    undefined_policy: Literal["strict_flag", "defined_only", "undefined_as_zero"] = "strict_flag",
    include_spearman: bool = True,
    hybrid_status_col: str | None = "hybrid_seen_status",
    metadata: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Evaluate predictions on equal-weight within-environment Pearson r plus diagnostics.

    NOTE: Global Pearson correlation, RMSE, MAE, mean bias, and Spearman r are strictly
    secondary diagnostics and MUST NOT be confused with the official Mean_r metric.
    """
    if undefined_policy not in ("strict_flag", "defined_only", "undefined_as_zero"):
        raise ValueError(
            f"undefined_policy must be 'strict_flag', 'defined_only', or 'undefined_as_zero', got {undefined_policy!r}"
        )

    extra_cols = (hybrid_status_col,) if (hybrid_status_col and hybrid_status_col in target_df.columns) else ()
    aligned = validate_and_align_predictions(
        pred_df,
        target_df,
        pred_col=pred_col,
        target_col=target_col,
        extra_target_cols=extra_cols,
    )

    records: list[dict[str, Any]] = []
    defined_rs: list[float] = []
    zero_filled_rs: list[float] = []
    undefined_envs: list[str] = []

    for env, grp in aligned.groupby("Env", sort=True):
        yt = grp[target_col].to_numpy(dtype=np.float64)
        yp = grp[pred_col].to_numpy(dtype=np.float64)
        err = yp - yt
        r_val, r_status = pearson_r_safe(yt, yp)
        sp_val = _spearman_r_safe(yt, yp) if include_spearman else None

        if r_status == "ok" and r_val is not None:
            defined_rs.append(r_val)
            zero_filled_rs.append(r_val)
        else:
            undefined_envs.append(str(env))
            zero_filled_rs.append(0.0)

        rec = EnvironmentMetricRecord(
            env=str(env),
            n_obs=int(len(grp)),
            pearson_r=r_val,
            r_status=r_status,
            spearman_r=sp_val,
            rmse=float(math.sqrt(float(np.mean(err * err)))),
            mae=float(np.mean(np.abs(err))),
            mean_bias=float(np.mean(err)),
            true_std=float(np.std(yt, ddof=0)),
            pred_std=float(np.std(yp, ddof=0)),
        )
        records.append(rec.to_dict())

    per_env_df = pd.DataFrame(records).sort_values("Env", kind="mergesort").reset_index(drop=True)
    n_total_envs = len(per_env_df)
    n_defined = len(defined_rs)
    n_undefined = len(undefined_envs)

    mean_r_def = float(np.mean(defined_rs)) if defined_rs else None
    mean_r_zero = float(np.mean(zero_filled_rs)) if zero_filled_rs else None

    if undefined_policy == "strict_flag":
        primary_valid = n_undefined == 0 and n_total_envs > 0
        primary_mean_r = mean_r_def if primary_valid else None
    elif undefined_policy == "defined_only":
        primary_valid = n_defined > 0
        primary_mean_r = mean_r_def
    else:
        primary_valid = n_total_envs > 0
        primary_mean_r = mean_r_zero

    yt_all = aligned[target_col].to_numpy(dtype=np.float64)
    yp_all = aligned[pred_col].to_numpy(dtype=np.float64)
    err_all = yp_all - yt_all
    global_r, global_status = pearson_r_safe(yt_all, yp_all)

    subset_summaries: dict[str, dict[str, Any]] = {}
    if hybrid_status_col and hybrid_status_col in aligned.columns:
        for grp_name, sub in aligned.groupby(hybrid_status_col, sort=True):
            subset_summaries[str(grp_name)] = _evaluate_aligned_subset(
                sub,
                target_col=target_col,
                pred_col=pred_col,
                include_spearman=include_spearman,
            )

    meta_out = dict(metadata or {})
    meta_out.setdefault("evaluation_target_column", target_col)
    meta_out.setdefault("primary_metric_definition", "equal_weight_mean_within_env_pearson_r")
    meta_out.setdefault("official_undefined_handling_resolved", False)

    return EvaluationResult(
        primary_mean_r=primary_mean_r,
        primary_valid=primary_valid,
        undefined_policy=undefined_policy,
        n_total_envs=n_total_envs,
        n_defined_envs=n_defined,
        n_undefined_envs=n_undefined,
        undefined_envs=tuple(undefined_envs),
        mean_r_defined_only=mean_r_def,
        mean_r_undefined_as_zero=mean_r_zero,
        global_pearson_r=global_r,
        global_r_status=global_status,
        rmse=float(math.sqrt(float(np.mean(err_all * err_all)))),
        mae=float(np.mean(np.abs(err_all))),
        mean_bias=float(np.mean(err_all)),
        n_total_pairs=int(len(aligned)),
        per_env_df=per_env_df,
        subset_summaries=subset_summaries,
        metadata=meta_out,
    )


def aggregate_fold_evaluations(fold_results: dict[str, EvaluationResult]) -> dict[str, Any]:
    """Summarize multi-fold results via BOTH equal-environment pooled Mean_r and fold-level stats.

    Explicitly flags unequal environment counts across folds so fold averages are never
    silently equated with equal-environment pooled Mean_r.
    """
    if not fold_results:
        raise ValueError("fold_results must contain at least one fold EvaluationResult.")

    fold_env_counts: dict[str, int] = {}
    fold_primary: dict[str, float | None] = {}
    all_env_rs: list[float] = []
    all_env_zero_rs: list[float] = []
    total_envs = 0
    total_undefined = 0

    for fold_id in sorted(fold_results.keys()):
        res = fold_results[fold_id]
        fold_env_counts[fold_id] = res.n_total_envs
        fold_primary[fold_id] = res.primary_mean_r
        total_envs += res.n_total_envs
        total_undefined += res.n_undefined_envs
        for _, row in res.per_env_df.iterrows():
            if row["r_status"] == "ok" and pd.notna(row["pearson_r"]):
                r = float(row["pearson_r"])
                all_env_rs.append(r)
                all_env_zero_rs.append(r)
            else:
                all_env_zero_rs.append(0.0)

    unique_env_counts = set(fold_env_counts.values())
    unequal_env_counts = len(unique_env_counts) > 1
    valid_fold_scores = [v for v in fold_primary.values() if v is not None]

    return {
        "n_folds": len(fold_results),
        "total_environments_pooled": total_envs,
        "total_undefined_environments": total_undefined,
        "fold_env_counts": fold_env_counts,
        "unequal_env_counts_across_folds": unequal_env_counts,
        "fold_primary_mean_r": fold_primary,
        "equal_env_pooled_valid": total_undefined == 0 and total_envs > 0,
        "equal_env_pooled_mean_r": (
            float(np.mean(all_env_rs)) if (total_undefined == 0 and all_env_rs) else None
        ),
        "diagnostic_pooled_mean_r_defined_only": float(np.mean(all_env_rs)) if all_env_rs else None,
        "diagnostic_pooled_mean_r_undefined_as_zero": (
            float(np.mean(all_env_zero_rs)) if all_env_zero_rs else None
        ),
        "unweighted_fold_average_mean_r": (
            float(np.mean(valid_fold_scores)) if len(valid_fold_scores) == len(fold_results) else None
        ),
        "unweighted_fold_std_mean_r": (
            float(np.std(valid_fold_scores, ddof=1)) if len(valid_fold_scores) >= 2 else None
        ),
        "warning_note": (
            "Environment counts differ across folds; prefer equal_env_pooled_mean_r over "
            "unweighted_fold_average_mean_r for competition-aligned weighting."
            if unequal_env_counts
            else None
        ),
    }
