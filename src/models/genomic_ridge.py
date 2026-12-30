"""Phase 6.2A additive genomic Ridge Regression (M1) with hybrid-level aggregation.

Objective convention (``sklearn.linear_model.Ridge(fit_intercept=True, solver='svd')``):
    min_{beta_0, beta}  sum_{h=1}^{H} W_h (y_bar_h - beta_0 - x_h^T beta)^2
                        + alpha * ||beta||_2^2

Mathematical equivalence (genomic-only models ONLY — NOT valid when row-specific or
environmental features vary across environments for the same hybrid!):
    sum_{(e,h)} w_{eh} (y_{eh} - beta_0 - x_h^T beta)^2 + alpha ||beta||_2^2
    == sum_{h} W_h (y_bar_h - beta_0 - x_h^T beta)^2 + alpha ||beta||_2^2 + C
where W_h = sum_e w_{eh}, y_bar_h = (sum_e w_{eh} y_{eh}) / W_h, and C is constant
with respect to (beta_0, beta).

Note on ``alpha`` scaling: sklearn minimizes unnormalized weighted SSE + ``alpha * ||beta||_2^2``,
so effective regularization strength depends directly on ``sum_h W_h`` (which differs between
``equal_pair`` weighting, where ``sum W_h = N_pairs``, and ``equal_hybrid`` weighting, where
``sum W_h = N_hybrids``) and on the target variance scale (raw vs. centered vs. z-scored).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.data.genotypes import GenomicPreprocessor, VCFMarkerMetadata
from src.data.loaders import Genotype2kData
from src.data.phenotypes import transform_within_environment_targets
from src.evaluation.metrics import aggregate_fold_evaluations, evaluate_predictions
from src.evaluation.validation import (
    RollingFoldBundle,
    build_rolling_outer_folds,
    format_model_predictions,
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
VALID_TARGET_MODES = ("raw", "env_centered", "env_standardized")
VALID_WEIGHTING_MODES = ("equal_pair", "equal_hybrid")


@dataclass
class TrainingTargetBundle:
    """Training-only transformed pair table plus training-only raw-scale calibration stats."""

    target_mode: str
    pair_df: pd.DataFrame
    target_col: str
    raw_intercept_train: float
    raw_scale_train: float
    scale_status: str
    n_input_pairs: int
    n_retained_pairs: int
    n_dropped_invalid_standardized_pairs: int
    env_transform_diagnostics: dict[str, Any]


def prepare_training_target_bundle(
    train_env_hybrid_df: pd.DataFrame,
    *,
    target_mode: Literal["raw", "env_centered", "env_standardized"] = "raw",
    env_col: str = "Env",
    hybrid_col: str = "Hybrid",
    raw_target_col: str = "yield_mean",
) -> TrainingTargetBundle:
    """Transform training-fold (Env, Hybrid) target strictly using training-only stats.

    Raw-scale calibration stats (``raw_intercept_train``, ``raw_scale_train``) are computed
    exclusively from the training fold so held-out environment means/SDs are never used.
    """
    if target_mode not in VALID_TARGET_MODES:
        raise ValueError(f"target_mode must be one of {VALID_TARGET_MODES}, got {target_mode!r}")

    work = train_env_hybrid_df[[env_col, hybrid_col, raw_target_col]].copy()
    work[env_col] = work[env_col].astype(str)
    work[hybrid_col] = work[hybrid_col].astype(str)
    y_raw = work[raw_target_col].to_numpy(dtype=np.float64, na_value=np.nan)
    valid_raw = np.isfinite(y_raw)
    if not bool(np.any(valid_raw)):
        raise ValueError("Training table contains zero finite raw target values.")
    work = work.loc[valid_raw].reset_index(drop=True)
    n_input = len(work)

    raw_intercept = float(np.mean(work[raw_target_col].to_numpy(dtype=np.float64)))

    if target_mode == "raw":
        work["model_target"] = work[raw_target_col].to_numpy(dtype=np.float64)
        return TrainingTargetBundle(
            target_mode="raw",
            pair_df=work,
            target_col="model_target",
            raw_intercept_train=raw_intercept,
            raw_scale_train=1.0,
            scale_status="calibrated_raw_yield_scale",
            n_input_pairs=n_input,
            n_retained_pairs=n_input,
            n_dropped_invalid_standardized_pairs=0,
            env_transform_diagnostics={"mode": "raw"},
        )

    tx = transform_within_environment_targets(
        work,
        env_col=env_col,
        target_col=raw_target_col,
        granularity_basis="pair",
    )
    tdf = tx.transformed_df
    if target_mode == "env_centered":
        tdf["model_target"] = tdf["yield_env_centered"].to_numpy(dtype=np.float64)
        scale_val = 1.0
        scale_status = "relative_centered_plus_train_intercept"
    else:
        tdf["model_target"] = tdf["yield_env_standardized"].to_numpy(dtype=np.float64)
        valid_stds = tx.env_params_df.loc[
            tx.env_params_df["standardization_valid"], "env_std"
        ].to_numpy(dtype=np.float64)
        # Training-only median within-environment SD for raw-scale diagnostic mapping
        scale_val = float(np.median(valid_stds)) if len(valid_stds) > 0 else 1.0
        scale_status = "relative_zscore_plus_train_median_env_std_and_intercept"

    keep = np.isfinite(tdf["model_target"].to_numpy(dtype=np.float64, na_value=np.nan))
    dropped = int(np.sum(~keep))
    kept_df = tdf.loc[keep, [env_col, hybrid_col, raw_target_col, "model_target"]].reset_index(drop=True)
    if len(kept_df) == 0:
        raise ValueError(f"Zero finite targets remaining after target_mode={target_mode!r}.")

    return TrainingTargetBundle(
        target_mode=target_mode,
        pair_df=kept_df,
        target_col="model_target",
        raw_intercept_train=raw_intercept,
        raw_scale_train=scale_val,
        scale_status=scale_status,
        n_input_pairs=n_input,
        n_retained_pairs=len(kept_df),
        n_dropped_invalid_standardized_pairs=dropped,
        env_transform_diagnostics=tx.diagnostics,
    )


def aggregate_training_targets_by_hybrid(
    train_df: pd.DataFrame,
    *,
    hybrid_col: str = "Hybrid",
    target_col: str = "model_target",
    weighting_mode: Literal["equal_pair", "equal_hybrid"] = "equal_pair",
    pair_weight_col: str | None = None,
) -> pd.DataFrame:
    """Aggregate weighted training observations to one row per unique hybrid.

    Valid ONLY when all rows for a given hybrid share identical genomic features.
      - ``equal_pair``: each pair has weight ``w_eh = 1.0`` (or ``pair_weight_col``),
        giving total weight ``W_h = sum_e w_eh`` and weighted mean ``y_bar_h``.
      - ``equal_hybrid``: each unique hybrid receives total weight ``W_h = 1.0``
        (with ``y_bar_h`` computed as the weighted mean across its training observations).
    """
    if weighting_mode not in VALID_WEIGHTING_MODES:
        raise ValueError(
            f"weighting_mode must be one of {VALID_WEIGHTING_MODES}, got {weighting_mode!r}"
        )
    if hybrid_col not in train_df.columns or target_col not in train_df.columns:
        raise KeyError(f"train_df must contain {hybrid_col!r} and {target_col!r}.")

    y = train_df[target_col].to_numpy(dtype=np.float64, na_value=np.nan)
    if not bool(np.all(np.isfinite(y))):
        raise ValueError(f"Column {target_col!r} contains nonfinite values before hybrid aggregation.")
    if pair_weight_col is not None:
        w = train_df[pair_weight_col].to_numpy(dtype=np.float64, na_value=np.nan)
        if not bool(np.all(np.isfinite(w))) or bool(np.any(w < 0.0)):
            raise ValueError(f"pair_weight_col {pair_weight_col!r} must be finite and non-negative.")
    else:
        w = np.ones(len(train_df), dtype=np.float64)

    work = pd.DataFrame(
        {
            hybrid_col: train_df[hybrid_col].astype(str).to_numpy(),
            "_wy": w * y,
            "_w": w,
        }
    )
    agg = (
        work.groupby(hybrid_col, sort=True, as_index=False)
        .agg(
            total_pair_weight=("_w", "sum"),
            weighted_target_sum=("_wy", "sum"),
            n_train_obs=("_w", "size"),
        )
        .sort_values(hybrid_col, kind="mergesort")
        .reset_index(drop=True)
    )
    agg = agg.loc[agg["total_pair_weight"] > 0.0].reset_index(drop=True)
    agg["target_weighted_mean"] = agg["weighted_target_sum"] / agg["total_pair_weight"]
    if weighting_mode == "equal_pair":
        agg["sample_weight"] = agg["total_pair_weight"].astype(np.float64)
    else:
        agg["sample_weight"] = np.ones(len(agg), dtype=np.float64)
    return agg[[hybrid_col, "target_weighted_mean", "sample_weight", "n_train_obs", "total_pair_weight"]]


class GenomicRidgeModel:
    """M1: Additive genomic Ridge Regression reusing Phase 4.3 ``GenomicPreprocessor``.

    - Fits exclusively on deduplicated training hybrids with genotype records (using
      exact hybrid-level weighted aggregation for efficiency).
    - Keeps genotype-missing training hybrids' historical means on the model's target
      scale for missing-genotype validation fallback (never drops validation rows!).
    - Applies frozen training-fitted marker selection, allele frequencies, ``2p`` mean
      imputation, and centering to validation/testing hybrids.
    - Uses deterministic ``sklearn.linear_model.Ridge(fit_intercept=True, solver='svd')``.
    """

    model_id: str = "M1_genomic_ridge_2k_biallelic"

    def __init__(
        self,
        *,
        alpha: float,
        target_mode: Literal["raw", "env_centered", "env_standardized"] = "raw",
        weighting_mode: Literal["equal_pair", "equal_hybrid"] = "equal_pair",
        biallelic_only: bool = True,
        exclude_monomorphic: bool = True,
        exclude_all_missing: bool = True,
        max_marker_missing_rate: float | None = None,
        min_maf: float | None = None,
        config_id: str | None = None,
    ) -> None:
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"alpha must be strictly positive and finite, got {alpha!r}")
        if target_mode not in VALID_TARGET_MODES:
            raise ValueError(f"target_mode must be one of {VALID_TARGET_MODES}, got {target_mode!r}")
        if weighting_mode not in VALID_WEIGHTING_MODES:
            raise ValueError(
                f"weighting_mode must be one of {VALID_WEIGHTING_MODES}, got {weighting_mode!r}"
            )

        self.alpha = float(alpha)
        self.target_mode = target_mode
        self.weighting_mode = weighting_mode
        self.biallelic_only = biallelic_only
        self.exclude_monomorphic = exclude_monomorphic
        self.exclude_all_missing = exclude_all_missing
        self.max_marker_missing_rate = max_marker_missing_rate
        self.min_maf = min_maf
        self.config_id = config_id or f"tgt={target_mode}|w={weighting_mode}|alpha={alpha:g}"

        self.preprocessor_: GenomicPreprocessor | None = None
        self.ridge_: Ridge | None = None
        self.target_bundle_: TrainingTargetBundle | None = None
        self.hist_hybrid_means_model_scale_: dict[str, float] = {}
        self.train_pop_mean_model_scale_: float = 0.0
        self.fit_seconds_: float = 0.0
        self.n_fit_hybrids_: int = 0
        self.n_fit_markers_: int = 0
        self.sum_sample_weights_: float = 0.0
        self.n_train_hybrids_missing_geno_: int = 0

    def _to_raw_scale(self, model_scale_preds: np.ndarray) -> np.ndarray:
        assert self.target_bundle_ is not None
        tb = self.target_bundle_
        if self.target_mode == "raw":
            return model_scale_preds
        if self.target_mode == "env_centered":
            return model_scale_preds + tb.raw_intercept_train
        return model_scale_preds * tb.raw_scale_train + tb.raw_intercept_train

    def fit(
        self,
        train_env_hybrid_df: pd.DataFrame,
        geno_data: Genotype2kData,
        *,
        vcf_metadata: VCFMarkerMetadata | None = None,
        env_col: str = "Env",
        hybrid_col: str = "Hybrid",
        raw_target_col: str = "yield_mean",
        pair_weight_col: str | None = None,
        precomputed_preprocessor: GenomicPreprocessor | None = None,
        precomputed_x_train: tuple[tuple[str, ...], np.ndarray] | None = None,
    ) -> GenomicRidgeModel:
        """Fit preprocessing (unless fold-precomputed) and weighted hybrid-level Ridge."""
        t0 = time.perf_counter()
        tb = prepare_training_target_bundle(
            train_env_hybrid_df,
            target_mode=self.target_mode,
            env_col=env_col,
            hybrid_col=hybrid_col,
            raw_target_col=raw_target_col,
        )
        self.target_bundle_ = tb

        agg = aggregate_training_targets_by_hybrid(
            tb.pair_df,
            hybrid_col=hybrid_col,
            target_col=tb.target_col,
            weighting_mode=self.weighting_mode,
            pair_weight_col=pair_weight_col,
        )

        # Store historical means on model target scale for missing-genotype fallback
        self.hist_hybrid_means_model_scale_ = {
            str(h): float(y)
            for h, y in zip(agg[hybrid_col].tolist(), agg["target_weighted_mean"].tolist())
        }
        w_all = agg["sample_weight"].to_numpy(dtype=np.float64)
        y_all = agg["target_weighted_mean"].to_numpy(dtype=np.float64)
        self.train_pop_mean_model_scale_ = float(np.sum(w_all * y_all) / np.sum(w_all))

        geno_id_set = set(str(h) for h in geno_data.hybrid_ids)
        has_g_mask = agg[hybrid_col].astype(str).isin(geno_id_set).to_numpy()
        agg_g = agg.loc[has_g_mask].reset_index(drop=True)
        self.n_train_hybrids_missing_geno_ = int(np.sum(~has_g_mask))
        if len(agg_g) < 2:
            raise ValueError("Need at least 2 genotyped training hybrids to fit GenomicRidgeModel.")

        fit_ids = agg_g[hybrid_col].astype(str).tolist()
        if precomputed_preprocessor is not None and precomputed_x_train is not None:
            pp = precomputed_preprocessor
            pre_ids, pre_x = precomputed_x_train
            if list(pre_ids) != fit_ids:
                id_map = {h: idx for idx, h in enumerate(pre_ids)}
                x_tr = pre_x[[id_map[h] for h in fit_ids]]
            else:
                x_tr = pre_x
        else:
            pp = GenomicPreprocessor(
                biallelic_only_additive=self.biallelic_only,
                exclude_monomorphic=self.exclude_monomorphic,
                exclude_all_missing=self.exclude_all_missing,
                max_marker_missing_rate=self.max_marker_missing_rate,
                min_maf=self.min_maf,
                encoding_mode="centered",
            ).fit(geno_data, fit_ids, vcf_metadata=vcf_metadata)
            _, x_tr = pp.transform_additive(
                geno_data, fit_ids, encoding_mode="centered", dtype=np.float64
            )

        y_tr = agg_g["target_weighted_mean"].to_numpy(dtype=np.float64)
        w_tr = agg_g["sample_weight"].to_numpy(dtype=np.float64)

        ridge = Ridge(alpha=self.alpha, fit_intercept=True, solver="svd")
        ridge.fit(x_tr, y_tr, sample_weight=w_tr)

        self.preprocessor_ = pp
        self.ridge_ = ridge
        self.n_fit_hybrids_ = int(len(fit_ids))
        self.n_fit_markers_ = int(x_tr.shape[1])
        self.sum_sample_weights_ = float(np.sum(w_tr))
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def predict(
        self,
        val_features_df: pd.DataFrame,
        geno_data: Genotype2kData,
        *,
        fold_id: str,
        env_col: str = "Env",
        hybrid_col: str = "Hybrid",
        map_to_raw_scale: bool = True,
    ) -> pd.DataFrame:
        """Predict every evaluation pair, preserving missing-genotype rows via explicit fallbacks."""
        if self.preprocessor_ is None or self.ridge_ is None or self.target_bundle_ is None:
            raise RuntimeError("GenomicRidgeModel must be fitted before predict().")

        envs = val_features_df[env_col].astype(str).tolist()
        hybs = val_features_df[hybrid_col].astype(str).tolist()
        unique_val_hybs = sorted(set(hybs))

        geno_id_set = set(str(h) for h in geno_data.hybrid_ids)
        with_geno = [h for h in unique_val_hybs if h in geno_id_set]

        pred_map_model: dict[str, float] = {}
        if with_geno:
            kept_ids, x_va = self.preprocessor_.transform_additive(
                geno_data,
                with_geno,
                encoding_mode="centered",
                dtype=np.float64,
                require_all_present=True,
            )
            y_va_hat = self.ridge_.predict(x_va)
            for h, val in zip(kept_ids, y_va_hat.tolist()):
                pred_map_model[h] = float(val)

        model_preds = np.empty(len(hybs), dtype=np.float64)
        fb: list[str] = []
        for idx, h in enumerate(hybs):
            if h in pred_map_model:
                model_preds[idx] = pred_map_model[h]
                fb.append("none")
            elif h in self.hist_hybrid_means_model_scale_:
                model_preds[idx] = self.hist_hybrid_means_model_scale_[h]
                fb.append("missing_genotype_hist_hybrid_mean")
            else:
                model_preds[idx] = self.train_pop_mean_model_scale_
                fb.append("missing_genotype_train_pop_mean")

        final_preds = self._to_raw_scale(model_preds) if map_to_raw_scale else model_preds
        if not bool(np.all(np.isfinite(final_preds))):
            raise RuntimeError("GenomicRidgeModel generated nonfinite predictions.")

        return format_model_predictions(
            fold_id=fold_id,
            model_id=self.model_id,
            config_id=self.config_id,
            env_ids=envs,
            hybrid_ids=hybs,
            y_pred=final_preds,
            fallback_status=fb,
        )

    def metadata(self) -> dict[str, Any]:
        assert self.ridge_ is not None and self.target_bundle_ is not None
        assert self.preprocessor_ is not None
        coef = np.asarray(self.ridge_.coef_, dtype=np.float64)
        return {
            "model_id": self.model_id,
            "config_id": self.config_id,
            "alpha": self.alpha,
            "solver": "sklearn.linear_model.Ridge(solver='svd', fit_intercept=True)",
            "objective": "sum_h W_h (y_bar_h - beta_0 - x_h^T beta)^2 + alpha * ||beta||_2^2",
            "target_mode": self.target_mode,
            "weighting_mode": self.weighting_mode,
            "biallelic_only": self.biallelic_only,
            "scale_status": self.target_bundle_.scale_status,
            "raw_intercept_train": self.target_bundle_.raw_intercept_train,
            "raw_scale_train": self.target_bundle_.raw_scale_train,
            "n_dropped_invalid_standardized_pairs": self.target_bundle_.n_dropped_invalid_standardized_pairs,
            "n_fit_hybrids": self.n_fit_hybrids_,
            "n_train_hybrids_missing_geno": self.n_train_hybrids_missing_geno_,
            "n_fit_markers": self.n_fit_markers_,
            "excluded_marker_counts": self.preprocessor_.state.excluded_marker_counts,
            "sum_sample_weights": self.sum_sample_weights_,
            "ridge_intercept": float(self.ridge_.intercept_),
            "coef_l2_norm": float(np.linalg.norm(coef)),
            "coef_max_abs": float(np.max(np.abs(coef))) if coef.size else 0.0,
            "fit_seconds": round(self.fit_seconds_, 4),
            "solver_status": "exact_svd_converged" if bool(np.all(np.isfinite(coef))) else "nonfinite_coef",
        }


def select_ridge_alpha_nested(
    outer_fold: RollingFoldBundle,
    geno_data: Genotype2kData,
    *,
    vcf_metadata: VCFMarkerMetadata | None = None,
    target_mode: Literal["raw", "env_centered", "env_standardized"] = "raw",
    weighting_mode: Literal["equal_pair", "equal_hybrid"] = "equal_pair",
    alpha_grid: Iterable[float] = DEFAULT_ALPHA_GRID,
    biallelic_only: bool = True,
) -> dict[str, Any]:
    """Select Ridge ``alpha`` strictly via training-only nested inner rolling splits.

    Never reads ``outer_fold.val_eval_targets_df``!
    """
    alphas = sorted(float(a) for a in alpha_grid)
    if not alphas:
        raise ValueError("alpha_grid must be non-empty.")

    inner_specs = outer_fold.inner_splits
    if not inner_specs:
        raise ValueError(f"Outer fold {outer_fold.spec.fold_id!r} has no inner_splits configured.")

    inner_val_years = tuple(int(sp["inner_val_year"]) for sp in inner_specs)
    # Build inner rolling folds strictly from outer_fold.train_plots_df ONLY!
    inner_bundles = build_rolling_outer_folds(
        outer_fold.train_plots_df,
        geno_data,
        outer_years=inner_val_years,
        confirmation_year=None,
        inner_min_train_years=1,
        inner_n_val_years=0,
    )

    # Precompute fold-local exact weighted economy SVD once per inner fold:
    #   diag(sqrt(W)) (X_tr - x_bar_w) = U diag(s) V^T
    # Then for every alpha > 0:
    #   y_hat_val(alpha) = y_bar_w + ((X_val - x_bar_w) @ V) @ ((s / (s^2 + alpha)) * (U^T y_tilde))
    # Mathematically identical to sklearn.linear_model.Ridge(alpha, fit_intercept=True, solver='svd')
    # while eliminating repeated SVDs and releasing U, V, X_tr immediately!
    inner_svd_cache: list[dict[str, Any]] = []
    for ib in inner_bundles:
        tb = prepare_training_target_bundle(ib.train_env_hybrid_df, target_mode=target_mode)
        agg = aggregate_training_targets_by_hybrid(
            tb.pair_df, target_col=tb.target_col, weighting_mode=weighting_mode
        )
        hist_means = {
            str(h): float(y)
            for h, y in zip(agg["Hybrid"].tolist(), agg["target_weighted_mean"].tolist())
        }
        w_all = agg["sample_weight"].to_numpy(dtype=np.float64)
        y_all = agg["target_weighted_mean"].to_numpy(dtype=np.float64)
        pop_mean = float(np.sum(w_all * y_all) / np.sum(w_all))

        g_set = set(str(h) for h in geno_data.hybrid_ids)
        agg_g = agg.loc[agg["Hybrid"].astype(str).isin(g_set)].reset_index(drop=True)
        fit_ids = agg_g["Hybrid"].astype(str).tolist()
        y_tr = agg_g["target_weighted_mean"].to_numpy(dtype=np.float64)
        w_tr = agg_g["sample_weight"].to_numpy(dtype=np.float64)

        pp = GenomicPreprocessor(
            biallelic_only_additive=biallelic_only,
            exclude_monomorphic=True,
            exclude_all_missing=True,
            encoding_mode="centered",
        ).fit(geno_data, fit_ids, vcf_metadata=vcf_metadata)
        _, x_tr = pp.transform_additive(
            geno_data, fit_ids, encoding_mode="centered", dtype=np.float64
        )

        w_sum = float(np.sum(w_tr))
        x_bar_w = np.sum(x_tr * w_tr[:, None], axis=0) / w_sum
        y_bar_w = float(np.sum(w_tr * y_tr) / w_sum)
        sqrt_w = np.sqrt(w_tr)
        x_tilde = (x_tr - x_bar_w[None, :]) * sqrt_w[:, None]
        y_tilde = (y_tr - y_bar_w) * sqrt_w
        del x_tr

        u_mat, s_vals, vt_mat = np.linalg.svd(x_tilde, full_matrices=False)
        del x_tilde
        u_t_y = u_mat.T @ y_tilde
        del u_mat

        va_envs = ib.val_features_df["Env"].astype(str).tolist()
        va_hybs = ib.val_features_df["Hybrid"].astype(str).tolist()
        unique_va_hybs = sorted(set(va_hybs))
        va_with_geno = [h for h in unique_va_hybs if h in g_set]
        if va_with_geno:
            kept_va_ids, x_va = pp.transform_additive(
                geno_data, va_with_geno, encoding_mode="centered", dtype=np.float64, require_all_present=True
            )
            proj_va = (x_va - x_bar_w[None, :]) @ vt_mat.T
            del x_va
            va_id_to_pos = {h: idx for idx, h in enumerate(kept_va_ids)}
        else:
            proj_va = np.empty((0, len(s_vals)), dtype=np.float64)
            va_id_to_pos = {}
        del vt_mat

        va_row_geno_pos = [va_id_to_pos.get(h, -1) for h in va_hybs]
        fallback_vals = np.array(
            [hist_means.get(h, pop_mean) for h in va_hybs], dtype=np.float64
        )
        fb_status = [
            "none"
            if h in va_id_to_pos
            else ("missing_genotype_hist_hybrid_mean" if h in hist_means else "missing_genotype_train_pop_mean")
            for h in va_hybs
        ]
        inner_svd_cache.append(
            {
                "fold_id": ib.spec.fold_id,
                "val_eval_targets_df": ib.val_eval_targets_df,
                "va_envs": va_envs,
                "va_hybs": va_hybs,
                "s_vals": s_vals,
                "s2": s_vals * s_vals,
                "u_t_y": u_t_y,
                "y_bar_w": y_bar_w,
                "proj_va": proj_va,
                "va_row_geno_pos": np.asarray(va_row_geno_pos, dtype=np.int64),
                "fallback_vals": fallback_vals,
                "fb_status": fb_status,
                "target_mode": target_mode,
                "raw_intercept_train": tb.raw_intercept_train,
                "raw_scale_train": tb.raw_scale_train,
            }
        )

    grid_records: list[dict[str, Any]] = []
    best_alpha: float | None = None
    best_score = -math.inf

    for alpha in alphas:
        fold_evals = {}
        t0 = time.perf_counter()
        for entry in inner_svd_cache:
            filt = (entry["s_vals"] / (entry["s2"] + alpha)) * entry["u_t_y"]
            g_preds = entry["y_bar_w"] + (entry["proj_va"] @ filt)
            pos = entry["va_row_geno_pos"]
            model_preds = entry["fallback_vals"].copy()
            has_g = pos >= 0
            if bool(np.any(has_g)):
                model_preds[has_g] = g_preds[pos[has_g]]
            if entry["target_mode"] == "raw":
                final_preds = model_preds
            elif entry["target_mode"] == "env_centered":
                final_preds = model_preds + entry["raw_intercept_train"]
            else:
                final_preds = model_preds * entry["raw_scale_train"] + entry["raw_intercept_train"]

            preds = format_model_predictions(
                fold_id=entry["fold_id"],
                model_id="M1_genomic_ridge_2k_biallelic",
                config_id=f"inner_svd|alpha={alpha:g}",
                env_ids=entry["va_envs"],
                hybrid_ids=entry["va_hybs"],
                y_pred=final_preds,
                fallback_status=entry["fb_status"],
            )
            ev = evaluate_predictions(
                preds,
                entry["val_eval_targets_df"],
                target_col="yield_mean",
                undefined_policy="strict_flag",
                include_spearman=False,
            )
            fold_evals[entry["fold_id"]] = ev

        elapsed = time.perf_counter() - t0
        agg_ev = aggregate_fold_evaluations(fold_evals)
        score = agg_ev["equal_env_pooled_mean_r"]
        grid_records.append(
            {
                "alpha": alpha,
                "equal_env_pooled_valid": agg_ev["equal_env_pooled_valid"],
                "equal_env_pooled_mean_r": score,
                "diagnostic_pooled_mean_r_defined_only": agg_ev["diagnostic_pooled_mean_r_defined_only"],
                "diagnostic_pooled_mean_r_undefined_as_zero": agg_ev["diagnostic_pooled_mean_r_undefined_as_zero"],
                "total_environments_pooled": agg_ev["total_environments_pooled"],
                "total_undefined_environments": agg_ev["total_undefined_environments"],
                "fold_primary_mean_r": agg_ev["fold_primary_mean_r"],
                "elapsed_seconds": round(elapsed, 4),
            }
        )
        if score is not None and score > best_score:
            best_score = float(score)
            best_alpha = alpha

    if best_alpha is None:
        raise RuntimeError(
            f"No valid alpha yielded a strictly defined inner pooled Mean_r for "
            f"{outer_fold.spec.fold_id} ({target_mode}, {weighting_mode})."
        )

    best_at_boundary = best_alpha == alphas[0] or best_alpha == alphas[-1]
    return {
        "outer_fold_id": outer_fold.spec.fold_id,
        "target_mode": target_mode,
        "weighting_mode": weighting_mode,
        "inner_val_years": list(inner_val_years),
        "alpha_grid": alphas,
        "selected_alpha": best_alpha,
        "selected_inner_pooled_mean_r": best_score,
        "selected_at_grid_boundary": best_at_boundary,
        "grid_results": grid_records,
    }
