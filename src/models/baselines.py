"""Phase 6.1 historical training-only reference baselines (M0A and M0B).

Both models:
  - Operate strictly on training-fold (Env, Hybrid) finite observed mean yields.
  - Never access held-out environment means, validation yields, or test statistics.
  - Return standardized prediction tables via ``format_model_predictions`` covering
    every evaluation key with explicit ``fallback_status`` flags.
  - Preserve exact case-sensitive hybrid identifiers (never merge reciprocal crosses).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.validation import format_model_predictions


class HistoricalRawHybridMeanModel:
    """M0A: Equal-weighted historical raw hybrid mean baseline.

    For hybrid ``h`` observed in training environments ``E_h``:
        y_hat(e, h) = (1 / |E_h|) * sum_{t in E_h} y_{t, h}
    For unseen hybrids:
        y_hat(e, h) = mu_train = mean_{(t, j) in train} y_{t, j}
    """

    model_id: str = "M0A_hist_raw_hybrid_mean"

    def __init__(self, *, config_id: str = "equal_env_hybrid_pair") -> None:
        self.config_id = config_id
        self.hybrid_means_: dict[str, float] | None = None
        self.population_mean_: float | None = None
        self.n_train_pairs_: int = 0
        self.n_train_hybrids_: int = 0

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        hybrid_col: str = "Hybrid",
        target_col: str = "yield_mean",
    ) -> HistoricalRawHybridMeanModel:
        if hybrid_col not in train_df.columns or target_col not in train_df.columns:
            raise KeyError(f"train_df must contain columns {hybrid_col!r} and {target_col!r}.")
        y = train_df[target_col].to_numpy(dtype=np.float64, na_value=np.nan)
        valid = np.isfinite(y)
        if not bool(np.any(valid)):
            raise ValueError("train_df contains zero finite target values.")

        work = pd.DataFrame(
            {
                hybrid_col: train_df.loc[valid, hybrid_col].astype(str).to_numpy(),
                target_col: y[valid],
            }
        )
        self.population_mean_ = float(np.mean(work[target_col].to_numpy(dtype=np.float64)))
        grp = work.groupby(hybrid_col, sort=True)[target_col].mean()
        self.hybrid_means_ = {str(k): float(v) for k, v in grp.items()}
        self.n_train_pairs_ = int(len(work))
        self.n_train_hybrids_ = len(self.hybrid_means_)
        return self

    def predict(
        self,
        val_features_df: pd.DataFrame,
        *,
        fold_id: str,
        env_col: str = "Env",
        hybrid_col: str = "Hybrid",
    ) -> pd.DataFrame:
        if self.hybrid_means_ is None or self.population_mean_ is None:
            raise RuntimeError("HistoricalRawHybridMeanModel must be fitted before predict().")
        envs = val_features_df[env_col].astype(str).tolist()
        hybs = val_features_df[hybrid_col].astype(str).tolist()
        preds: list[float] = []
        fb: list[str] = []
        for h in hybs:
            if h in self.hybrid_means_:
                preds.append(self.hybrid_means_[h])
                fb.append("none")
            else:
                preds.append(self.population_mean_)
                fb.append("unseen_hybrid_population_mean")
        return format_model_predictions(
            fold_id=fold_id,
            model_id=self.model_id,
            config_id=self.config_id,
            env_ids=envs,
            hybrid_ids=hybs,
            y_pred=preds,
            fallback_status=fb,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "config_id": self.config_id,
            "population_mean_train": self.population_mean_,
            "n_train_pairs": self.n_train_pairs_,
            "n_train_hybrids": self.n_train_hybrids_,
            "scale_status": "calibrated_raw_yield_scale_train_only",
        }


class HistoricalCenteredHybridMeanModel:
    """M0B: Historical environment-centered hybrid mean baseline.

    For each training environment ``t``:
        y_tilde_{t, h} = y_{t, h} - mu_t^{train}
    where ``mu_t^{train}`` is the pair-level mean yield in training environment ``t``.

    Per-hybrid genetic effect estimate:
        g_hat(h) = (1 / |E_h|) * sum_{t in E_h} y_tilde_{t, h}
    Unseen-hybrid fallback:
        g_hat(h) = 0.0
    Raw-scale diagnostic prediction (using ONLY a training-only intercept ``mu_train``;
    never held-out environment means!):
        y_hat(e, h) = mu_train + g_hat(h)

    Note: Adding the constant ``mu_train`` leaves within-environment Pearson ``Mean_r``
    identically unchanged while placing predictions on the raw yield scale for RMSE/MAE.
    """

    model_id: str = "M0B_hist_env_centered_hybrid_mean"

    def __init__(self, *, config_id: str = "pair_centered_train_intercept") -> None:
        self.config_id = config_id
        self.hybrid_effects_: dict[str, float] | None = None
        self.train_intercept_: float | None = None
        self.n_train_envs_: int = 0
        self.n_train_pairs_: int = 0
        self.n_train_hybrids_: int = 0

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        env_col: str = "Env",
        hybrid_col: str = "Hybrid",
        target_col: str = "yield_mean",
    ) -> HistoricalCenteredHybridMeanModel:
        for col in (env_col, hybrid_col, target_col):
            if col not in train_df.columns:
                raise KeyError(f"train_df must contain column {col!r}.")
        y = train_df[target_col].to_numpy(dtype=np.float64, na_value=np.nan)
        valid = np.isfinite(y)
        if not bool(np.any(valid)):
            raise ValueError("train_df contains zero finite target values.")

        work = pd.DataFrame(
            {
                env_col: train_df.loc[valid, env_col].astype(str).to_numpy(),
                hybrid_col: train_df.loc[valid, hybrid_col].astype(str).to_numpy(),
                target_col: y[valid],
            }
        )
        # Training-only global intercept (pair-level mean yield)
        self.train_intercept_ = float(np.mean(work[target_col].to_numpy(dtype=np.float64)))
        env_means = work.groupby(env_col, sort=True)[target_col].transform("mean")
        work["y_centered"] = work[target_col] - env_means

        grp = work.groupby(hybrid_col, sort=True)["y_centered"].mean()
        self.hybrid_effects_ = {str(k): float(v) for k, v in grp.items()}
        self.n_train_envs_ = int(work[env_col].nunique())
        self.n_train_pairs_ = int(len(work))
        self.n_train_hybrids_ = len(self.hybrid_effects_)
        return self

    def predict(
        self,
        val_features_df: pd.DataFrame,
        *,
        fold_id: str,
        env_col: str = "Env",
        hybrid_col: str = "Hybrid",
        include_train_intercept: bool = True,
    ) -> pd.DataFrame:
        if self.hybrid_effects_ is None or self.train_intercept_ is None:
            raise RuntimeError("HistoricalCenteredHybridMeanModel must be fitted before predict().")
        envs = val_features_df[env_col].astype(str).tolist()
        hybs = val_features_df[hybrid_col].astype(str).tolist()
        intercept = self.train_intercept_ if include_train_intercept else 0.0
        preds: list[float] = []
        fb: list[str] = []
        for h in hybs:
            if h in self.hybrid_effects_:
                preds.append(intercept + self.hybrid_effects_[h])
                fb.append("none")
            else:
                preds.append(intercept + 0.0)
                fb.append("unseen_hybrid_zero_effect")
        return format_model_predictions(
            fold_id=fold_id,
            model_id=self.model_id,
            config_id=self.config_id,
            env_ids=envs,
            hybrid_ids=hybs,
            y_pred=preds,
            fallback_status=fb,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "config_id": self.config_id,
            "train_intercept": self.train_intercept_,
            "n_train_envs": self.n_train_envs_,
            "n_train_pairs": self.n_train_pairs_,
            "n_train_hybrids": self.n_train_hybrids_,
            "scale_status": "relative_centered_plus_train_only_intercept",
        }
