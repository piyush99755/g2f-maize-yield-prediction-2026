"""Synthetic mathematical and engineering unit tests for Phase 5 evaluation & validation.

Covers every required correlation edge case, SciPy cross-checks, alignment rejections,
equal-environment vs. global/row weighting, rolling temporal partitioning, repeated-plot
isolation, training-only genomic preprocessing, hybrid classification, missing-genotype
preservation, prediction-interface isolation, and deterministic reproducibility.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data.genotypes import GenomicPreprocessor
from src.data.loaders import MISSING_GENOTYPE_SENTINEL, Genotype2kData
from src.evaluation.metrics import (
    EvaluationContractError,
    aggregate_fold_evaluations,
    evaluate_predictions,
    pearson_r_safe,
    validate_and_align_predictions,
)
from src.evaluation.validation import (
    LeakageViolationError,
    build_inner_rolling_splits,
    build_rolling_outer_folds,
    format_model_predictions,
    verify_fold_isolation,
    verify_prediction_interface_isolation,
)


def _make_geno(hybrid_ids: list[str], dosages: list[list[int]]) -> Genotype2kData:
    return Genotype2kData(
        hybrid_ids=np.asarray(hybrid_ids, dtype=object),
        marker_ids=np.asarray([f"M{i}" for i in range(len(dosages[0]))], dtype=object),
        dosages_int8=np.asarray(dosages, dtype=np.int8),
        missing_sentinel=MISSING_GENOTYPE_SENTINEL,
        tassel_header_line1="<Numeric>",
        marker_header_token="<Marker>",
    )


def test_pearson_r_safe_matches_scipy_and_edge_cases() -> None:
    y = np.array([1.0, 2.5, 4.0, 7.0, 9.5])

    # Perfect positive
    r_pos, st_pos = pearson_r_safe(y, 3.0 * y + 5.0)
    assert st_pos == "ok" and r_pos == pytest.approx(1.0, abs=1e-12)
    assert r_pos == pytest.approx(float(stats.pearsonr(y, 3.0 * y + 5.0).statistic), abs=1e-12)

    # Perfect negative
    r_neg, st_neg = pearson_r_safe(y, -2.0 * y + 10.0)
    assert st_neg == "ok" and r_neg == pytest.approx(-1.0, abs=1e-12)
    assert r_neg == pytest.approx(float(stats.pearsonr(y, -2.0 * y + 10.0).statistic), abs=1e-12)

    # Exact zero correlation
    yt = np.array([-1.0, -1.0, 1.0, 1.0])
    yp = np.array([-1.0, 1.0, -1.0, 1.0])
    r_zero, st_zero = pearson_r_safe(yt, yp)
    assert st_zero == "ok" and r_zero == pytest.approx(0.0, abs=1e-12)
    assert r_zero == pytest.approx(float(stats.pearsonr(yt, yp).statistic), abs=1e-12)

    # Constant prediction, constant target, both constant, n < 2, nonfinite
    assert pearson_r_safe(y, np.full_like(y, 5.0)) == (None, "constant_prediction")
    assert pearson_r_safe(np.full_like(y, 5.0), y) == (None, "constant_target")
    assert pearson_r_safe(np.ones(4), np.full(4, 2.0)) == (None, "both_constant")
    assert pearson_r_safe(np.array([1.0]), np.array([2.0])) == (None, "insufficient_n_lt_2")
    assert pearson_r_safe(np.array([1.0, 2.0, np.nan]), np.array([1.0, 2.0, 3.0])) == (None, "nonfinite_input")


def test_undefined_correlation_policies_and_strict_alignment_rejections() -> None:
    tgt = pd.DataFrame(
        {
            "Env": ["E_OK", "E_OK", "E_OK", "E_CONST_PRED", "E_CONST_PRED", "E_SINGLE"],
            "Hybrid": ["H1", "H2", "H3", "H1", "H2", "H1"],
            "yield_mean": [1.0, 2.0, 3.0, 10.0, 12.0, 5.0],
        }
    )
    pred = pd.DataFrame(
        {
            "Env": ["E_OK", "E_OK", "E_OK", "E_CONST_PRED", "E_CONST_PRED", "E_SINGLE"],
            "Hybrid": ["H1", "H2", "H3", "H1", "H2", "H1"],
            "y_pred": [2.0, 4.0, 6.0, 7.0, 7.0, 5.0],
        }
    )

    # strict_flag: invalidates primary_mean_r while exposing transparent diagnostics
    res_strict = evaluate_predictions(pred, tgt, undefined_policy="strict_flag")
    assert res_strict.primary_valid is False
    assert res_strict.primary_mean_r is None
    assert res_strict.n_total_envs == 3
    assert res_strict.n_defined_envs == 1
    assert res_strict.n_undefined_envs == 2
    assert res_strict.undefined_envs == ("E_CONST_PRED", "E_SINGLE")
    assert res_strict.mean_r_defined_only == pytest.approx(1.0)
    assert res_strict.mean_r_undefined_as_zero == pytest.approx(1.0 / 3.0)

    # Missing, duplicate, extra, nonfinite, NaN predictions all raise EvaluationContractError
    with pytest.raises(EvaluationContractError, match="Missing 1"):
        validate_and_align_predictions(pred.iloc[:-1], tgt)
    with pytest.raises(EvaluationContractError, match="duplicate"):
        validate_and_align_predictions(pd.concat([pred, pred.iloc[[0]]], ignore_index=True), tgt)
    with pytest.raises(EvaluationContractError, match="Unexpected 1"):
        extra = pd.DataFrame({"Env": ["E_X"], "Hybrid": ["H9"], "y_pred": [1.0]})
        validate_and_align_predictions(pd.concat([pred, extra], ignore_index=True), tgt)
    bad_nan = pred.copy()
    bad_nan.loc[0, "y_pred"] = np.nan
    with pytest.raises(EvaluationContractError, match="missing/NaN"):
        validate_and_align_predictions(bad_nan, tgt)
    bad_inf = pred.copy()
    bad_inf.loc[0, "y_pred"] = np.inf
    with pytest.raises(EvaluationContractError, match="nonfinite"):
        validate_and_align_predictions(bad_inf, tgt)


def test_shuffled_order_unequal_envs_global_vs_within_env_and_fold_aggregation() -> None:
    # Classic Simpson-like contrast:
    #   E_SMALL (2 obs): r = -1.0 (low yield env, negative within-env slope)
    #   E_LARGE (6 obs): r = +1.0 (high yield env, positive within-env slope)
    # Equal-env Mean_r = (-1 + 1)/2 = 0.0, whereas global Pearson r is strongly positive!
    tgt = pd.DataFrame(
        {
            "Env": ["E_SMALL"] * 2 + ["E_LARGE"] * 6,
            "Hybrid": ["H1", "H2", "H1", "H2", "H3", "H4", "H5", "H6"],
            "yield_mean": [1.0, 2.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
            "hybrid_seen_status": ["seen", "unseen", "seen", "seen", "unseen", "unseen", "unseen", "unseen"],
        }
    )
    pred = pd.DataFrame(
        {
            "Env": ["E_SMALL"] * 2 + ["E_LARGE"] * 6,
            "Hybrid": ["H1", "H2", "H1", "H2", "H3", "H4", "H5", "H6"],
            "y_pred": [2.0, 1.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
        }
    )
    res_orig = evaluate_predictions(pred, tgt)
    pred_shuf = pred.sample(frac=1.0, random_state=7).reset_index(drop=True)
    res_shuf = evaluate_predictions(pred_shuf, tgt)

    assert res_orig.primary_valid is True
    assert res_orig.primary_mean_r == pytest.approx(0.0, abs=1e-12)
    assert res_shuf.primary_mean_r == pytest.approx(res_orig.primary_mean_r, abs=1e-12)
    # Global Pearson r is strongly positive (> 0.99) — proves Mean_r != global_r!
    assert res_orig.global_pearson_r is not None and res_orig.global_pearson_r > 0.99
    assert "seen" in res_orig.subset_summaries and "unseen" in res_orig.subset_summaries

    # Fold aggregation flags unequal env counts across folds explicitly
    tgt_b = pd.DataFrame(
        {"Env": ["E_B1", "E_B1", "E_B1"], "Hybrid": ["H1", "H2", "H3"], "yield_mean": [1.0, 2.0, 3.0]}
    )
    pred_b = pd.DataFrame(
        {"Env": ["E_B1", "E_B1", "E_B1"], "Hybrid": ["H1", "H2", "H3"], "y_pred": [2.0, 4.0, 6.0]}
    )
    res_b = evaluate_predictions(pred_b, tgt_b)
    agg = aggregate_fold_evaluations({"fold_2": res_orig, "fold_1": res_b})
    assert agg["unequal_env_counts_across_folds"] is True
    assert agg["equal_env_pooled_mean_r"] == pytest.approx((-1.0 + 1.0 + 1.0) / 3.0, abs=1e-12)
    assert agg["unweighted_fold_average_mean_r"] == pytest.approx((0.0 + 1.0) / 2.0, abs=1e-12)
    assert agg["warning_note"] is not None


def test_rolling_folds_isolation_hybrid_diagnostics_missing_geno_and_leakage_guards() -> None:
    # Synthetic multi-year replicated trial dataset
    rows = [
        # 2018 (train for 2020)
        {"Env": "E1_2018", "Year": 2018, "Field_Location": "L1", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 1, "Hybrid": "P1/P2", "Hybrid_Parent1": "P1", "Hybrid_Parent2": "P2", "Yield_Mg_ha": 10.0, "Date_Harvested": "2018-10-01"},
        {"Env": "E1_2018", "Year": 2018, "Field_Location": "L1", "Experiment": "X", "Replicate": 2, "Block": 1, "Plot": 2, "Hybrid": "P1/P2", "Hybrid_Parent1": "P1", "Hybrid_Parent2": "P2", "Yield_Mg_ha": 12.0, "Date_Harvested": "2018-10-01"},
        {"Env": "E1_2018", "Year": 2018, "Field_Location": "L1", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 3, "Hybrid": "P3/P4", "Hybrid_Parent1": "P3", "Hybrid_Parent2": "P4", "Yield_Mg_ha": 8.0, "Date_Harvested": "2018-10-01"},
        # 2019 (train for 2020)
        {"Env": "E1_2019", "Year": 2019, "Field_Location": "L1", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 1, "Hybrid": "P1/P2", "Hybrid_Parent1": "P1", "Hybrid_Parent2": "P2", "Yield_Mg_ha": 11.0, "Date_Harvested": "2019-10-01"},
        {"Env": "E1_2019", "Year": 2019, "Field_Location": "L2", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 2, "Hybrid": "P5/P6", "Hybrid_Parent1": "P5", "Hybrid_Parent2": "P6", "Yield_Mg_ha": np.nan, "Date_Harvested": "2019-10-01"},  # NaN yield!
        # 2020 (outer val fold):
        #   P1/P2 = seen; P2/P1 = unseen reciprocal w/ EXACT SAME SNP profile as P1/P2!
        #   P1/P9 = unseen w/ 1 parent in train; P_NOGENO = unseen missing genotype (must be KEPT!)
        {"Env": "E1_2020", "Year": 2020, "Field_Location": "L1", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 1, "Hybrid": "P1/P2", "Hybrid_Parent1": "P1", "Hybrid_Parent2": "P2", "Yield_Mg_ha": 13.0, "Date_Harvested": "2020-10-01"},
        {"Env": "E1_2020", "Year": 2020, "Field_Location": "L1", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 2, "Hybrid": "P2/P1", "Hybrid_Parent1": "P2", "Hybrid_Parent2": "P1", "Yield_Mg_ha": 14.0, "Date_Harvested": "2020-10-01"},
        {"Env": "E1_2020", "Year": 2020, "Field_Location": "L3", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 3, "Hybrid": "P1/P9", "Hybrid_Parent1": "P1", "Hybrid_Parent2": "P9", "Yield_Mg_ha": 9.0, "Date_Harvested": "2020-10-01"},
        {"Env": "E1_2020", "Year": 2020, "Field_Location": "L3", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 4, "Hybrid": "P_NOGENO", "Hybrid_Parent1": "P8", "Hybrid_Parent2": "P9", "Yield_Mg_ha": 7.0, "Date_Harvested": "2020-10-01"},
        # 2021 (future year — MUST NOT enter 2020 train!)
        {"Env": "E1_2021", "Year": 2021, "Field_Location": "L1", "Experiment": "X", "Replicate": 1, "Block": 1, "Plot": 1, "Hybrid": "P9/P8", "Hybrid_Parent1": "P9", "Hybrid_Parent2": "P8", "Yield_Mg_ha": 15.0, "Date_Harvested": "2021-10-01"},
    ]
    trait_df = pd.DataFrame(rows)
    geno = _make_geno(
        ["P1/P2", "P2/P1", "P3/P4", "P1/P9", "P9/P8"],
        [
            [0, 1, 2],
            [0, 1, 2],  # exact same profile as P1/P2!
            [2, 0, 1],
            [1, 1, 0],
            [2, 2, 2],
        ],
    )

    folds = build_rolling_outer_folds(
        trait_df, geno, outer_years=(2020,), confirmation_year=2020, inner_min_train_years=1, inner_n_val_years=1
    )
    assert len(folds) == 1
    b = folds[0]
    assert b.spec.role == "confirmation_holdout"
    assert b.spec.train_years == (2018, 2019)
    assert (b.train_plots_df["Year"] < 2020).all()
    assert "Date_Harvested" not in b.val_features_df.columns
    assert "yield_mean" not in b.val_features_df.columns

    # Missing-genotype validation hybrid MUST stay in evaluation universe
    assert "P_NOGENO" in set(b.val_features_df["Hybrid"])
    assert "P_NOGENO" in set(b.val_eval_targets_df["Hybrid"])
    # NaN-yield 2019 hybrid excluded from supervised train targets
    assert "P5/P6" not in set(b.train_env_hybrid_df["Hybrid"])

    # Hybrid classification diagnostics
    hd = b.hybrid_diagnostics_df.set_index("Hybrid")
    assert hd.loc["P1/P2", "hybrid_seen_status"] == "previously_phenotyped_hybrid"
    assert hd.loc["P2/P1", "hybrid_seen_status"] == "previously_unseen_hybrid"  # reciprocal NOT merged!
    assert bool(hd.loc["P2/P1", "exact_profile_match_distinct_train"]) is True
    assert hd.loc["P1/P9", "parent_overlap_status"] == "one_parent_in_train"
    assert hd.loc["P_NOGENO", "has_genotype"] is False or bool(hd.loc["P_NOGENO", "has_genotype"]) is False

    # Training-only genomic preprocessor ignores perturbed held-out 2020/2021 genotypes
    tr_hybs = b.train_env_hybrid_df["Hybrid"].unique().tolist()
    pp1 = GenomicPreprocessor().fit(geno, tr_hybs)
    geno_pert = _make_geno(
        ["P1/P2", "P2/P1", "P3/P4", "P1/P9", "P9/P8"],
        [[0, 1, 2], [2, 2, 0], [2, 0, 1], [0, 0, 2], [0, 0, 0]],
    )
    pp2 = GenomicPreprocessor().fit(geno_pert, tr_hybs)
    np.testing.assert_allclose(pp1.state.allele_freq_p, pp2.state.allele_freq_p)

    # Leakage assertion catches injected future-year row or forbidden column
    bad_bundle_df = b.train_plots_df.copy()
    bad_bundle_df.loc[0, "Year"] = 2020
    b.train_plots_df = bad_bundle_df
    with pytest.raises(LeakageViolationError, match="Temporal leakage"):
        verify_fold_isolation(b)

    # Prediction interface isolation blocks target columns in val_features_df and passes clean calls
    clean_feats = b.val_features_df.copy()
    preds = verify_prediction_interface_isolation(
        lambda tr_x, tr_y, va_x: format_model_predictions(
            fold_id=b.spec.fold_id,
            model_id="dummy_const_check",
            config_id="cfg0",
            env_ids=va_x["Env"],
            hybrid_ids=va_x["Hybrid"],
            y_pred=np.linspace(1.0, 2.0, len(va_x)),
            fallback_status=np.where(va_x["has_genotype"], "none", "missing_genotype_fallback"),
        ),
        train_features_df=b.train_env_hybrid_df[["Env", "Hybrid"]],
        train_targets_df=b.train_env_hybrid_df[["Env", "Hybrid", "yield_mean"]],
        val_features_df=clean_feats,
    )
    assert list(preds["fallback_status"]).count("missing_genotype_fallback") == 1

    leaked_feats = clean_feats.copy()
    leaked_feats["yield_mean"] = 1.0
    with pytest.raises(LeakageViolationError, match="forbidden target"):
        verify_prediction_interface_isolation(
            lambda a, b_, c: preds,
            train_features_df=b.train_env_hybrid_df[["Env", "Hybrid"]],
            train_targets_df=b.train_env_hybrid_df[["Env", "Hybrid", "yield_mean"]],
            val_features_df=leaked_feats,
        )

    # Inner rolling splits remain deterministic and strictly earlier than outer year
    inner = build_inner_rolling_splits([2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021], min_train_years=3, n_inner_val_years=2)
    assert inner == [
        {"inner_fold_id": "inner_val_2018", "inner_train_years": [2014, 2015, 2016, 2017], "inner_val_year": 2018},
        {"inner_fold_id": "inner_val_2020", "inner_train_years": [2014, 2015, 2016, 2017, 2018, 2019], "inner_val_year": 2020},
    ]
