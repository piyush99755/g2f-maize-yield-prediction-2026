"""Synthetic mathematical and engineering unit tests for Phase 6.1–6.2A models.

Covers every required scenario:
  - M0A historical raw hybrid mean & unseen population-mean fallback
  - M0B historical env-centered hybrid mean, zero-effect fallback, train-only intercept
  - M1 Genomic Ridge vs. independent closed-form normal equations
  - Exact mathematical equivalence of weighted hybrid-level aggregation vs. expanded regression
  - Unpenalized intercept invariance under target shifts
  - Biallelic-only additive filter & VCF metadata requirement
  - Missing-genotype fallback (seen hist hybrid vs. unseen pop mean) without dropping rows
  - Alignment, held-out label isolation, fold-local preprocessing, deterministic outputs
  - Confirmation-holdout (2024) hard protection
  - Resource-guard rejection
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.data.genotypes import GenomicPreprocessor, GenomicPreprocessingError, VCFMarkerMetadata
from src.data.loaders import MISSING_GENOTYPE_SENTINEL, Genotype2kData
from src.data.runtime_guard import ResourceConstraintError
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.validation import build_rolling_outer_folds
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
from src.models.phase6_runner import run_phase_6_baselines


def _make_geno(hybrid_ids: list[str], marker_ids: list[str], dosages: list[list[int]]) -> Genotype2kData:
    return Genotype2kData(
        hybrid_ids=np.asarray(hybrid_ids, dtype=object),
        marker_ids=np.asarray(marker_ids, dtype=object),
        dosages_int8=np.asarray(dosages, dtype=np.int8),
        missing_sentinel=MISSING_GENOTYPE_SENTINEL,
        tassel_header_line1="<Numeric>",
        marker_header_token="<Marker>",
    )


def _make_vcf(marker_ids: list[str], is_bi: list[bool], sample_ids: list[str]) -> VCFMarkerMetadata:
    return VCFMarkerMetadata(
        marker_ids=tuple(marker_ids),
        chromosomes=tuple(["1"] * len(marker_ids)),
        positions=tuple((i + 1) * 100 for i in range(len(marker_ids))),
        ref_alleles=tuple(["A"] * len(marker_ids)),
        alt_alleles=tuple(["G" if b else "G,T" for b in is_bi]),
        n_alt_alleles=tuple([1 if b else 2 for b in is_bi]),
        is_biallelic=tuple(is_bi),
        sample_ids=tuple(sample_ids),
    )


def test_m0a_and_m0b_hand_calculated_baselines_and_fallbacks() -> None:
    # E1: H1=10, H2=14 (mean=12) => centered: H1=-2, H2=+2
    # E2: H1=20, H3=28 (mean=24) => centered: H1=-4, H3=+4
    # Overall train pair mean = (10 + 14 + 20 + 28) / 4 = 18.0
    train_df = pd.DataFrame(
        {
            "Env": ["E1", "E1", "E2", "E2"],
            "Hybrid": ["H1", "H2", "H1", "H3"],
            "yield_mean": [10.0, 14.0, 20.0, 28.0],
        }
    )
    val_df = pd.DataFrame(
        {
            "Env": ["EV", "EV", "EV"],
            "Hybrid": ["H1", "H2", "H_UNSEEN"],
        }
    )

    m0a = HistoricalRawHybridMeanModel().fit(train_df)
    p0a = m0a.predict(val_df, fold_id="f1")
    assert p0a["y_pred"].tolist() == pytest.approx([15.0, 14.0, 18.0])
    assert p0a["fallback_status"].tolist() == ["none", "none", "unseen_hybrid_population_mean"]

    m0b = HistoricalCenteredHybridMeanModel().fit(train_df)
    p0b = m0b.predict(val_df, fold_id="f1", include_train_intercept=True)
    # Centered effects: H1=(-2 + -4)/2=-3, H2=+2, H_UNSEEN=0; + train_intercept=18
    assert p0b["y_pred"].tolist() == pytest.approx([15.0, 20.0, 18.0])
    assert p0b["fallback_status"].tolist() == ["none", "none", "unseen_hybrid_zero_effect"]

    # Relative (intercept-free) predictions preserve exact within-environment Pearson r
    p0b_rel = m0b.predict(val_df, fold_id="f1", include_train_intercept=False)
    tgt = pd.DataFrame({"Env": ["EV", "EV", "EV"], "Hybrid": ["H1", "H2", "H_UNSEEN"], "yield_mean": [1.0, 5.0, 3.0]})
    assert evaluate_predictions(p0b, tgt).primary_mean_r == pytest.approx(
        evaluate_predictions(p0b_rel, tgt).primary_mean_r, abs=1e-12
    )


def test_weighted_hybrid_aggregation_exact_equivalence_to_expanded_ridge() -> None:
    # Unequal observation counts per hybrid: H1 appears 3 times, H2 2 times, H3 1 time, H4 1 time
    train_df = pd.DataFrame(
        {
            "Env": ["E1", "E2", "E3", "E1", "E2", "E1", "E2"],
            "Hybrid": ["H1", "H1", "H1", "H2", "H2", "H3", "H4"],
            "model_target": [10.0, 12.0, 14.0, 8.0, 10.0, 15.0, 7.0],
        }
    )
    x_map = {
        "H1": np.array([-1.0, 0.5, 0.2]),
        "H2": np.array([0.5, -1.0, 0.8]),
        "H3": np.array([1.2, 0.7, -0.5]),
        "H4": np.array([-0.3, 0.1, -0.9]),
    }
    x_exp = np.vstack([x_map[h] for h in train_df["Hybrid"]])
    y_exp = train_df["model_target"].to_numpy(dtype=np.float64)

    alpha = 3.5
    # 1. equal_pair equivalence
    r_exp = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(x_exp, y_exp)
    agg_pair = aggregate_training_targets_by_hybrid(train_df, weighting_mode="equal_pair")
    x_agg = np.vstack([x_map[h] for h in agg_pair["Hybrid"]])
    y_agg = agg_pair["target_weighted_mean"].to_numpy(dtype=np.float64)
    w_agg = agg_pair["sample_weight"].to_numpy(dtype=np.float64)
    r_agg = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(x_agg, y_agg, sample_weight=w_agg)

    assert r_agg.intercept_ == pytest.approx(r_exp.intercept_, abs=1e-11)
    np.testing.assert_allclose(r_agg.coef_, r_exp.coef_, atol=1e-11)

    # 2. Verify independent closed-form weighted normal equations match sklearn Ridge exactly
    w_sum = np.sum(w_agg)
    x_bar = np.sum(x_agg * w_agg[:, None], axis=0) / w_sum
    y_bar = np.sum(w_agg * y_agg) / w_sum
    xc = x_agg - x_bar
    yc = y_agg - y_bar
    w_mat = np.diag(w_agg)
    beta_cf = np.linalg.solve(xc.T @ w_mat @ xc + alpha * np.eye(xc.shape[1]), xc.T @ w_mat @ yc)
    b0_cf = y_bar - float(x_bar @ beta_cf)
    assert r_agg.intercept_ == pytest.approx(b0_cf, abs=1e-11)
    np.testing.assert_allclose(r_agg.coef_, beta_cf, atol=1e-11)

    # 3. Unpenalized intercept invariance: shifting target by +1000 shifts intercept by +1000 only!
    r_shift = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(x_agg, y_agg + 1000.0, sample_weight=w_agg)
    assert r_shift.intercept_ == pytest.approx(r_agg.intercept_ + 1000.0, abs=1e-9)
    np.testing.assert_allclose(r_shift.coef_, r_agg.coef_, atol=1e-10)

    # 4. equal_hybrid equivalence: equivalent to giving each pair weight 1 / n_h
    n_h_map = train_df["Hybrid"].value_counts().to_dict()
    w_exp_hyb = np.array([1.0 / n_h_map[h] for h in train_df["Hybrid"]], dtype=np.float64)
    r_exp_h = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(x_exp, y_exp, sample_weight=w_exp_hyb)
    agg_hyb = aggregate_training_targets_by_hybrid(train_df, weighting_mode="equal_hybrid")
    r_agg_h = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(
        np.vstack([x_map[h] for h in agg_hyb["Hybrid"]]),
        agg_hyb["target_weighted_mean"].to_numpy(dtype=np.float64),
        sample_weight=agg_hyb["sample_weight"].to_numpy(dtype=np.float64),
    )
    assert r_agg_h.intercept_ == pytest.approx(r_exp_h.intercept_, abs=1e-11)
    np.testing.assert_allclose(r_agg_h.coef_, r_exp_h.coef_, atol=1e-11)


def test_genomic_ridge_biallelic_missing_geno_fallback_determinism_and_leakage() -> None:
    # M1, M2 biallelic; M3 multiallelic (must be excluded); M4 monomorphic (must be excluded)
    geno_a = _make_geno(
        ["H1", "H2", "H3", "H_VAL_G"],
        ["M1", "M2", "M3", "M4"],
        [[0, 2, 1, 2], [1, 1, 0, 2], [2, 0, 2, 2], [2, -1, 1, 2]],
    )
    geno_b = _make_geno(
        ["H1", "H2", "H3", "H_VAL_G"],
        ["M1", "M2", "M3", "M4"],
        [[0, 2, 1, 2], [1, 1, 0, 2], [2, 0, 2, 2], [0, 2, 2, 0]],  # perturbed held-out
    )
    meta = _make_vcf(["M1", "M2", "M3", "M4"], [True, True, False, True], ["H1", "H2", "H3", "H_VAL_G"])

    # biallelic_only_additive without VCF metadata MUST raise
    with pytest.raises(GenomicPreprocessingError, match="VCF marker metadata"):
        GenomicPreprocessor(biallelic_only_additive=True).fit(geno_a, ["H1", "H2", "H3"])

    train_df = pd.DataFrame(
        {
            "Env": ["E1", "E1", "E1", "E2", "E2", "E1"],
            "Hybrid": ["H1", "H2", "H3", "H1", "H2", "H_MISS_SEEN"],
            "yield_mean": [10.0, 12.0, 14.0, 20.0, 22.0, 18.0],
        }
    )
    val_df = pd.DataFrame(
        {
            "Env": ["EV1", "EV1", "EV1", "EV2"],
            "Hybrid": ["H_VAL_G", "H_MISS_SEEN", "H_MISS_UNSEEN", "H_VAL_G"],
        }
    )

    m_a = GenomicRidgeModel(alpha=1.0, target_mode="env_centered", weighting_mode="equal_pair").fit(
        train_df, geno_a, vcf_metadata=meta
    )
    m_b = GenomicRidgeModel(alpha=1.0, target_mode="env_centered", weighting_mode="equal_pair").fit(
        train_df, geno_b, vcf_metadata=meta
    )
    assert m_a.n_fit_markers_ == 2  # M3 multiallelic + M4 monomorphic excluded
    assert m_a.preprocessor_ is not None
    assert m_a.preprocessor_.state.excluded_marker_counts["non_biallelic_additive"] == 1
    assert m_a.preprocessor_.state.excluded_marker_counts["monomorphic_in_train"] == 1

    # Held-out perturbation cannot change fitted parameters
    np.testing.assert_allclose(m_a.ridge_.coef_, m_b.ridge_.coef_, atol=1e-12)
    assert m_a.ridge_.intercept_ == pytest.approx(m_b.ridge_.intercept_, abs=1e-12)

    p1 = m_a.predict(val_df, geno_a, fold_id="f1", map_to_raw_scale=True)
    p2 = m_a.predict(val_df, geno_a, fold_id="f1", map_to_raw_scale=True)
    pd.testing.assert_frame_equal(p1, p2)  # deterministic

    # Missing-genotype seen & unseen rows preserved with explicit fallback statuses
    assert p1["fallback_status"].tolist() == [
        "none",
        "missing_genotype_hist_hybrid_mean",
        "missing_genotype_train_pop_mean",
        "none",
    ]
    # Identical genomic-only hybrid receives identical prediction across environments
    assert p1.loc[0, "y_pred"] == pytest.approx(p1.loc[3, "y_pred"], abs=1e-12)

    # Zero-variance env in standardized training target handled cleanly without Inf/NaN
    tb_std = prepare_training_target_bundle(
        pd.DataFrame({"Env": ["E1", "E1", "EZ", "EZ"], "Hybrid": ["H1", "H2", "H1", "H2"], "yield_mean": [10.0, 14.0, 9.0, 9.0]}),
        target_mode="env_standardized",
    )
    assert tb_std.n_dropped_invalid_standardized_pairs == 2
    assert tb_std.n_retained_pairs == 2


def test_nested_alpha_selection_confirmation_guard_and_resource_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Confirmation holdout 2024 MUST be rejected by phase6_runner
    with pytest.raises(RuntimeError, match="confirmation holdout"):
        run_phase_6_baselines(outer_years=(2024,), allow_confirmation_fold=False)

    # Resource guard rejection propagates cleanly
    import src.models.phase6_runner as p6_mod

    monkeypatch.setattr(p6_mod, "resolve_external_storage_root", lambda *a, **k: None)
    monkeypatch.setattr(
        p6_mod,
        "check_resource_budget",
        lambda **k: (_ for _ in ()).throw(ResourceConstraintError("RAM guard denied")),
    )
    with pytest.raises(ResourceConstraintError, match="RAM guard denied"):
        run_phase_6_baselines(outer_years=(2020,))

    # Nested training-only alpha selection never accesses outer val targets
    rows = []
    for yr in (2015, 2016, 2017, 2018, 2019, 2020):
        for hi, h in enumerate(["H1", "H2", "H3", "H4"]):
            rows.append(
                {
                    "Env": f"E_{yr}",
                    "Year": yr,
                    "Field_Location": "L1",
                    "Experiment": "X",
                    "Replicate": 1,
                    "Block": 1,
                    "Plot": hi + 1,
                    "Hybrid": h,
                    "Yield_Mg_ha": 10.0 + hi * 2.0 + (yr - 2015) * 0.5,
                }
            )
    trait_df = pd.DataFrame(rows)
    geno = _make_geno(["H1", "H2", "H3", "H4"], ["M1", "M2"], [[0, 0], [0, 1], [1, 2], [2, 2]])
    meta = _make_vcf(["M1", "M2"], [True, True], ["H1", "H2", "H3", "H4"])
    folds = build_rolling_outer_folds(
        trait_df, geno, outer_years=(2020,), confirmation_year=None, inner_min_train_years=2, inner_n_val_years=1
    )
    outer_b = folds[0]
    tune1 = select_ridge_alpha_nested(
        outer_b, geno, vcf_metadata=meta, target_mode="env_centered", alpha_grid=(0.1, 1.0, 10.0)
    )
    # Wildly corrupt outer validation targets — inner alpha selection MUST be 100% invariant!
    outer_b.val_eval_targets_df["yield_mean"] = -9999.0
    tune2 = select_ridge_alpha_nested(
        outer_b, geno, vcf_metadata=meta, target_mode="env_centered", alpha_grid=(0.1, 1.0, 10.0)
    )
    assert tune1["selected_alpha"] == tune2["selected_alpha"]
    assert tune1["selected_inner_pooled_mean_r"] == pytest.approx(tune2["selected_inner_pooled_mean_r"])

    # Verify cached single-SVD inner tuning scores match explicit GenomicRidgeModel (sklearn SVD) exactly
    inner_b = build_rolling_outer_folds(
        outer_b.train_plots_df,
        geno,
        outer_years=(tune1["inner_val_years"][0],),
        confirmation_year=None,
        inner_min_train_years=1,
        inner_n_val_years=0,
    )[0]
    for rec in tune1["grid_results"]:
        m_ref = GenomicRidgeModel(
            alpha=rec["alpha"], target_mode="env_centered", weighting_mode="equal_pair"
        ).fit(inner_b.train_env_hybrid_df, geno, vcf_metadata=meta)
        p_ref = m_ref.predict(inner_b.val_features_df, geno, fold_id=inner_b.spec.fold_id)
        ev_ref = evaluate_predictions(p_ref, inner_b.val_eval_targets_df, target_col="yield_mean", include_spearman=False)
        assert rec["equal_env_pooled_mean_r"] == pytest.approx(ev_ref.primary_mean_r, abs=1e-11)
