"""Synthetic mathematical unit tests for Phase 4.2 phenotype preparation.

Uses small hand-calculable synthetic fixtures only (zero real competition data).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data.phenotypes import (
    BLUP_DEFERRED_NOTES,
    aggregate_env_hybrid_phenotypes,
    compute_candidate_precision_weights,
    estimate_within_environment_blues,
    prepare_evaluation_targets,
    prepare_training_phenotypes,
    select_valid_yield_observations,
    transform_within_environment_targets,
)


def _solve_dense_reference_blue(
    df: pd.DataFrame,
    block_series: pd.Series,
    target_col: str = "Yield_Mg_ha",
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Independent dense OLS reference solver on M_tilde = [X_H, Z_tilde_B] for test cross-checks."""
    y = df[target_col].to_numpy(dtype=np.float64)
    h_codes, h_uniques = pd.factorize(df["Hybrid"].astype(str), sort=True)
    b_codes, b_uniques = pd.factorize(block_series.astype(str), sort=True)
    n = len(y)
    h = len(h_uniques)
    k = len(b_uniques)

    x_h = np.zeros((n, h), dtype=np.float64)
    x_h[np.arange(n), h_codes] = 1.0

    z_tilde = np.zeros((n, k - 1), dtype=np.float64)
    for i, b in enumerate(b_codes):
        if b < k - 1:
            z_tilde[i, b] = 1.0
        else:
            z_tilde[i, :] = -1.0

    m = np.hstack([x_h, z_tilde])
    mtm_inv = np.linalg.inv(m.T @ m)
    theta = mtm_inv @ (m.T @ y)
    tau = theta[:h]
    resid = y - m @ theta
    res_df = n - (h + k - 1)
    mse = float((resid @ resid) / res_df)
    se_tau = np.sqrt(mse * np.diag(mtm_inv)[:h])
    return tau, se_tau, mse, res_df


def test_valid_target_selection_distinguishes_missing_malformed_nonfinite_and_preserves_input() -> None:
    raw_df = pd.DataFrame(
        {
            "Env": ["ENV1_2026"] * 8,
            "Experiment": ["EXP1"] * 8,
            "Replicate": [1, 1, 2, 2, 1, 2, 1, 2],
            "Block": [1, 1, 1, 1, 2, 2, 2, 2],
            "Plot": list(range(1, 9)),
            "Hybrid": ["H1", "H2", "H1", "H2", "H3", "H3", "H4", "H4"],
            "Yield_Mg_ha": [10.5, 25.0, 0.0, np.nan, "NA", "bad_str", np.inf, "-inf"],
        }
    )
    raw_copy = raw_df.copy(deep=True)

    res = select_valid_yield_observations(raw_df)

    # Raw input DataFrame must remain untouched
    pd.testing.assert_frame_equal(raw_df, raw_copy)

    # Valid finite rows include extreme biological value (25.0) and 0.0 (no outlier removal)
    assert res.audit.total_rows == 8
    assert res.audit.valid_count == 3
    assert res.audit.missing_count == 2  # np.nan and "NA"
    assert res.audit.malformed_count == 1  # "bad_str"
    assert res.audit.nonfinite_count == 2  # np.inf and "-inf"
    assert res.audit.nonpositive_valid_count == 1  # 0.0
    assert res.audit.excluded_total_count == 5

    assert res.valid_df["Yield_Mg_ha"].dtype == np.float64
    assert res.valid_df["Yield_Mg_ha"].tolist() == [10.5, 25.0, 0.0]
    assert list(res.valid_df["Plot"]) == [1, 2, 3]
    assert res.excluded_df["exclusion_reason"].value_counts().to_dict() == {
        "missing": 2,
        "nonfinite": 2,
        "malformed": 1,
    }


def test_env_hybrid_aggregation_hand_calculated_stats_single_rep_all_missing_and_determinism() -> None:
    df = pd.DataFrame(
        {
            "Env": [
                "ENV2_2026", "ENV2_2026",
                "ENV1_2026", "ENV1_2026", "ENV1_2026", "ENV1_2026",
                "ENV1_2026",
                "ENV1_2026", "ENV1_2026",
            ],
            "Hybrid": [
                "H4", "H4",
                "H1", "H1", "H1", "H1",
                "H2",
                "H3", "H3",
            ],
            "Yield_Mg_ha": [5.0, 5.0, 10.0, 14.0, 12.0, np.nan, 8.0, np.nan, np.nan],
        }
    )
    df_copy = df.copy(deep=True)

    res = aggregate_env_hybrid_phenotypes(df)
    pd.testing.assert_frame_equal(df, df_copy)

    # Deterministic lexicographical ordering by (Env, Hybrid)
    keys = list(zip(res.aggregated_df["Env"], res.aggregated_df["Hybrid"]))
    assert keys == [("ENV1_2026", "H1"), ("ENV1_2026", "H2"), ("ENV2_2026", "H4")]

    # All-missing group (ENV1_2026, H3) excluded from supervised labels and audited separately
    assert len(res.all_missing_groups_df) == 1
    miss_row = res.all_missing_groups_df.iloc[0]
    assert (miss_row["Env"], miss_row["Hybrid"]) == ("ENV1_2026", "H3")
    assert miss_row["n_total_plots"] == 2
    assert miss_row["n_valid_replicates"] == 0
    assert miss_row["n_missing_target"] == 2
    assert miss_row["supervision_status"] == "all_missing_unsupervised"
    assert math.isnan(miss_row["yield_mean"])

    # Exact hand-calculated stats for (ENV1_2026, H1): [10, 12, 14] + 1 missing
    r_h1 = res.aggregated_df.iloc[0]
    assert r_h1["n_total_plots"] == 4
    assert r_h1["n_valid_replicates"] == 3
    assert r_h1["n_missing_target"] == 1
    assert r_h1["yield_mean"] == pytest.approx(12.0)
    assert r_h1["yield_median"] == pytest.approx(12.0)
    assert r_h1["yield_var"] == pytest.approx(4.0)
    assert r_h1["yield_std"] == pytest.approx(2.0)
    assert r_h1["yield_min"] == pytest.approx(10.0)
    assert r_h1["yield_max"] == pytest.approx(14.0)
    assert r_h1["yield_se"] == pytest.approx(2.0 / math.sqrt(3.0))
    assert bool(r_h1["has_valid_variance"]) is True
    assert bool(r_h1["is_single_replicate"]) is False

    # Single-observation group (ENV1_2026, H2): var, std, se MUST be NaN (never 0.0)
    r_h2 = res.aggregated_df.iloc[1]
    assert r_h2["n_valid_replicates"] == 1
    assert r_h2["yield_mean"] == pytest.approx(8.0)
    assert r_h2["yield_median"] == pytest.approx(8.0)
    assert math.isnan(r_h2["yield_var"])
    assert math.isnan(r_h2["yield_std"])
    assert math.isnan(r_h2["yield_se"])
    assert bool(r_h2["is_single_replicate"]) is True
    assert bool(r_h2["has_valid_variance"]) is False

    # Identical replicated observations (ENV2_2026, H4): var = 0.0, se = 0.0
    r_h4 = res.aggregated_df.iloc[2]
    assert r_h4["n_valid_replicates"] == 2
    assert r_h4["yield_var"] == pytest.approx(0.0)
    assert r_h4["yield_se"] == pytest.approx(0.0)

    # Shuffled input produces bit-for-bit identical deterministic output
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    res_shuffled = aggregate_env_hybrid_phenotypes(shuffled)
    pd.testing.assert_frame_equal(res.aggregated_df, res_shuffled.aggregated_df)
    pd.testing.assert_frame_equal(res.all_missing_groups_df, res_shuffled.all_missing_groups_df)


def test_within_environment_transformations_pair_vs_plot_weighted_and_edge_cases() -> None:
    # Unequal replication: H1 has 4 plots at 10.0; H2 has 1 plot at 14.0
    plot_df = pd.DataFrame(
        {
            "Env": ["E_MAIN"] * 5 + ["E_ZERO"] * 3 + ["E_ONE"] + ["E_MIX"] * 3,
            "Hybrid": ["H1", "H1", "H1", "H1", "H2", "HZ1", "HZ2", "HZ3", "HS1", "HM1", "HM2", "HM3"],
            "Yield_Mg_ha": [10.0, 10.0, 10.0, 10.0, 14.0, 9.0, 9.0, 9.0, 11.5, 6.0, 10.0, np.nan],
        }
    )
    plot_copy = plot_df.copy(deep=True)
    agg = aggregate_env_hybrid_phenotypes(plot_df).aggregated_df

    # 1. Pair-level basis (default): H1 and H2 weighted equally in E_MAIN
    pair_res = transform_within_environment_targets(agg, target_col="yield_mean", granularity_basis="pair")
    pd.testing.assert_frame_equal(plot_df, plot_copy)

    e_main_p = pair_res.env_params_df.set_index("Env").loc["E_MAIN"]
    assert e_main_p["env_mean"] == pytest.approx(12.0)
    assert e_main_p["env_std"] == pytest.approx(math.sqrt(8.0))
    assert bool(e_main_p["standardization_valid"]) is True

    e_main_rows = pair_res.transformed_df.loc[pair_res.transformed_df["Env"] == "E_MAIN"]
    assert e_main_rows["yield_env_centered"].tolist() == pytest.approx([-2.0, 2.0])
    assert e_main_rows["yield_env_standardized"].tolist() == pytest.approx(
        [-2.0 / math.sqrt(8.0), 2.0 / math.sqrt(8.0)]
    )

    # Zero-variance environment: centered == 0.0, standardized MUST be NaN (never Inf)
    e_zero_p = pair_res.env_params_df.set_index("Env").loc["E_ZERO"]
    assert e_zero_p["status"] == "zero_variance_env"
    assert bool(e_zero_p["standardization_valid"]) is False
    e_zero_rows = pair_res.transformed_df.loc[pair_res.transformed_df["Env"] == "E_ZERO"]
    assert e_zero_rows["yield_env_centered"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert e_zero_rows["yield_env_standardized"].isna().all()

    # Single-hybrid environment: centered == 0.0, standardized MUST be NaN
    e_one_p = pair_res.env_params_df.set_index("Env").loc["E_ONE"]
    assert e_one_p["status"] == "single_observation_env"
    assert bool(e_one_p["standardization_valid"]) is False
    e_one_rows = pair_res.transformed_df.loc[pair_res.transformed_df["Env"] == "E_ONE"]
    assert e_one_rows["yield_env_centered"].iloc[0] == pytest.approx(0.0)
    assert math.isnan(e_one_rows["yield_env_standardized"].iloc[0])

    # 2. Plot-level basis: E_MAIN mean shifts to (4*10 + 14)/5 = 10.8
    plot_res = transform_within_environment_targets(
        plot_df, target_col="Yield_Mg_ha", granularity_basis="plot"
    )
    e_main_plot = plot_res.env_params_df.set_index("Env").loc["E_MAIN"]
    assert e_main_plot["env_mean"] == pytest.approx(10.8)
    assert e_main_plot["env_std"] == pytest.approx(math.sqrt(3.2))
    # Missing plot in E_MIX remains NaN without contaminating finite stats (6 and 10 -> mean 8, std sqrt(8))
    e_mix_plot = plot_res.env_params_df.set_index("Env").loc["E_MIX"]
    assert e_mix_plot["n_valid"] == 2
    assert e_mix_plot["n_missing_or_nonfinite"] == 1
    assert e_mix_plot["env_mean"] == pytest.approx(8.0)
    assert e_mix_plot["env_std"] == pytest.approx(math.sqrt(8.0))

    # 3. Weighted pair-level basis using n_valid_replicates: mean == 10.8, reliability-weighted std == sqrt(8)
    w_res = transform_within_environment_targets(
        agg,
        target_col="yield_mean",
        granularity_basis="pair",
        weight_col="n_valid_replicates",
    )
    e_main_w = w_res.env_params_df.set_index("Env").loc["E_MAIN"]
    assert e_main_w["env_mean"] == pytest.approx(10.8)
    assert e_main_w["env_std"] == pytest.approx(math.sqrt(8.0))

    # No Inf anywhere
    for res_obj in (pair_res, plot_res, w_res):
        for col in ("yield_original", "yield_env_centered", "yield_env_standardized"):
            assert not np.isinf(res_obj.transformed_df[col].to_numpy(dtype=np.float64)).any()


def test_blue_balanced_rcbd_exact_analytical_verification() -> None:
    # Balanced 3-hybrid x 3-replicate RCBD with orthogonal zero-sum residual errors
    tau_true = {"H1": 10.0, "H2": 12.0, "H3": 14.0}
    beta_true = {1: -2.0, 2: 0.0, 3: 2.0}
    # Residual matrix E has all row sums = 0 and all column sums = 0, so BLUEs equal tau_true exactly
    eps = np.array(
        [
            [1.0, -1.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    rows = []
    for hi, h in enumerate(["H1", "H2", "H3"]):
        for bi, rep in enumerate([1, 2, 3]):
            rows.append(
                {
                    "Env": "E_BAL",
                    "Experiment": "EXP1",
                    "Replicate": rep,
                    "Block": 1,  # constant per rep -> deduplicated to Experiment:Replicate
                    "Plot": hi * 3 + bi + 1,
                    "Hybrid": h,
                    "Yield_Mg_ha": tau_true[h] + beta_true[rep] + eps[hi, bi],
                }
            )
    df = pd.DataFrame(rows)
    res = estimate_within_environment_blues(df)

    diag = res.env_diagnostics_df.iloc[0]
    assert diag["blue_status"] == "blue_estimated"
    assert diag["blocking_stratum_used"] == "Experiment:Replicate"
    assert diag["n_blocks"] == 3
    assert diag["n_connected_components"] == 1
    assert diag["residual_df"] == 4
    expected_mse = float(np.sum(eps ** 2) / 4.0)  # 6.0 / 4.0 = 1.5
    assert diag["residual_mse"] == pytest.approx(expected_mse, rel=1e-12)
    assert bool(diag["fallback_used"]) is False

    # Balanced RCBD: BLUE equals simple mean AND exact analytical SE = sqrt(MSE / 3)
    b_df = res.blue_df.set_index("Hybrid")
    for h, t_val in tau_true.items():
        assert b_df.loc[h, "yield_blue"] == pytest.approx(t_val, abs=1e-12)
        assert b_df.loc[h, "yield_mean"] == pytest.approx(t_val, abs=1e-12)
        assert b_df.loc[h, "blue_se"] == pytest.approx(math.sqrt(expected_mse / 3.0), rel=1e-12)


def test_blue_unbalanced_single_replicate_recovery_and_dense_crosscheck() -> None:
    # Unbalanced connected design with strong block effects and a single-replicate hybrid H_SINGLE
    tau_true = {"H1": 10.0, "H2": 11.0, "H3": 13.0, "H_SINGLE": 10.0}
    beta_true = {1: 3.0, 2: -3.0, 3: 0.0}  # sum(beta) = 0

    design_pairs = [
        ("H1", 1), ("H1", 2), ("H1", 3),
        ("H2", 1), ("H2", 2),
        ("H3", 2), ("H3", 3),
        ("H_SINGLE", 1),  # single replicate in +3.0 block!
    ]
    # 1. Exact noiseless recovery (naive mean for H_SINGLE is 13.0, biased by +3.0; BLUE must be 10.0!)
    df_clean = pd.DataFrame(
        [
            {
                "Env": "E_UNBAL",
                "Experiment": "EXP1",
                "Replicate": rep,
                "Block": np.nan,
                "Plot": idx + 1,
                "Hybrid": hyb,
                "Yield_Mg_ha": tau_true[hyb] + beta_true[rep],
            }
            for idx, (hyb, rep) in enumerate(design_pairs)
        ]
    )
    res_clean = estimate_within_environment_blues(df_clean)
    b_clean = res_clean.blue_df.set_index("Hybrid")
    assert b_clean.loc["H_SINGLE", "yield_mean"] == pytest.approx(13.0)
    assert b_clean.loc["H_SINGLE", "yield_blue"] == pytest.approx(10.0, abs=1e-11)
    for hyb, t_val in tau_true.items():
        assert b_clean.loc[hyb, "yield_blue"] == pytest.approx(t_val, abs=1e-11)

    # 2. Noisy unbalanced design: exact cross-check against independent dense OLS solver
    noise = [0.4, -0.2, 0.1, -0.5, 0.3, 0.2, -0.4, 0.15]
    df_noisy = df_clean.copy()
    df_noisy["Yield_Mg_ha"] = df_noisy["Yield_Mg_ha"] + noise

    res_noisy = estimate_within_environment_blues(df_noisy)
    ref_tau, ref_se, ref_mse, ref_df = _solve_dense_reference_blue(
        df_noisy, df_noisy["Experiment"].astype(str) + "||" + df_noisy["Replicate"].astype(str)
    )

    diag = res_noisy.env_diagnostics_df.iloc[0]
    assert diag["blue_status"] == "blue_estimated"
    assert diag["residual_df"] == ref_df
    assert diag["residual_mse"] == pytest.approx(ref_mse, rel=1e-10)
    assert res_noisy.blue_df["yield_blue"].to_numpy() == pytest.approx(ref_tau, rel=1e-10, abs=1e-10)
    assert res_noisy.blue_df["blue_se"].to_numpy() == pytest.approx(ref_se, rel=1e-10, abs=1e-10)


def test_blue_disconnected_coarser_downgrade_zero_df_and_missing_factors() -> None:
    # 1. Disconnected experiments (zero shared hybrids between EXP1 and EXP2) -> fallback to mean
    df_disc = pd.DataFrame(
        [
            {"Env": "E_DISC", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 10.0},
            {"Env": "E_DISC", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 12.0},
            {"Env": "E_DISC", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 11.0},
            {"Env": "E_DISC", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 13.0},
            {"Env": "E_DISC", "Experiment": "EXP2", "Replicate": 1, "Block": 1, "Hybrid": "H3", "Yield_Mg_ha": 15.0},
            {"Env": "E_DISC", "Experiment": "EXP2", "Replicate": 2, "Block": 1, "Hybrid": "H3", "Yield_Mg_ha": 17.0},
            {"Env": "E_DISC", "Experiment": "EXP2", "Replicate": 1, "Block": 1, "Hybrid": "H4", "Yield_Mg_ha": 16.0},
            {"Env": "E_DISC", "Experiment": "EXP2", "Replicate": 2, "Block": 1, "Hybrid": "H4", "Yield_Mg_ha": 18.0},
        ]
    )
    res_disc = estimate_within_environment_blues(df_disc, allow_fallback_to_mean=True)
    d_disc = res_disc.env_diagnostics_df.iloc[0]
    assert d_disc["blue_status"] == "fallback_simple_mean"
    assert bool(d_disc["fallback_used"]) is True
    assert d_disc["n_connected_components"] == 2
    assert "disconnected_design" in str(d_disc["fallback_reason"])
    assert res_disc.blue_df["yield_blue"].tolist() == pytest.approx(res_disc.blue_df["yield_mean"].tolist())
    assert res_disc.blue_df["blue_se"].isna().all()

    # With allow_fallback_to_mean=False, yield_blue MUST be NaN (never arbitrary pseudoinverse)
    res_no_fb = estimate_within_environment_blues(df_disc, allow_fallback_to_mean=False)
    assert res_no_fb.env_diagnostics_df.iloc[0]["blue_status"] == "failed_no_fallback"
    assert res_no_fb.blue_df["yield_blue"].isna().all()

    # 2. Disconnected Block stratum but connected Replicate stratum -> clean coarser-stratum downgrade
    df_coarse = pd.DataFrame(
        [
            # Rep 1 Block 1 has H1, H2; Rep 1 Block 2 has H3, H4 (disjoint blocks!)
            # Rep 2 Block 1 has H1, H2; Rep 2 Block 2 has H3, H4
            # Wait: at Block level {H1,H2} only ever appear in Block 1 and {H3,H4} only in Block 2 -> disconnected!
            # At Replicate level, all 4 hybrids appear in both Rep 1 and Rep 2 -> connected RCBD!
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 10.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 12.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 1, "Block": 2, "Hybrid": "H3", "Yield_Mg_ha": 14.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 1, "Block": 2, "Hybrid": "H4", "Yield_Mg_ha": 16.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 12.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 14.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 2, "Block": 2, "Hybrid": "H3", "Yield_Mg_ha": 16.0},
            {"Env": "E_COARSE", "Experiment": "EXP1", "Replicate": 2, "Block": 2, "Hybrid": "H4", "Yield_Mg_ha": 18.0},
        ]
    )
    res_coarse = estimate_within_environment_blues(df_coarse, allow_stratum_downgrade=True)
    d_coarse = res_coarse.env_diagnostics_df.iloc[0]
    assert d_coarse["blue_status"] == "blue_estimated_coarser_stratum"
    assert d_coarse["blocking_stratum_used"] == "Experiment:Replicate"
    assert d_coarse["attempted_strata"][0]["failure_reason"] == "disconnected_design"
    assert d_coarse["attempted_strata"][1]["ok"] is True

    # 3. Connected 2-block design with 0 residual df (N=3, H=2, K=2 -> rank=3, df_res=0) -> fallback
    df_zdf = pd.DataFrame(
        [
            {"Env": "E_ZDF", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 10.0},
            {"Env": "E_ZDF", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 12.0},
            {"Env": "E_ZDF", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 14.0},
        ]
    )
    res_zdf = estimate_within_environment_blues(df_zdf)
    d_zdf = res_zdf.env_diagnostics_df.iloc[0]
    assert d_zdf["blue_status"] == "fallback_simple_mean"
    assert "insufficient_residual_df" in str(d_zdf["fallback_reason"])

    # 4. Partially missing Block + single Replicate (no complete multi-level blocking factor)
    df_noblk = pd.DataFrame(
        [
            {"Env": "E_NOBLK", "Experiment": "EXP1", "Replicate": 1, "Block": 1.0, "Hybrid": "H1", "Yield_Mg_ha": 10.0},
            {"Env": "E_NOBLK", "Experiment": "EXP1", "Replicate": 1, "Block": np.nan, "Hybrid": "H1", "Yield_Mg_ha": 12.0},
            {"Env": "E_NOBLK", "Experiment": "EXP1", "Replicate": 1, "Block": 2.0, "Hybrid": "H2", "Yield_Mg_ha": 14.0},
        ]
    )
    res_noblk = estimate_within_environment_blues(df_noblk)
    d_noblk = res_noblk.env_diagnostics_df.iloc[0]
    assert d_noblk["blue_status"] == "exact_simple_mean_no_blocking"
    assert bool(d_noblk["fallback_used"]) is False
    assert any("partially_missing:Block" in note for note in d_noblk["missing_or_partial_factors"])
    assert d_noblk["residual_df"] == 1
    assert d_noblk["residual_mse"] == pytest.approx(2.0)


def test_candidate_precision_weights_no_infinite_values() -> None:
    df = pd.DataFrame(
        {
            "Env": ["E1", "E1", "E1", "E1", "E1", "E1"],
            "Experiment": ["EXP1"] * 6,
            "Replicate": [1, 2, 3, 1, 2, 1],
            "Block": [1] * 6,
            "Hybrid": ["H_POS", "H_POS", "H_POS", "H_ZERO", "H_ZERO", "H_SINGLE"],
            "Yield_Mg_ha": [10.0, 12.0, 14.0, 9.0, 9.0, 11.0],
        }
    )
    agg = aggregate_env_hybrid_phenotypes(df).aggregated_df
    blue = estimate_within_environment_blues(df).blue_df
    w_df = compute_candidate_precision_weights(agg, blue_df=blue).set_index("Hybrid")

    # Zero infinite values across every numeric column
    for col in w_df.columns:
        if pd.api.types.is_numeric_dtype(w_df[col].dtype):
            assert not np.isinf(w_df[col].to_numpy(dtype=np.float64)).any()

    # H_POS: n=3, var=4.0, se=2/sqrt(3) => 1/se^2 = 3/4 = 0.75
    assert w_df.loc["H_POS", "weight_replicate_count"] == pytest.approx(3.0)
    assert w_df.loc["H_POS", "raw_inv_se2_defined"] == pytest.approx(0.75)

    # H_ZERO (zero variance) and H_SINGLE (n=1): raw_inv_se2_defined MUST be NaN (never Inf!)
    assert math.isnan(w_df.loc["H_ZERO", "raw_inv_se2_defined"])
    assert math.isnan(w_df.loc["H_SINGLE", "raw_inv_se2_defined"])

    # Pooled within-hybrid error variance in E1: ((3-1)*4.0 + (2-1)*0.0) / (2 + 1) = 8/3
    expected_pooled = 8.0 / 3.0
    assert w_df.loc["H_SINGLE", "env_pooled_error_var"] == pytest.approx(expected_pooled)
    assert w_df.loc["H_SINGLE", "weight_env_pooled_precision"] == pytest.approx(1.0 / expected_pooled)
    assert w_df.loc["H_POS", "weight_env_pooled_precision"] == pytest.approx(3.0 / expected_pooled)

    # Explicit positive variance floor enables finite inverse-variance weight on zero-variance group
    w_floored = compute_candidate_precision_weights(agg, min_variance_floor=0.25).set_index("Hybrid")
    assert w_floored.loc["H_ZERO", "raw_inv_se2_defined"] == pytest.approx(2.0 / 0.25)
    assert math.isnan(w_floored.loc["H_SINGLE", "raw_inv_se2_defined"])  # still n=1


def test_fold_isolation_and_separate_evaluation_target_construction() -> None:
    train_df = pd.DataFrame(
        [
            {"Env": "E_TR1", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 10.0},
            {"Env": "E_TR1", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H1", "Yield_Mg_ha": 12.0},
            {"Env": "E_TR1", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 14.0},
            {"Env": "E_TR1", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H2", "Yield_Mg_ha": 16.0},
        ]
    )
    eval_df_a = pd.DataFrame(
        [
            {"Env": "E_EV1", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H9", "Yield_Mg_ha": 11.0},
            {"Env": "E_EV1", "Experiment": "EXP1", "Replicate": 2, "Block": 1, "Hybrid": "H9", "Yield_Mg_ha": 13.0},
            {"Env": "E_EV1", "Experiment": "EXP1", "Replicate": 1, "Block": 1, "Hybrid": "H10", "Yield_Mg_ha": np.nan},
        ]
    )
    eval_df_b = eval_df_a.copy()
    eval_df_b.loc[0, "Yield_Mg_ha"] = 9999.0  # massive perturbation in held-out fold

    train_bundle_1 = prepare_training_phenotypes(train_df, include_blues=True)
    eval_targets_a = prepare_evaluation_targets(eval_df_a)
    train_bundle_2 = prepare_training_phenotypes(train_df, include_blues=True)
    eval_targets_b = prepare_evaluation_targets(eval_df_b)

    # Training bundle must be bit-for-bit unaffected by held-out evaluation data
    pd.testing.assert_frame_equal(train_bundle_1.aggregation.aggregated_df, train_bundle_2.aggregation.aggregated_df)
    assert train_bundle_1.blue is not None and train_bundle_2.blue is not None
    pd.testing.assert_frame_equal(train_bundle_1.blue.blue_df, train_bundle_2.blue.blue_df)
    pd.testing.assert_frame_equal(train_bundle_1.weights_df, train_bundle_2.weights_df)
    pd.testing.assert_frame_equal(
        train_bundle_1.mean_transforms.transformed_df, train_bundle_2.mean_transforms.transformed_df
    )
    assert train_bundle_1.blup_status["implemented_in_phase_4_2"] is False
    assert BLUP_DEFERRED_NOTES["status"] == "deferred_optional_experiment"

    # Evaluation targets exclude all-missing pair (H10) and do not contain training-side z-scores
    assert list(eval_targets_a.targets_df["Hybrid"]) == ["H9"]
    assert eval_targets_a.targets_df["yield_mean"].iloc[0] == pytest.approx(12.0)
    assert len(eval_targets_a.all_missing_groups_df) == 1
    assert "yield_env_standardized" not in eval_targets_a.targets_df.columns
    assert eval_targets_b.targets_df["yield_mean"].iloc[0] != eval_targets_a.targets_df["yield_mean"].iloc[0]
