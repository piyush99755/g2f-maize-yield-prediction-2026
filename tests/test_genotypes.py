"""Synthetic mathematical and engineering unit tests for Phase 4.3 genomic preprocessing.

Uses small hand-calculable synthetic fixtures only (zero real competition data).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.genotypes import (
    GenomicPreprocessor,
    GenomicPreprocessingError,
    VCFMarkerMetadata,
    audit_exact_hybrid_coverage,
    audit_parent_aware_feasibility,
    compute_additive_cross_grm,
    compute_additive_grm_diagonal,
    compute_dominance_cross_grm,
    compute_dominance_grm_diagonal,
    compute_marker_qc,
    compute_vanraden_additive_grm,
    compute_vitezica_dominance_grm,
    find_duplicate_hybrid_profiles,
    find_duplicate_marker_profiles,
    parse_vcf_2k_marker_metadata,
    validate_genotype_dosage_contract,
)
from src.data.loaders import MISSING_GENOTYPE_SENTINEL, Genotype2kData
from src.data.runtime_guard import ResourceConstraintError


def _make_geno(
    hybrid_ids: list[str],
    marker_ids: list[str],
    dosages: list[list[int]],
) -> Genotype2kData:
    arr = np.asarray(dosages, dtype=np.int8)
    return Genotype2kData(
        hybrid_ids=np.asarray(hybrid_ids, dtype=object),
        marker_ids=np.asarray(marker_ids, dtype=object),
        dosages_int8=arr,
        missing_sentinel=MISSING_GENOTYPE_SENTINEL,
        tassel_header_line1="<Numeric>",
        marker_header_token="<Marker>",
    )


def _make_vcf_meta(marker_ids: list[str], is_bi: list[bool], sample_ids: list[str]) -> VCFMarkerMetadata:
    return VCFMarkerMetadata(
        marker_ids=tuple(marker_ids),
        chromosomes=tuple(["1"] * len(marker_ids)),
        positions=tuple(100 * (i + 1) for i in range(len(marker_ids))),
        ref_alleles=tuple(["A"] * len(marker_ids)),
        alt_alleles=tuple(["G" if b else "G,T" for b in is_bi]),
        n_alt_alleles=tuple([1 if b else 2 for b in is_bi]),
        is_biallelic=tuple(is_bi),
        sample_ids=tuple(sample_ids),
    )


def test_dosage_validation_vcf_metadata_parser_and_no_mutation(tmp_path: Path) -> None:
    vcf_file = tmp_path / "mini.vcf"
    vcf_file.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tH1\tH2\n"
        "1\t100\tM1\tA\tG\t.\tPASS\t.\tGT\t0/0\t1/1\n"
        "2\t200\tM2\tC\tG,T\t.\tPASS\t.\tGT\t0/1\t1/2\n",
        encoding="utf-8",
    )
    meta = parse_vcf_2k_marker_metadata(vcf_file)
    assert meta.marker_ids == ("M1", "M2")
    assert meta.chromosomes == ("1", "2")
    assert meta.is_biallelic == (True, False)
    assert meta.n_alt_alleles == (1, 2)
    assert meta.sample_ids == ("H1", "H2")

    geno = _make_geno(["H1", "H2"], ["M1", "M2"], [[0, 1], [2, -1]])
    orig_copy = geno.dosages_int8.copy()
    rep = validate_genotype_dosage_contract(geno, vcf_metadata=meta)
    assert rep["unique_int8_values"] == [-1, 0, 1, 2]
    assert rep["vcf_alignment"]["n_biallelic_markers"] == 1
    assert rep["vcf_alignment"]["n_multiallelic_markers"] == 1
    assert rep["vcf_alignment"]["markers_exact_order_match"] is True
    np.testing.assert_array_equal(geno.dosages_int8, orig_copy)

    # Reject invalid token (e.g., 3)
    bad = _make_geno(["H1"], ["M1"], [[3]])
    with pytest.raises(GenomicPreprocessingError, match="Invalid int8"):
        validate_genotype_dosage_contract(bad)

    # Exact case-sensitive hybrid matching (no silent normalization)
    cov = audit_exact_hybrid_coverage(
        geno,
        historical_trait_hybrids=["H1", "h1", "MISSING_H"],
        valid_yield_hybrids=["H1"],
        test_template_hybrids=["H2"],
    )
    assert cov["historical_trait_all"]["n_matched_exact"] == 1
    assert cov["historical_trait_all"]["n_missing_exact"] == 2
    assert cov["historical_trait_all"]["n_case_only_mismatch_candidates"] == 1
    assert cov["active_test_template"]["coverage_pct"] == 100.0


def test_marker_qc_biallelic_maf_vs_multiallelic_monomorphic_all_missing() -> None:
    # M1 (biallelic): [0, 1, 2, -1] => n_obs=3, sum=3 => p=0.5, biallelic_maf=0.5, miss=0.25
    # M2 (multiallelic): [0, 0, 1, 0] => n_obs=4, sum=1 => p=0.125, biallelic_maf=NaN, collapsed_nonmajor=0.125
    # M3 (monomorphic): [2, 2, 2, -1] => p=1.0, var=0.0, monomorphic=True
    # M4 (all-missing): [-1, -1, -1, -1] => p=NaN, all_missing=True
    geno = _make_geno(
        ["H1", "H2", "H3", "H4"],
        ["M1", "M2", "M3", "M4"],
        [
            [0, 0, 2, -1],
            [1, 0, 2, -1],
            [2, 1, 2, -1],
            [-1, 0, -1, -1],
        ],
    )
    meta = _make_vcf_meta(["M1", "M2", "M3", "M4"], [True, False, True, True], ["H1", "H2", "H3", "H4"])
    qc = compute_marker_qc(geno, vcf_metadata=meta)
    mdf = qc.marker_df.set_index("marker_id")

    assert mdf.loc["M1", "allele_freq_p"] == pytest.approx(0.5)
    assert mdf.loc["M1", "biallelic_maf"] == pytest.approx(0.5)
    assert math.isnan(mdf.loc["M1", "collapsed_nonmajor_freq"])
    assert mdf.loc["M1", "missing_rate"] == pytest.approx(0.25)

    assert mdf.loc["M2", "allele_freq_p"] == pytest.approx(0.125)
    assert math.isnan(mdf.loc["M2", "biallelic_maf"])
    assert mdf.loc["M2", "collapsed_nonmajor_freq"] == pytest.approx(0.125)

    assert bool(mdf.loc["M3", "is_monomorphic"]) is True
    assert bool(mdf.loc["M4", "is_all_missing"]) is True
    assert qc.summary["hwe_filter_applied"] is False
    assert qc.summary["high_missing_hybrids_removed"] is False


def test_duplicate_marker_and_hybrid_profiles_preserve_missingness_and_reciprocals() -> None:
    # H1 and H2 have identical raw int8 profile; H3 has -1 instead of 0 (NOT duplicate of H1!)
    # M1 and M2 are identical columns
    geno = _make_geno(
        ["A/B", "B/A", "C/D"],
        ["M1", "M2", "M3"],
        [
            [0, 0, 2],
            [0, 0, 2],
            [-1, -1, 2],
        ],
    )
    d_m = find_duplicate_marker_profiles(geno.dosages_int8, geno.marker_ids)
    d_h = find_duplicate_hybrid_profiles(geno.dosages_int8, geno.hybrid_ids)
    assert d_m.n_duplicate_groups == 1 and d_m.groups == [["M1", "M2"]]
    assert d_h.n_duplicate_groups == 1 and d_h.groups == [["A/B", "B/A"]]


def test_fractional_imputation_dedup_and_strict_training_only_leakage_isolation() -> None:
    # Training hybrids: H1, H2, H3. Pass H1 three times to verify deduplication before freq calc!
    # M1 on unique [H1, H2, H3]: [0, 1, 2] -> p = 0.5, 2p = 1.0
    # M2 on unique [H1, H2, H3]: [0, 0, 1] -> p = 1/6, 2p = 1/3 (fractional!)
    # M3 all-missing in train -> MUST be excluded!
    geno_a = _make_geno(
        ["H1", "H2", "H3", "H_VAL"],
        ["M1", "M2", "M3"],
        [
            [0, 0, -1],
            [1, 0, -1],
            [2, 1, -1],
            [-1, -1, 2],  # held-out has missing M1, M2 and observed M3
        ],
    )
    # Perturb held-out hybrid wildly
    geno_b = _make_geno(
        ["H1", "H2", "H3", "H_VAL"],
        ["M1", "M2", "M3"],
        [
            [0, 0, -1],
            [1, 0, -1],
            [2, 1, -1],
            [2, 2, 0],
        ],
    )
    orig_a = geno_a.dosages_int8.copy()

    pp_a = GenomicPreprocessor(encoding_mode="centered").fit(geno_a, ["H1", "H1", "H1", "H2", "H3"])
    pp_b = GenomicPreprocessor(encoding_mode="centered").fit(geno_b, ["H1", "H2", "H3"])

    # Training-only state must be 100% invariant to held-out genotypes & duplicate phenotype IDs
    assert pp_a.state.n_input_hybrids_before_dedup == 5
    assert pp_a.state.n_training_hybrids_found == 3
    assert pp_a.state.retained_marker_ids == ("M1", "M2")
    assert pp_a.state.excluded_marker_counts["all_missing_in_train"] == 1
    np.testing.assert_allclose(pp_a.state.allele_freq_p, np.array([0.5, 1.0 / 6.0]))
    np.testing.assert_allclose(pp_a.state.allele_freq_p, pp_b.state.allele_freq_p)
    assert pp_a.state.vanraden_denom_c_a == pytest.approx(pp_b.state.vanraden_denom_c_a)

    # Fractional mean imputation in uncentered mode preserves observed dosages and float fractional 2p
    ids_u, x_unc = pp_a.transform_additive(geno_a, ["H1", "H_VAL"], encoding_mode="uncentered", dtype=np.float64)
    assert ids_u == ("H1", "H_VAL")
    assert x_unc.dtype == np.float64
    np.testing.assert_allclose(x_unc[0], [0.0, 0.0])  # observed preserved exactly
    np.testing.assert_allclose(x_unc[1], [1.0, 1.0 / 3.0])  # fractional 2p, NOT zero and NOT rounded int8!

    # Centered mode sets missing entries exactly to 0.0
    _, x_ctr = pp_a.transform_additive(geno_a, ["H1", "H_VAL"], encoding_mode="centered")
    np.testing.assert_allclose(x_ctr[0], [-1.0, -1.0 / 3.0])
    np.testing.assert_allclose(x_ctr[1], [0.0, 0.0])

    # Standardized mode divides by sqrt(2pq)
    _, x_std = pp_a.transform_additive(geno_a, ["H1", "H_VAL"], encoding_mode="standardized")
    s1 = math.sqrt(2.0 * 0.5 * 0.5)
    s2 = math.sqrt(2.0 * (1.0 / 6.0) * (5.0 / 6.0))
    np.testing.assert_allclose(x_std[0], [-1.0 / s1, (-1.0 / 3.0) / s2])
    np.testing.assert_allclose(x_std[1], [0.0, 0.0])

    # Raw caller array untouched
    np.testing.assert_array_equal(geno_a.dosages_int8, orig_a)

    # Reordered columns in transform genotype matrix align cleanly to frozen marker order
    geno_reord = _make_geno(["H1", "H_VAL"], ["M3", "M2", "M1"], [[-1, 0, 0], [2, -1, -1]])
    _, x_reord = pp_a.transform_additive(geno_reord, ["H1", "H_VAL"], encoding_mode="uncentered")
    np.testing.assert_allclose(x_reord, x_unc)


def test_vanraden_additive_grm_hand_calculated_and_cross_kernel_consistency() -> None:
    # Train: H1=[0, 2], H2=[1, 0], H3=[2, 1] -> p1=0.5, p2=0.5 => 2p=[1,1], c_A=2*(0.25+0.25)=1.0
    # W_tr = [[-1, 1], [0, -1], [1, 0]]
    # G_A = W_tr W_tr^T / 1.0 = [[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]
    # Pred: H_P=[2, -1] (missing M2!) -> W_pr = [[1, 0]]
    # G_cross = W_pr W_tr^T / 1.0 = [[-1, 0, 1]]
    geno = _make_geno(["H1", "H2", "H3", "H_P"], ["M1", "M2"], [[0, 2], [1, 0], [2, 1], [2, -1]])
    pp = GenomicPreprocessor(encoding_mode="centered").fit(geno, ["H1", "H2", "H3"])

    g_res = compute_vanraden_additive_grm(
        pp, geno, block_size=2, check_psd_eig=True, enforce_resource_guard=False
    )
    expected_g = np.array([[2.0, -1.0, -1.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    np.testing.assert_allclose(g_res.matrix, expected_g, atol=1e-12)
    assert g_res.diagnostics["max_symmetry_abs_error"] == 0.0
    assert g_res.diagnostics["is_psd_within_tol"] is True
    assert g_res.diagnostics["all_finite"] is True

    c_res = compute_additive_cross_grm(pp, geno, ["H_P"], block_size=1, enforce_resource_guard=False)
    np.testing.assert_allclose(c_res.matrix, np.array([[-1.0, 0.0, 1.0]]), atol=1e-12)

    # Diagonal matches full joint matrix constructed with frozen training params
    _, d_pr = compute_additive_grm_diagonal(pp, geno, ["H1", "H2", "H3", "H_P"])
    np.testing.assert_allclose(d_pr, np.array([2.0, 1.0, 1.0, 1.0]), atol=1e-12)

    # Joint frozen-training matrix equivalence
    _, w_all = pp.transform_additive(geno, ["H1", "H2", "H3", "H_P"], encoding_mode="centered")
    g_joint = (w_all @ w_all.T) / pp.state.vanraden_denom_c_a
    np.testing.assert_allclose(g_res.matrix, g_joint[:3, :3], atol=1e-12)
    np.testing.assert_allclose(c_res.matrix, g_joint[3:4, :3], atol=1e-12)
    np.testing.assert_allclose(d_pr, np.diag(g_joint), atol=1e-12)


def test_dominance_encoding_missing_handling_multiallelic_exclusion_and_vitezica_grm() -> None:
    # M1 (biallelic): H1=0, H2=1, H3=2, H_P=-1 (missing!) -> train p=0.5, q=0.5
    # M2 (multiallelic): MUST be excluded from dominance encoding!
    # Vitezica M1: 0->-2p^2=-0.5, 1->2pq=0.5, 2->-2q^2=-0.5, missing(-1)->0.0 (NOT 2pq=0.5 from mean-imputed additive 1.0!!)
    # c_D = (2pq)^2 = 0.25
    # D_tr = [[-0.5], [0.5], [-0.5]] => G_D = [[1, -1, 1], [-1, 1, -1], [1, -1, 1]]
    geno = _make_geno(["H1", "H2", "H3", "H_P"], ["M1", "M2"], [[0, 1], [1, 0], [2, 2], [-1, 1]])
    meta = _make_vcf_meta(["M1", "M2"], [True, False], ["H1", "H2", "H3", "H_P"])

    pp = GenomicPreprocessor(encoding_mode="centered", exclude_multiallelic_for_dominance=True).fit(
        geno, ["H1", "H2", "H3"], vcf_metadata=meta
    )
    assert pp.state.retained_marker_ids == ("M1", "M2")

    ids, dom_mkrs, d_vit = pp.transform_dominance(geno, ["H1", "H2", "H3", "H_P"], mode="vitezica")
    assert ids == ("H1", "H2", "H3", "H_P")
    assert dom_mkrs == ("M1",)  # M2 multiallelic excluded!
    np.testing.assert_allclose(d_vit[:, 0], [-0.5, 0.5, -0.5, 0.0], atol=1e-12)
    # Critical check: missing H_P MUST get 0.0 (E_HWE[D]), NOT +0.5 (which naive mean-imputed additive 2p=1.0 would give!)
    assert d_vit[3, 0] == pytest.approx(0.0)

    # Simple heterozygosity indicator: 0->0, 1->1, 2->0, missing(-1)->2pq=0.5
    _, _, d_het = pp.transform_dominance(geno, ["H1", "H2", "H3", "H_P"], mode="simple_het")
    np.testing.assert_allclose(d_het[:, 0], [0.0, 1.0, 0.0, 0.5], atol=1e-12)

    gd_res = compute_vitezica_dominance_grm(
        pp, geno, block_size=2, check_psd_eig=True, enforce_resource_guard=False
    )
    expected_gd = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]])
    np.testing.assert_allclose(gd_res.matrix, expected_gd, atol=1e-12)
    assert gd_res.n_markers_used == 1
    assert gd_res.diagnostics["is_psd_within_tol"] is True

    gd_cross = compute_dominance_cross_grm(pp, geno, ["H_P"], enforce_resource_guard=False)
    np.testing.assert_allclose(gd_cross.matrix, np.array([[0.0, 0.0, 0.0]]), atol=1e-12)

    _, gd_diag = compute_dominance_grm_diagonal(pp, geno, ["H1", "H_P"])
    np.testing.assert_allclose(gd_diag, np.array([1.0, 0.0]), atol=1e-12)


def test_grm_resource_guard_rejection_parent_audit_and_phenotype_ram_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.genotypes as geno_mod
    import src.data.phenotype_audit as pa_mod
    import inspect

    # Confirm Phase 4.2A updated phenotype_audit default RAM estimate >= 550 MiB
    sig = inspect.signature(pa_mod.run_phenotype_and_blue_audit)
    assert sig.parameters["estimated_peak_ram_mb"].default == 550.0

    # Mock check_resource_budget raising ResourceConstraintError on oversized GRM request
    def _deny(**kwargs):  # type: ignore[no-untyped-def]
        raise ResourceConstraintError("Simulated RAM guard rejection")

    monkeypatch.setattr(geno_mod, "check_resource_budget", _deny)
    geno = _make_geno(["H1", "H2"], ["M1", "M2"], [[0, 1], [2, 0]])
    pp = GenomicPreprocessor().fit(geno, ["H1", "H2"])
    with pytest.raises(ResourceConstraintError, match="Simulated RAM guard rejection"):
        compute_vanraden_additive_grm(pp, geno, enforce_resource_guard=True)

    # Parent-aware & reciprocal-cross feasibility audit (read-only)
    trait_df = pd.DataFrame(
        {
            "Hybrid": ["P1/P2", "P2/P1", "P3/P4"],
            "Hybrid_Parent1": ["P1", "P2", "P3"],
            "Hybrid_Parent2": ["P2", "P1", "P4"],
        }
    )
    pa = audit_parent_aware_feasibility(
        trait_df,
        test_hybrid_ids=["P1/P5", "P1/P3", "P9/P8", "NON_SLASH"],
        genotype_hybrid_ids=["P1/P2", "P2/P1", "P3/P4"],
    )
    assert pa["n_unique_historical_parent_ids"] == 4
    assert pa["n_reciprocal_parent_pairs_in_trait"] == 1
    assert pa["n_slash_reciprocal_pairs_in_genotype"] == 1
    assert pa["test_hybrid_parent_overlap_diagnostic"] == {
        "n_test_hybrids": 4,
        "both_parents_in_historical_trait": 1,
        "one_parent_in_historical_trait": 1,
        "zero_parents_in_historical_trait": 1,
        "unparseable_non_slash_ids": 1,
    }
