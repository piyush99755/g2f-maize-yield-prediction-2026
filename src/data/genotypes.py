"""Leakage-safe genotype preprocessing, marker QC, and genomic relationship kernels.

Implements Phase 4.3 genomic utilities for the G2F Maize Yield Prediction 2026 pipeline
using existing NumPy, SciPy, and Pandas dependencies only, with compact raw ``int8``
dosage storage (``0, 1, 2`` valid; ``-1`` explicit missing sentinel) and zero mutation
of caller-supplied arrays.

Key scientific & leakage-prevention guarantees:
  - Exact case-sensitive hybrid identifier matching (never silently normalizes names or
    merges reciprocal crosses ``A/B`` vs. ``B/A``).
  - No Hardy-Weinberg equilibrium (HWE) filtering (inappropriate for structured F1
    hybrid maize breeding panels).
  - Explicit separation of conventional biallelic MAF from collapsed non-major-allele
    frequency at confirmed multiallelic markers (derived from ``2kSites.vcf``).
  - Deduplication of training hybrid identifiers before estimating allele frequencies so
    heavily replicated check phenotypes never overweight genetic frequency estimation.
  - Strict inductive fit/transform isolation: allele frequencies, imputation values
    (``2p`` fractional float), retained marker indices/ordering, centering/scaling
    parameters, and GRM denominators (``c_A``, ``c_D``) are fitted exclusively on
    training hybrids and frozen for validation/testing hybrids.
  - VanRaden (2008) Method 1 additive GRM & cross-kernels without independently
    recentering prediction genotypes.
  - Vitezica, Varona & Legarra (2013) orthogonal frequency-adjusted dominance encoding
    (excluding confirmed multiallelic markers by default) with explicit HWE expected
    dominance handling for missing SNPs (never inferred from mean-imputed additive
    dosages), kept strictly independent from the additive kernel.
  - Zero variance-component estimation, zero model training, zero persistent kernel
    caching, and zero dense plot-level or Env-Hybrid-level covariance matrices.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd

from src.data.loaders import MISSING_GENOTYPE_SENTINEL, Genotype2kData
from src.data.runtime_guard import check_resource_budget, load_runtime_config

VALID_ENCODINGS = ("uncentered", "centered", "standardized")
VALID_DOMINANCE_MODES = ("vitezica", "simple_het")


class GenomicPreprocessingError(RuntimeError):
    """Raised on invalid genotype contracts, unfitted transforms, or unstable scaling."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VCFMarkerMetadata:
    """Fixed-field marker metadata stream-parsed from the small 2k VCF."""

    marker_ids: tuple[str, ...]
    chromosomes: tuple[str, ...]
    positions: tuple[int, ...]
    ref_alleles: tuple[str, ...]
    alt_alleles: tuple[str, ...]
    n_alt_alleles: tuple[int, ...]
    is_biallelic: tuple[bool, ...]
    sample_ids: tuple[str, ...]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "marker_id": list(self.marker_ids),
                "chrom": list(self.chromosomes),
                "pos": list(self.positions),
                "ref": list(self.ref_alleles),
                "alt": list(self.alt_alleles),
                "n_alt": list(self.n_alt_alleles),
                "is_biallelic": list(self.is_biallelic),
            }
        )


@dataclass
class DuplicateProfileReport:
    """Duplicate row or column profile diagnostics on raw int8 dosages (missing preserved)."""

    entity: str
    n_total: int
    n_unique_profiles: int
    n_duplicate_groups: int
    n_entities_in_duplicate_groups: int
    groups: list[list[str]] = field(default_factory=list)


@dataclass
class MarkerQCReport:
    """Per-marker and per-hybrid quality-control diagnostics."""

    marker_df: pd.DataFrame
    hybrid_df: pd.DataFrame
    duplicate_markers: DuplicateProfileReport
    duplicate_hybrids: DuplicateProfileReport
    summary: dict[str, Any]


@dataclass(frozen=True)
class FittedGenomicPreprocessor:
    """Immutable fitted state for inductive genotype preprocessing and GRM construction."""

    training_hybrid_ids: tuple[str, ...]
    retained_marker_ids: tuple[str, ...]
    retained_marker_indices: np.ndarray  # int64 indices into source Genotype2kData columns
    chromosomes: tuple[str | None, ...]
    is_biallelic: np.ndarray  # bool array (True/False; assumes True only if VCF absent & flagged)
    vcf_biallelic_confirmed: bool
    allele_freq_p: np.ndarray  # float64 (p_j in [0, 1]) on retained markers
    imputation_dosage_2p: np.ndarray  # float64 (2 * p_j)
    additive_center: np.ndarray  # float64 (2 * p_j for centered/standardized, 0 for uncentered)
    additive_scale: np.ndarray  # float64 (sqrt(2pq) for standardized, 1 otherwise)
    vanraden_denom_c_a: float  # 2 * sum_{j in M} p_j (1 - p_j)
    dominance_marker_mask: np.ndarray  # bool mask over retained markers (biallelic & 0 < p < 1)
    dominance_denom_c_d: float  # 4 * sum_{j in M_dom} p_j^2 (1 - p_j)^2
    encoding_mode: str
    standardize_method: str
    max_marker_missing_rate: float | None
    min_maf: float | None
    exclude_monomorphic: bool
    exclude_all_missing: bool
    exclude_multiallelic_for_dominance: bool
    excluded_marker_counts: dict[str, int]
    n_input_hybrids_before_dedup: int
    n_training_hybrids_found: int
    n_training_hybrids_missing_genotype: int
    hwe_filter_applied: bool = False


@dataclass
class GenomicKernelResult:
    """Symmetric training GRM or rectangular prediction-by-training cross-kernel."""

    kernel_type: str
    row_hybrid_ids: tuple[str, ...]
    col_hybrid_ids: tuple[str, ...]
    matrix: np.ndarray
    denominator: float
    n_markers_used: int
    is_square_symmetric_expected: bool
    diagnostics: dict[str, Any]


# ---------------------------------------------------------------------------
# 1. Small VCF fixed-field metadata parser (streaming, zero genotype parsing)
# ---------------------------------------------------------------------------


def parse_vcf_2k_marker_metadata(vcf_path: Path) -> VCFMarkerMetadata:
    """Stream-parse fixed metadata columns (CHROM, POS, ID, REF, ALT) from 2k VCF.

    Reads sample IDs from ``#CHROM`` and variant metadata from the first five tab-separated
    fields only—never loads genotype strings into memory.
    """
    if not vcf_path.is_file():
        raise FileNotFoundError(f"VCF file not found: {vcf_path}")

    marker_ids: list[str] = []
    chroms: list[str] = []
    positions: list[int] = []
    refs: list[str] = []
    alts: list[str] = []
    n_alts: list[int] = []
    is_bi: list[bool] = []
    sample_ids: list[str] = []
    saw_header = False

    with vcf_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            if raw_line.startswith("##"):
                continue
            if raw_line.startswith("#CHROM"):
                cols = raw_line.rstrip("\r\n").split("\t")
                if len(cols) < 9 or cols[0] != "#CHROM" or cols[2] != "ID" or cols[4] != "ALT":
                    raise GenomicPreprocessingError(f"Unexpected VCF header line at line {line_no}: {cols[:9]}")
                sample_ids = cols[9:]
                saw_header = True
                continue
            stripped = raw_line.rstrip("\r\n")
            if not stripped:
                continue
            parts = stripped.split("\t", 5)
            if len(parts) < 5:
                raise GenomicPreprocessingError(f"Line {line_no}: expected >= 5 tab-separated VCF fields.")
            chrom, pos_s, vid, ref, alt = parts[0], parts[1], parts[2], parts[3], parts[4]
            alt_tokens = [a.strip() for a in alt.split(",") if a.strip() and a.strip() != "."]
            marker_ids.append(vid)
            chroms.append(chrom)
            positions.append(int(pos_s))
            refs.append(ref)
            alts.append(alt)
            n_alts.append(len(alt_tokens))
            is_bi.append(len(alt_tokens) == 1)

    if not saw_header:
        raise GenomicPreprocessingError(f"VCF file missing '#CHROM' header line: {vcf_path}")
    if len(set(marker_ids)) != len(marker_ids):
        raise GenomicPreprocessingError("Duplicate variant IDs detected in VCF metadata.")
    if len(set(sample_ids)) != len(sample_ids):
        raise GenomicPreprocessingError("Duplicate sample IDs detected in VCF header.")

    return VCFMarkerMetadata(
        marker_ids=tuple(marker_ids),
        chromosomes=tuple(chroms),
        positions=tuple(positions),
        ref_alleles=tuple(refs),
        alt_alleles=tuple(alts),
        n_alt_alleles=tuple(n_alts),
        is_biallelic=tuple(is_bi),
        sample_ids=tuple(sample_ids),
    )


# ---------------------------------------------------------------------------
# 2. Dosage, identity, and cross-dataset alignment validation
# ---------------------------------------------------------------------------


def validate_genotype_dosage_contract(
    geno_data: Genotype2kData,
    *,
    vcf_metadata: VCFMarkerMetadata | None = None,
) -> dict[str, Any]:
    """Validate unique IDs, compact int8 dtype, allowed tokens {0,1,2,-1}, and optional VCF alignment."""
    dos = geno_data.dosages_int8
    if dos.ndim != 2:
        raise GenomicPreprocessingError(f"Genotype dosages must be 2D, got shape {dos.shape}.")
    if dos.dtype != np.int8:
        raise GenomicPreprocessingError(f"Genotype dosages must have dtype int8, got {dos.dtype}.")
    n_hyb, n_mkr = dos.shape
    hyb_list = [str(h) for h in geno_data.hybrid_ids]
    mkr_list = [str(m) for m in geno_data.marker_ids]

    if len(hyb_list) != n_hyb or len(mkr_list) != n_mkr:
        raise GenomicPreprocessingError("Genotype identifier length mismatch with matrix shape.")
    if len(set(hyb_list)) != n_hyb:
        raise GenomicPreprocessingError("Duplicate hybrid identifiers detected in genotype matrix.")
    if len(set(mkr_list)) != n_mkr:
        raise GenomicPreprocessingError("Duplicate marker identifiers detected in genotype matrix.")
    if int(geno_data.missing_sentinel) != int(MISSING_GENOTYPE_SENTINEL):
        raise GenomicPreprocessingError(
            f"Expected missing sentinel {int(MISSING_GENOTYPE_SENTINEL)}, got {int(geno_data.missing_sentinel)}."
        )

    # Exact token check via vectorized boolean mask (zero extra matrix copy)
    unique_vals = sorted(int(v) for v in np.unique(dos).tolist())
    allowed = {-1, 0, 1, 2}
    bad_vals = [v for v in unique_vals if v not in allowed]
    if bad_vals:
        raise GenomicPreprocessingError(f"Invalid int8 genotype dosage values detected: {bad_vals}")

    n_missing = int(np.sum(dos == MISSING_GENOTYPE_SENTINEL))
    n_cells = int(dos.size)
    counts = {
        "dosage_0": int(np.sum(dos == 0)),
        "dosage_1": int(np.sum(dos == 1)),
        "dosage_2": int(np.sum(dos == 2)),
        "missing_sentinel_minus1": n_missing,
    }

    vcf_check: dict[str, Any] = {"vcf_provided": vcf_metadata is not None}
    if vcf_metadata is not None:
        mkr_exact_order = tuple(mkr_list) == vcf_metadata.marker_ids
        mkr_set_equal = set(mkr_list) == set(vcf_metadata.marker_ids)
        sample_exact_order = tuple(hyb_list) == vcf_metadata.sample_ids
        sample_set_equal = set(hyb_list) == set(vcf_metadata.sample_ids)
        if not mkr_set_equal:
            missing_in_vcf = len(set(mkr_list) - set(vcf_metadata.marker_ids))
            missing_in_num = len(set(vcf_metadata.marker_ids) - set(mkr_list))
            raise GenomicPreprocessingError(
                f"Numeric-to-VCF marker mismatch: missing_in_vcf={missing_in_vcf}, missing_in_num={missing_in_num}"
            )
        vcf_check.update(
            {
                "markers_exact_order_match": mkr_exact_order,
                "markers_set_equal": mkr_set_equal,
                "samples_exact_order_match": sample_exact_order,
                "samples_set_equal": sample_set_equal,
                "n_biallelic_markers": int(sum(vcf_metadata.is_biallelic)),
                "n_multiallelic_markers": int(len(vcf_metadata.is_biallelic) - sum(vcf_metadata.is_biallelic)),
                "n_chromosomes": int(len(set(vcf_metadata.chromosomes))),
            }
        )

    return {
        "n_hybrids": n_hyb,
        "n_markers": n_mkr,
        "n_cells": n_cells,
        "unique_int8_values": unique_vals,
        "value_counts": counts,
        "missing_rate": float(n_missing / n_cells) if n_cells else 0.0,
        "memory_mb_int8": round(dos.nbytes / (1024 * 1024), 4),
        "vcf_alignment": vcf_check,
    }


def audit_exact_hybrid_coverage(
    geno_data: Genotype2kData,
    *,
    historical_trait_hybrids: Iterable[str],
    valid_yield_hybrids: Iterable[str] | None = None,
    test_template_hybrids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Audit exact case-sensitive hybrid identifier coverage (no silent normalization)."""
    geno_set = set(str(h) for h in geno_data.hybrid_ids)
    geno_lower_map: dict[str, list[str]] = {}
    for h in geno_set:
        geno_lower_map.setdefault(h.lower(), []).append(h)

    def _audit_set(label: str, items: Iterable[str]) -> dict[str, Any]:
        s = set(str(x) for x in items)
        matched = s & geno_set
        missing = sorted(s - geno_set)
        case_only_candidates = [
            {"id": m, "geno_case_variants": geno_lower_map[m.lower()]}
            for m in missing
            if m.lower() in geno_lower_map
        ]
        return {
            "label": label,
            "n_unique": len(s),
            "n_matched_exact": len(matched),
            "n_missing_exact": len(missing),
            "coverage_pct": round(100.0 * len(matched) / len(s), 2) if s else 0.0,
            "n_case_only_mismatch_candidates": len(case_only_candidates),
            "missing_ids_sample": missing[:20],
            "case_only_candidates_sample": case_only_candidates[:20],
        }

    out: dict[str, Any] = {
        "matching_policy": "exact_case_sensitive_no_normalization",
        "reciprocal_crosses_merged": False,
        "historical_trait_all": _audit_set("historical_trait_all", historical_trait_hybrids),
    }
    if valid_yield_hybrids is not None:
        out["historical_trait_valid_yield"] = _audit_set(
            "historical_trait_valid_yield", valid_yield_hybrids
        )
    if test_template_hybrids is not None:
        out["active_test_template"] = _audit_set("active_test_template", test_template_hybrids)
    return out


# ---------------------------------------------------------------------------
# 3. Duplicate profile & marker QC diagnostics
# ---------------------------------------------------------------------------


def _find_duplicate_profiles_along_axis(
    matrix_int8: np.ndarray,
    ids: tuple[str, ...],
    *,
    axis: int,
    entity: str,
) -> DuplicateProfileReport:
    """Detect exact duplicate int8 profiles (missing sentinel -1 preserved verbatim)."""
    buckets: dict[bytes, list[int]] = {}
    n_total = len(ids)

    if axis == 0:
        for i in range(n_total):
            digest = hashlib.blake2b(matrix_int8[i].tobytes(), digest_size=16).digest()
            buckets.setdefault(digest, []).append(i)
    elif axis == 1:
        for j in range(n_total):
            col_bytes = np.ascontiguousarray(matrix_int8[:, j]).tobytes()
            digest = hashlib.blake2b(col_bytes, digest_size=16).digest()
            buckets.setdefault(digest, []).append(j)
    else:
        raise ValueError(f"axis must be 0 or 1, got {axis}")

    dup_groups: list[list[str]] = []
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        # Verify exact array equality to eliminate even theoretical hash collisions
        subgroups: list[list[int]] = []
        for idx in idxs:
            placed = False
            for sg in subgroups:
                ref = sg[0]
                eq = (
                    np.array_equal(matrix_int8[idx], matrix_int8[ref])
                    if axis == 0
                    else np.array_equal(matrix_int8[:, idx], matrix_int8[:, ref])
                )
                if eq:
                    sg.append(idx)
                    placed = True
                    break
            if not placed:
                subgroups.append([idx])
        for sg in subgroups:
            if len(sg) >= 2:
                dup_groups.append(sorted(ids[k] for k in sg))

    dup_groups.sort(key=lambda g: (g[0], len(g)))
    n_entities_in_dups = sum(len(g) for g in dup_groups)
    n_unique_profiles = n_total - sum(len(g) - 1 for g in dup_groups)

    return DuplicateProfileReport(
        entity=entity,
        n_total=n_total,
        n_unique_profiles=n_unique_profiles,
        n_duplicate_groups=len(dup_groups),
        n_entities_in_duplicate_groups=n_entities_in_dups,
        groups=dup_groups,
    )


def find_duplicate_marker_profiles(
    dosages_int8: np.ndarray,
    marker_ids: Iterable[str],
) -> DuplicateProfileReport:
    """Identify markers with identical raw int8 profiles (including missingness pattern)."""
    return _find_duplicate_profiles_along_axis(
        dosages_int8, tuple(str(m) for m in marker_ids), axis=1, entity="marker"
    )


def find_duplicate_hybrid_profiles(
    dosages_int8: np.ndarray,
    hybrid_ids: Iterable[str],
) -> DuplicateProfileReport:
    """Identify hybrids with identical selected SNP profiles (do NOT equate with full-genome identity)."""
    return _find_duplicate_profiles_along_axis(
        dosages_int8, tuple(str(h) for h in hybrid_ids), axis=0, entity="hybrid"
    )


def _select_deduplicated_rows(
    geno_data: Genotype2kData,
    hybrid_ids: Iterable[str],
) -> tuple[list[str], np.ndarray, int, int]:
    """Map caller hybrid IDs (deduplicated, preserving first-seen order) to genotype row indices."""
    id_to_row = {str(h): idx for idx, h in enumerate(geno_data.hybrid_ids)}
    raw_list = [str(h) for h in hybrid_ids]
    n_before = len(raw_list)

    seen: set[str] = set()
    found_ids: list[str] = []
    found_rows: list[int] = []
    n_missing = 0
    for h in raw_list:
        if h in seen:
            continue
        seen.add(h)
        if h in id_to_row:
            found_ids.append(h)
            found_rows.append(id_to_row[h])
        else:
            n_missing += 1

    if not found_rows:
        raise GenomicPreprocessingError("Zero requested hybrid identifiers matched the genotype matrix.")
    return found_ids, np.asarray(found_rows, dtype=np.int64), n_before, n_missing


def compute_marker_qc(
    geno_data: Genotype2kData,
    *,
    hybrid_ids: Iterable[str] | None = None,
    vcf_metadata: VCFMarkerMetadata | None = None,
    compute_duplicates: bool = True,
) -> MarkerQCReport:
    """Compute fold-local marker & hybrid QC diagnostics on compact int8 dosages.

    Explicitly separates:
      - ``biallelic_maf``: conventional minor allele frequency ``min(p, 1-p)`` for
        confirmed biallelic markers only (``NaN`` for confirmed multiallelic markers).
      - ``collapsed_nonmajor_freq``: ``1 - max(p, 1-p)`` for multiallelic sites where
        the numeric encoding collapses alternate alleles (``NaN`` for biallelic sites).
      - Does NOT perform HWE filtering and does NOT remove high-missingness hybrids.
    """
    dos_full = geno_data.dosages_int8
    if hybrid_ids is None:
        sel_ids = [str(h) for h in geno_data.hybrid_ids]
        row_idx = np.arange(dos_full.shape[0], dtype=np.int64)
        n_before = len(sel_ids)
        n_missing_hyb = 0
    else:
        sel_ids, row_idx, n_before, n_missing_hyb = _select_deduplicated_rows(geno_data, hybrid_ids)

    sub = dos_full[row_idx]  # copy for read-only stats
    n_hyb, n_mkr = sub.shape
    missing_sentinel = geno_data.missing_sentinel

    # Map optional VCF metadata by exact marker ID
    chrom_list: list[str | None] = [None] * n_mkr
    n_alt_arr = np.full(n_mkr, np.nan, dtype=np.float64)
    is_bi_arr = np.ones(n_mkr, dtype=bool)
    vcf_confirmed = vcf_metadata is not None
    if vcf_metadata is not None:
        vcf_map = {
            vid: (ch, na, bi)
            for vid, ch, na, bi in zip(
                vcf_metadata.marker_ids,
                vcf_metadata.chromosomes,
                vcf_metadata.n_alt_alleles,
                vcf_metadata.is_biallelic,
            )
        }
        for j, m_id in enumerate(geno_data.marker_ids):
            entry = vcf_map.get(str(m_id))
            if entry is None:
                raise GenomicPreprocessingError(f"Marker {str(m_id)!r} missing from supplied VCF metadata.")
            chrom_list[j], n_alt_arr[j], is_bi_arr[j] = entry

    obs_mask = sub != missing_sentinel
    n_obs = obs_mask.sum(axis=0).astype(np.int64)
    n_miss = n_hyb - n_obs
    miss_rate = n_miss.astype(np.float64) / float(n_hyb) if n_hyb > 0 else np.full(n_mkr, np.nan)

    # Sum observed int8 dosages (0, 1, 2) safely in float64
    dos_zeroed = np.where(obs_mask, sub, 0).astype(np.float64)
    sum_d = dos_zeroed.sum(axis=0)
    all_missing = n_obs == 0

    allele_p = np.full(n_mkr, np.nan, dtype=np.float64)
    valid_m = ~all_missing
    allele_p[valid_m] = sum_d[valid_m] / (2.0 * n_obs[valid_m].astype(np.float64))

    # Observed sample variance (ddof=1) on valid dosage values; NaN if n_obs < 2
    mean_d = np.where(valid_m, 2.0 * allele_p, 0.0)
    sq_diff = np.where(obs_mask, (sub.astype(np.float64) - mean_d[None, :]) ** 2, 0.0).sum(axis=0)
    marker_var = np.full(n_mkr, np.nan, dtype=np.float64)
    var_ok = n_obs >= 2
    marker_var[var_ok] = sq_diff[var_ok] / (n_obs[var_ok].astype(np.float64) - 1.0)

    # Monomorphic: observed values all identical (either variance == 0 or n_obs == 1)
    monomorphic = np.zeros(n_mkr, dtype=bool)
    monomorphic[var_ok] = marker_var[var_ok] == 0.0
    monomorphic[n_obs == 1] = True

    # Separate biallelic MAF vs. multiallelic collapsed non-major-allele frequency
    folded_freq = np.where(valid_m, np.minimum(allele_p, 1.0 - allele_p), np.nan)
    biallelic_maf = np.where(is_bi_arr, folded_freq, np.nan)
    collapsed_nonmajor = np.where(~is_bi_arr, folded_freq, np.nan)

    # Observed heterozygosity (dosage == 1 among observed calls) — diagnostic only
    het_count = (sub == 1).sum(axis=0).astype(np.int64)
    obs_het_rate = np.full(n_mkr, np.nan, dtype=np.float64)
    obs_het_rate[valid_m] = het_count[valid_m].astype(np.float64) / n_obs[valid_m].astype(np.float64)

    marker_df = pd.DataFrame(
        {
            "marker_id": [str(m) for m in geno_data.marker_ids],
            "chrom": chrom_list,
            "n_alt_vcf": n_alt_arr,
            "is_biallelic": is_bi_arr,
            "vcf_biallelic_confirmed": vcf_confirmed,
            "n_hybrids_total": n_hyb,
            "n_obs": n_obs,
            "n_missing": n_miss,
            "missing_rate": miss_rate,
            "allele_freq_p": allele_p,
            "biallelic_maf": biallelic_maf,
            "collapsed_nonmajor_freq": collapsed_nonmajor,
            "observed_variance": marker_var,
            "observed_het_rate": obs_het_rate,
            "is_all_missing": all_missing,
            "is_monomorphic": monomorphic,
        }
    )

    # Per-hybrid missingness & heterozygosity diagnostics (NO automatic hybrid removal)
    hyb_obs = obs_mask.sum(axis=1).astype(np.int64)
    hyb_miss = n_mkr - hyb_obs
    hyb_het = (sub == 1).sum(axis=1).astype(np.int64)
    hyb_obs_het_rate = np.where(hyb_obs > 0, hyb_het.astype(np.float64) / np.maximum(hyb_obs, 1), np.nan)
    hybrid_df = pd.DataFrame(
        {
            "hybrid_id": sel_ids,
            "n_markers_total": n_mkr,
            "n_obs": hyb_obs,
            "n_missing": hyb_miss,
            "missing_rate": hyb_miss.astype(np.float64) / float(n_mkr) if n_mkr > 0 else np.nan,
            "observed_het_rate": hyb_obs_het_rate,
            "is_all_missing_hybrid": hyb_obs == 0,
        }
    )

    if compute_duplicates:
        dup_markers = find_duplicate_marker_profiles(sub, geno_data.marker_ids)
        dup_hybrids = find_duplicate_hybrid_profiles(sub, sel_ids)
    else:
        dup_markers = DuplicateProfileReport("marker", n_mkr, n_mkr, 0, 0, [])
        dup_hybrids = DuplicateProfileReport("hybrid", n_hyb, n_hyb, 0, 0, [])

    bi_maf_valid = biallelic_maf[np.isfinite(biallelic_maf)]
    summary: dict[str, Any] = {
        "n_hybrids_input_before_dedup": int(n_before),
        "n_hybrids_deduplicated_used": int(n_hyb),
        "n_hybrids_missing_from_geno": int(n_missing_hyb),
        "n_markers": int(n_mkr),
        "vcf_biallelic_confirmed": bool(vcf_confirmed),
        "n_biallelic_markers": int(np.sum(is_bi_arr)),
        "n_multiallelic_markers": int(np.sum(~is_bi_arr)),
        "n_all_missing_markers": int(np.sum(all_missing)),
        "n_monomorphic_markers": int(np.sum(monomorphic)),
        "marker_missing_rate_mean": float(np.nanmean(miss_rate)) if n_mkr else None,
        "marker_missing_rate_max": float(np.nanmax(miss_rate)) if n_mkr else None,
        "hybrid_missing_rate_mean": float(hybrid_df["missing_rate"].mean()) if n_hyb else None,
        "hybrid_missing_rate_max": float(hybrid_df["missing_rate"].max()) if n_hyb else None,
        "n_all_missing_hybrids": int(hybrid_df["is_all_missing_hybrid"].sum()) if n_hyb else 0,
        "biallelic_maf_min": float(np.min(bi_maf_valid)) if len(bi_maf_valid) else None,
        "biallelic_maf_median": float(np.median(bi_maf_valid)) if len(bi_maf_valid) else None,
        "duplicate_marker_groups": dup_markers.n_duplicate_groups,
        "duplicate_markers_in_groups": dup_markers.n_entities_in_duplicate_groups,
        "duplicate_hybrid_groups": dup_hybrids.n_duplicate_groups,
        "duplicate_hybrids_in_groups": dup_hybrids.n_entities_in_duplicate_groups,
        "hwe_filter_applied": False,
        "high_missing_hybrids_removed": False,
    }

    return MarkerQCReport(
        marker_df=marker_df,
        hybrid_df=hybrid_df,
        duplicate_markers=dup_markers,
        duplicate_hybrids=dup_hybrids,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 4. Leakage-safe inductive GenomicPreprocessor (fit / transform)
# ---------------------------------------------------------------------------


class GenomicPreprocessor:
    """Inductive fold-local genomic preprocessor fitting all parameters on training hybrids only.

    Workflow:
      1. ``fit(geno_data, train_hybrid_ids, vcf_metadata=...)`` deduplicates training hybrid IDs,
         computes marker QC, estimates training-only allele frequencies ``p_j``, builds frozen
         retained marker index/order, computes fractional imputation dosages ``2p_j``, and
         freezes centering/scaling parameters plus VanRaden & Vitezica denominators ``c_A``/``c_D``.
      2. ``transform_additive(geno_data, hybrid_ids, ...)`` applies frozen training statistics
         unchanged to training, validation, or testing hybrids without mutating raw arrays.
      3. ``transform_dominance(geno_data, hybrid_ids, mode=...)`` applies frozen biallelic
         dominance encoding (``vitezica`` or ``simple_het``) using explicit HWE expected
         dominance for missing SNPs—never inferred from mean-imputed additive dosages.
    """

    def __init__(
        self,
        *,
        max_marker_missing_rate: float | None = None,
        min_maf: float | None = None,
        exclude_monomorphic: bool = True,
        exclude_all_missing: bool = True,
        exclude_multiallelic_for_dominance: bool = True,
        biallelic_only_additive: bool = False,
        encoding_mode: Literal["uncentered", "centered", "standardized"] = "centered",
        standardize_method: Literal["binomial_2pq", "sample_std"] = "binomial_2pq",
        std_tol: float = 1e-12,
    ) -> None:
        if encoding_mode not in VALID_ENCODINGS:
            raise ValueError(f"encoding_mode must be one of {VALID_ENCODINGS}, got {encoding_mode!r}")
        if standardize_method not in ("binomial_2pq", "sample_std"):
            raise ValueError(
                f"standardize_method must be 'binomial_2pq' or 'sample_std', got {standardize_method!r}"
            )
        if max_marker_missing_rate is not None and not (0.0 <= max_marker_missing_rate <= 1.0):
            raise ValueError("max_marker_missing_rate must be in [0.0, 1.0].")
        if min_maf is not None and not (0.0 <= min_maf <= 0.5):
            raise ValueError("min_maf must be in [0.0, 0.5].")
        if std_tol <= 0.0:
            raise ValueError("std_tol must be strictly positive.")

        self.max_marker_missing_rate = max_marker_missing_rate
        self.min_maf = min_maf
        self.exclude_monomorphic = exclude_monomorphic
        self.exclude_all_missing = exclude_all_missing
        self.exclude_multiallelic_for_dominance = exclude_multiallelic_for_dominance
        self.biallelic_only_additive = biallelic_only_additive
        self.encoding_mode = encoding_mode
        self.standardize_method = standardize_method
        self.std_tol = std_tol
        self._state: FittedGenomicPreprocessor | None = None

    @property
    def state(self) -> FittedGenomicPreprocessor:
        if self._state is None:
            raise GenomicPreprocessingError("GenomicPreprocessor has not been fitted yet.")
        return self._state

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    def fit(
        self,
        geno_data: Genotype2kData,
        train_hybrid_ids: Iterable[str],
        *,
        vcf_metadata: VCFMarkerMetadata | None = None,
    ) -> GenomicPreprocessor:
        """Fit marker eligibility and all statistics strictly on deduplicated training hybrids."""
        if self.biallelic_only_additive and vcf_metadata is None:
            raise GenomicPreprocessingError(
                "biallelic_only_additive=True requires confirmed VCF marker metadata."
            )
        train_ids, train_rows, n_before, n_missing_hyb = _select_deduplicated_rows(
            geno_data, train_hybrid_ids
        )
        qc = compute_marker_qc(
            geno_data,
            hybrid_ids=train_ids,
            vcf_metadata=vcf_metadata,
            compute_duplicates=False,
        )
        mdf = qc.marker_df

        n_mkr = len(mdf)
        keep = np.ones(n_mkr, dtype=bool)
        excluded_counts: dict[str, int] = {
            "non_biallelic_additive": 0,
            "all_missing_in_train": 0,
            "monomorphic_in_train": 0,
            "exceeds_max_missing_rate": 0,
            "below_min_maf": 0,
            "zero_scale_guard": 0,
        }

        all_miss = mdf["is_all_missing"].to_numpy(dtype=bool)
        mono = mdf["is_monomorphic"].to_numpy(dtype=bool)
        miss_r = mdf["missing_rate"].to_numpy(dtype=np.float64)
        allele_p_all = mdf["allele_freq_p"].to_numpy(dtype=np.float64)
        is_bi_all = mdf["is_biallelic"].to_numpy(dtype=bool)
        bi_maf_all = mdf["biallelic_maf"].to_numpy(dtype=np.float64)
        nonmajor_all = mdf["collapsed_nonmajor_freq"].to_numpy(dtype=np.float64)
        obs_var_all = mdf["observed_variance"].to_numpy(dtype=np.float64)

        # Optional biallelic-only additive filter (confirmed strictly via VCF metadata)
        if self.biallelic_only_additive:
            drop_multi = keep & (~is_bi_all)
            excluded_counts["non_biallelic_additive"] = int(np.sum(drop_multi))
            keep &= ~drop_multi

        # Undefined frequency (all-missing) markers MUST always be rejected for mean imputation
        undefined_p = all_miss | (~np.isfinite(allele_p_all))
        if self.exclude_all_missing or np.any(undefined_p):
            drop_am = keep & undefined_p
            excluded_counts["all_missing_in_train"] = int(np.sum(drop_am))
            keep &= ~drop_am

        if self.exclude_monomorphic:
            drop_mono = keep & mono
            excluded_counts["monomorphic_in_train"] = int(np.sum(drop_mono))
            keep &= ~drop_mono

        if self.max_marker_missing_rate is not None:
            drop_miss = keep & (miss_r > self.max_marker_missing_rate)
            excluded_counts["exceeds_max_missing_rate"] = int(np.sum(drop_miss))
            keep &= ~drop_miss

        if self.min_maf is not None:
            # Apply min_maf using conventional biallelic MAF for biallelic sites, and
            # collapsed non-major frequency for multiallelic sites (explicitly distinguished).
            effective_freq = np.where(is_bi_all, bi_maf_all, nonmajor_all)
            drop_maf = keep & (~np.isfinite(effective_freq) | (effective_freq < self.min_maf))
            excluded_counts["below_min_maf"] = int(np.sum(drop_maf))
            keep &= ~drop_maf

        # Compute training scale on candidate retained markers and guard against zero variance
        if self.standardize_method == "binomial_2pq":
            cand_scale = np.sqrt(np.maximum(2.0 * allele_p_all * (1.0 - allele_p_all), 0.0))
        else:
            cand_scale = np.sqrt(np.maximum(obs_var_all, 0.0))

        if self.encoding_mode == "standardized":
            bad_scale = keep & (~np.isfinite(cand_scale) | (cand_scale <= self.std_tol))
            excluded_counts["zero_scale_guard"] = int(np.sum(bad_scale))
            keep &= ~bad_scale

        retained_indices = np.flatnonzero(keep).astype(np.int64)
        if len(retained_indices) == 0:
            raise GenomicPreprocessingError(
                f"All {n_mkr} markers were filtered out by training QC thresholds: {excluded_counts}"
            )

        p_ret = allele_p_all[retained_indices].astype(np.float64, copy=True)
        q_ret = 1.0 - p_ret
        two_p = 2.0 * p_ret
        two_pq = 2.0 * p_ret * q_ret

        if self.encoding_mode == "uncentered":
            add_center = np.zeros_like(p_ret)
            add_scale = np.ones_like(p_ret)
        elif self.encoding_mode == "centered":
            add_center = two_p.copy()
            add_scale = np.ones_like(p_ret)
        else:
            add_center = two_p.copy()
            add_scale = cand_scale[retained_indices].astype(np.float64, copy=True)

        c_a = float(np.sum(two_pq))
        is_bi_ret = is_bi_all[retained_indices].astype(bool, copy=True)

        # Dominance marker mask: exclude confirmed multiallelic markers & degenerate 2pq == 0
        if self.exclude_multiallelic_for_dominance:
            dom_mask = is_bi_ret & (two_pq > self.std_tol)
        else:
            dom_mask = two_pq > self.std_tol
        c_d = float(np.sum(two_pq[dom_mask] ** 2))

        chrom_col = mdf["chrom"].tolist()
        chrom_ret = tuple(chrom_col[i] for i in retained_indices.tolist())
        mkr_ids_ret = tuple(str(geno_data.marker_ids[i]) for i in retained_indices.tolist())

        # Freeze arrays read-only to prevent accidental downstream mutation of fitted state
        retained_indices.setflags(write=False)
        p_ret.setflags(write=False)
        two_p.setflags(write=False)
        add_center.setflags(write=False)
        add_scale.setflags(write=False)
        is_bi_ret.setflags(write=False)
        dom_mask.setflags(write=False)

        self._state = FittedGenomicPreprocessor(
            training_hybrid_ids=tuple(train_ids),
            retained_marker_ids=mkr_ids_ret,
            retained_marker_indices=retained_indices,
            chromosomes=chrom_ret,
            is_biallelic=is_bi_ret,
            vcf_biallelic_confirmed=vcf_metadata is not None,
            allele_freq_p=p_ret,
            imputation_dosage_2p=two_p,
            additive_center=add_center,
            additive_scale=add_scale,
            vanraden_denom_c_a=c_a,
            dominance_marker_mask=dom_mask,
            dominance_denom_c_d=c_d,
            encoding_mode=self.encoding_mode,
            standardize_method=self.standardize_method,
            max_marker_missing_rate=self.max_marker_missing_rate,
            min_maf=self.min_maf,
            exclude_monomorphic=self.exclude_monomorphic,
            exclude_all_missing=self.exclude_all_missing,
            exclude_multiallelic_for_dominance=self.exclude_multiallelic_for_dominance,
            excluded_marker_counts=excluded_counts,
            n_input_hybrids_before_dedup=n_before,
            n_training_hybrids_found=len(train_rows),
            n_training_hybrids_missing_genotype=n_missing_hyb,
            hwe_filter_applied=False,
        )
        return self

    def _align_rows_and_markers(
        self,
        geno_data: Genotype2kData,
        hybrid_ids: Iterable[str],
        *,
        require_all_present: bool = True,
    ) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        """Extract raw int8 slice aligned to frozen training marker IDs & order."""
        st = self.state
        geno_marker_map = {str(m): j for j, m in enumerate(geno_data.marker_ids)}
        missing_mkrs = [m for m in st.retained_marker_ids if m not in geno_marker_map]
        if missing_mkrs:
            raise GenomicPreprocessingError(
                f"Transform genotype data is missing {len(missing_mkrs)} training-retained marker(s); "
                f"sample: {missing_mkrs[:5]}"
            )
        col_idx = np.asarray([geno_marker_map[m] for m in st.retained_marker_ids], dtype=np.int64)

        id_to_row = {str(h): i for i, h in enumerate(geno_data.hybrid_ids)}
        req_ids = [str(h) for h in hybrid_ids]
        missing_hybs = [h for h in req_ids if h not in id_to_row]
        if require_all_present and missing_hybs:
            raise GenomicPreprocessingError(
                f"Transform requested {len(missing_hybs)} hybrid(s) missing from genotype matrix; "
                f"sample: {missing_hybs[:5]}"
            )
        kept_ids = tuple(h for h in req_ids if h in id_to_row)
        if not kept_ids:
            raise GenomicPreprocessingError("Zero requested hybrids exist in genotype matrix for transform.")
        row_idx = np.asarray([id_to_row[h] for h in kept_ids], dtype=np.int64)
        # Fancy indexing returns a fresh copy so caller arrays can never be mutated
        sub_int8 = geno_data.dosages_int8[np.ix_(row_idx, col_idx)]
        return kept_ids, sub_int8, col_idx

    def transform_additive(
        self,
        geno_data: Genotype2kData,
        hybrid_ids: Iterable[str],
        *,
        encoding_mode: Literal["uncentered", "centered", "standardized"] | None = None,
        dtype: np.dtype[Any] | type = np.float64,
        require_all_present: bool = True,
    ) -> tuple[tuple[str, ...], np.ndarray]:
        """Impute missing SNPs with frozen training 2p and apply additive encoding.

        - Preserves observed dosages unchanged in floating-point output.
        - Never rounds imputed fractional values back to int8.
        - Never mutates caller-supplied genotype data.
        """
        st = self.state
        mode = encoding_mode or st.encoding_mode
        if mode not in VALID_ENCODINGS:
            raise ValueError(f"encoding_mode must be one of {VALID_ENCODINGS}, got {mode!r}")

        kept_ids, sub_i8, _ = self._align_rows_and_markers(
            geno_data, hybrid_ids, require_all_present=require_all_present
        )
        missing_mask = sub_i8 == geno_data.missing_sentinel
        out = sub_i8.astype(np.float64, copy=True)

        # Fractional training-frequency mean dosage imputation: replace -1 with 2*p_train
        if bool(np.any(missing_mask)):
            row_m, col_m = np.nonzero(missing_mask)
            out[row_m, col_m] = st.imputation_dosage_2p[col_m]

        if mode == "centered":
            out -= st.additive_center[None, :] if st.encoding_mode != "uncentered" else st.imputation_dosage_2p[None, :]
        elif mode == "standardized":
            if st.encoding_mode == "standardized":
                scale = st.additive_scale
            else:
                # Derive binomial_2pq scale directly from frozen training p
                p = st.allele_freq_p
                scale = np.sqrt(np.maximum(2.0 * p * (1.0 - p), 0.0))
                if bool(np.any(scale <= self.std_tol)):
                    raise GenomicPreprocessingError(
                        "Cannot standardize: retained marker set contains a zero-variance marker."
                    )
            out = (out - st.imputation_dosage_2p[None, :]) / scale[None, :]

        if not bool(np.all(np.isfinite(out))):
            raise GenomicPreprocessingError("Non-finite value produced during additive genotype transform.")
        return kept_ids, out.astype(dtype, copy=False)

    def transform_dominance(
        self,
        geno_data: Genotype2kData,
        hybrid_ids: Iterable[str],
        *,
        mode: Literal["vitezica", "simple_het"] = "vitezica",
        dtype: np.dtype[Any] | type = np.float64,
        require_all_present: bool = True,
    ) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
        """Apply biallelic dominance encoding using explicit HWE expected missing values.

        Parameterizations (with ``q_j = 1 - p_j`` fitted strictly on training hybrids):
          - ``mode="vitezica"`` (Vitezica, Varona & Legarra 2013, *Genetics* 195:1223–1230, Eq. 5):
              ``d=0 -> -2p^2``, ``d=1 -> 2pq``, ``d=2 -> -2q^2``, ``missing(-1) -> 0.0``
              (since ``E_HWE[D_ij] = q^2(-2p^2) + 2pq(2pq) + p^2(-2q^2) = 0``).
          - ``mode="simple_het"`` (heterozygosity indicator):
              ``d=0 -> 0.0``, ``d=1 -> 1.0``, ``d=2 -> 0.0``, ``missing(-1) -> 2pq``
              (``E_HWE[1{d=1}] = 2pq``).

        Never infers heterozygosity from mean-imputed additive dosages!
        Excludes confirmed multiallelic markers by default (``state.dominance_marker_mask``).
        """
        if mode not in VALID_DOMINANCE_MODES:
            raise ValueError(f"dominance mode must be one of {VALID_DOMINANCE_MODES}, got {mode!r}")
        st = self.state
        if not bool(np.any(st.dominance_marker_mask)):
            raise GenomicPreprocessingError("No eligible biallelic markers retained for dominance encoding.")

        kept_ids, sub_i8, _ = self._align_rows_and_markers(
            geno_data, hybrid_ids, require_all_present=require_all_present
        )
        dom_mask = st.dominance_marker_mask
        sub_dom = sub_i8[:, dom_mask]
        p = st.allele_freq_p[dom_mask]
        q = 1.0 - p
        dom_marker_ids = tuple(
            m for m, keep in zip(st.retained_marker_ids, dom_mask.tolist()) if keep
        )

        out = np.empty(sub_dom.shape, dtype=np.float64)
        m0 = sub_dom == 0
        m1 = sub_dom == 1
        m2 = sub_dom == 2
        mm = sub_dom == geno_data.missing_sentinel

        if mode == "vitezica":
            val0 = -2.0 * (p ** 2)
            val1 = 2.0 * p * q
            val2 = -2.0 * (q ** 2)
            val_miss = np.zeros_like(p)
        else:
            val0 = np.zeros_like(p)
            val1 = np.ones_like(p)
            val2 = np.zeros_like(p)
            val_miss = 2.0 * p * q

        out[:] = 0.0
        if bool(np.any(m0)):
            r, c = np.nonzero(m0)
            out[r, c] = val0[c]
        if bool(np.any(m1)):
            r, c = np.nonzero(m1)
            out[r, c] = val1[c]
        if bool(np.any(m2)):
            r, c = np.nonzero(m2)
            out[r, c] = val2[c]
        if bool(np.any(mm)):
            r, c = np.nonzero(mm)
            out[r, c] = val_miss[c]

        if not bool(np.all(np.isfinite(out))):
            raise GenomicPreprocessingError("Non-finite value produced during dominance encoding.")
        return kept_ids, dom_marker_ids, out.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# 5. Memory-budgeted Additive & Dominance Genomic Relationship Matrices
# ---------------------------------------------------------------------------


def _block_gram_matrix(
    x_left: np.ndarray,
    x_right: np.ndarray,
    denom: float,
    *,
    is_symmetric: bool,
    block_size: int = 512,
    out_dtype: type = np.float64,
    enforce_resource_guard: bool = True,
    task_name: str = "compute_grm",
) -> np.ndarray:
    """Compute ``(x_left @ x_right.T) / denom`` in memory-budgeted row blocks."""
    if not math.isfinite(denom) or denom <= 0.0:
        raise GenomicPreprocessingError(f"Kernel scaling denominator must be finite and > 0, got {denom!r}")
    if x_left.shape[1] != x_right.shape[1]:
        raise GenomicPreprocessingError(
            f"Marker dimension mismatch: left={x_left.shape[1]} vs right={x_right.shape[1]}"
        )
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    n_l = x_left.shape[0]
    n_r = x_right.shape[0]
    item_bytes = np.dtype(out_dtype).itemsize
    est_ram_mb = (n_l * n_r * item_bytes + 2 * block_size * x_left.shape[1] * 8) / (1024 * 1024)

    if enforce_resource_guard:
        rt_cfg = load_runtime_config()
        check_resource_budget(
            estimated_ram_mb=est_ram_mb,
            estimated_disk_mb=0.0,
            cfg=rt_cfg,
            task_name=task_name,
        )

    out = np.empty((n_l, n_r), dtype=out_dtype)
    inv_denom = 1.0 / denom
    if is_symmetric:
        for i0 in range(0, n_l, block_size):
            i1 = min(i0 + block_size, n_l)
            li = x_left[i0:i1].astype(np.float64, copy=False)
            for j0 in range(i0, n_r, block_size):
                j1 = min(j0 + block_size, n_r)
                rj = x_right[j0:j1].astype(np.float64, copy=False)
                blk = (li @ rj.T) * inv_denom
                out[i0:i1, j0:j1] = blk.astype(out_dtype, copy=False)
                if j0 != i0:
                    out[j0:j1, i0:i1] = blk.T.astype(out_dtype, copy=False)
        # Enforce exact numerical symmetry on diagonal blocks
        out = (0.5 * (out + out.T)).astype(out_dtype, copy=False)
    else:
        for i0 in range(0, n_l, block_size):
            i1 = min(i0 + block_size, n_l)
            li = x_left[i0:i1].astype(np.float64, copy=False)
            for j0 in range(0, n_r, block_size):
                j1 = min(j0 + block_size, n_r)
                rj = x_right[j0:j1].astype(np.float64, copy=False)
                out[i0:i1, j0:j1] = ((li @ rj.T) * inv_denom).astype(out_dtype, copy=False)
    return out


def _kernel_diagnostics(
    mat: np.ndarray,
    *,
    is_symmetric_expected: bool,
    check_psd_eig: bool = False,
    psd_tol: float = 1e-8,
) -> dict[str, Any]:
    all_finite = bool(np.all(np.isfinite(mat)))
    diag: dict[str, Any] = {
        "shape": [int(mat.shape[0]), int(mat.shape[1])],
        "dtype": str(mat.dtype),
        "memory_mb": round(mat.nbytes / (1024 * 1024), 4),
        "all_finite": all_finite,
        "min_value": float(np.min(mat)) if mat.size and all_finite else None,
        "max_value": float(np.max(mat)) if mat.size and all_finite else None,
    }
    if is_symmetric_expected and mat.shape[0] == mat.shape[1]:
        sym_err = float(np.max(np.abs(mat - mat.T))) if mat.size and all_finite else None
        d_vals = np.diag(mat)
        diag.update(
            {
                "max_symmetry_abs_error": sym_err,
                "diag_min": float(np.min(d_vals)) if d_vals.size and all_finite else None,
                "diag_mean": float(np.mean(d_vals)) if d_vals.size and all_finite else None,
                "diag_max": float(np.max(d_vals)) if d_vals.size and all_finite else None,
                "trace": float(np.sum(d_vals)) if d_vals.size and all_finite else None,
            }
        )
        if check_psd_eig and all_finite and mat.size:
            evals = np.linalg.eigvalsh(mat.astype(np.float64, copy=False))
            min_ev = float(evals[0])
            diag["min_eigenvalue"] = min_ev
            diag["max_eigenvalue"] = float(evals[-1])
            diag["is_psd_within_tol"] = min_ev >= -psd_tol
    return diag


def compute_vanraden_additive_grm(
    preprocessor: GenomicPreprocessor,
    geno_data: Genotype2kData,
    *,
    train_hybrid_ids: Iterable[str] | None = None,
    block_size: int = 512,
    out_dtype: type = np.float64,
    check_psd_eig: bool = False,
    enforce_resource_guard: bool = True,
) -> GenomicKernelResult:
    """Compute training-by-training VanRaden (2008) Method 1 additive GRM: ``W W^T / (2 sum p_j q_j)``."""
    st = preprocessor.state
    ids = tuple(str(h) for h in train_hybrid_ids) if train_hybrid_ids is not None else st.training_hybrid_ids
    kept_ids, w_tr = preprocessor.transform_additive(
        geno_data, ids, encoding_mode="centered", dtype=np.float64
    )
    g_mat = _block_gram_matrix(
        w_tr,
        w_tr,
        st.vanraden_denom_c_a,
        is_symmetric=True,
        block_size=block_size,
        out_dtype=out_dtype,
        enforce_resource_guard=enforce_resource_guard,
        task_name="compute_vanraden_additive_grm",
    )
    return GenomicKernelResult(
        kernel_type="vanraden_additive_train",
        row_hybrid_ids=kept_ids,
        col_hybrid_ids=kept_ids,
        matrix=g_mat,
        denominator=st.vanraden_denom_c_a,
        n_markers_used=int(len(st.retained_marker_ids)),
        is_square_symmetric_expected=True,
        diagnostics=_kernel_diagnostics(g_mat, is_symmetric_expected=True, check_psd_eig=check_psd_eig),
    )


def compute_additive_cross_grm(
    preprocessor: GenomicPreprocessor,
    geno_data: Genotype2kData,
    pred_hybrid_ids: Iterable[str],
    *,
    train_hybrid_ids: Iterable[str] | None = None,
    block_size: int = 512,
    out_dtype: type = np.float64,
    enforce_resource_guard: bool = True,
) -> GenomicKernelResult:
    """Compute rectangular prediction-by-training VanRaden additive cross-kernel using frozen training stats."""
    st = preprocessor.state
    tr_ids = tuple(str(h) for h in train_hybrid_ids) if train_hybrid_ids is not None else st.training_hybrid_ids
    kept_tr, w_tr = preprocessor.transform_additive(geno_data, tr_ids, encoding_mode="centered", dtype=np.float64)
    kept_pr, w_pr = preprocessor.transform_additive(
        geno_data, pred_hybrid_ids, encoding_mode="centered", dtype=np.float64
    )
    g_cross = _block_gram_matrix(
        w_pr,
        w_tr,
        st.vanraden_denom_c_a,
        is_symmetric=False,
        block_size=block_size,
        out_dtype=out_dtype,
        enforce_resource_guard=enforce_resource_guard,
        task_name="compute_additive_cross_grm",
    )
    return GenomicKernelResult(
        kernel_type="vanraden_additive_cross",
        row_hybrid_ids=kept_pr,
        col_hybrid_ids=kept_tr,
        matrix=g_cross,
        denominator=st.vanraden_denom_c_a,
        n_markers_used=int(len(st.retained_marker_ids)),
        is_square_symmetric_expected=False,
        diagnostics=_kernel_diagnostics(g_cross, is_symmetric_expected=False),
    )


def compute_additive_grm_diagonal(
    preprocessor: GenomicPreprocessor,
    geno_data: Genotype2kData,
    hybrid_ids: Iterable[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Compute exact VanRaden additive GRM diagonal values without building an n x n matrix."""
    st = preprocessor.state
    kept_ids, w_mat = preprocessor.transform_additive(
        geno_data, hybrid_ids, encoding_mode="centered", dtype=np.float64
    )
    diag = np.sum(w_mat * w_mat, axis=1) / st.vanraden_denom_c_a
    return kept_ids, diag


def compute_vitezica_dominance_grm(
    preprocessor: GenomicPreprocessor,
    geno_data: Genotype2kData,
    *,
    train_hybrid_ids: Iterable[str] | None = None,
    block_size: int = 512,
    out_dtype: type = np.float64,
    check_psd_eig: bool = False,
    enforce_resource_guard: bool = True,
) -> GenomicKernelResult:
    """Compute training-by-training Vitezica et al. (2013) orthogonal dominance GRM: ``D D^T / (4 sum (p_j q_j)^2)``."""
    st = preprocessor.state
    ids = tuple(str(h) for h in train_hybrid_ids) if train_hybrid_ids is not None else st.training_hybrid_ids
    kept_ids, dom_mkrs, d_tr = preprocessor.transform_dominance(
        geno_data, ids, mode="vitezica", dtype=np.float64
    )
    gd = _block_gram_matrix(
        d_tr,
        d_tr,
        st.dominance_denom_c_d,
        is_symmetric=True,
        block_size=block_size,
        out_dtype=out_dtype,
        enforce_resource_guard=enforce_resource_guard,
        task_name="compute_vitezica_dominance_grm",
    )
    return GenomicKernelResult(
        kernel_type="vitezica_dominance_train",
        row_hybrid_ids=kept_ids,
        col_hybrid_ids=kept_ids,
        matrix=gd,
        denominator=st.dominance_denom_c_d,
        n_markers_used=len(dom_mkrs),
        is_square_symmetric_expected=True,
        diagnostics=_kernel_diagnostics(gd, is_symmetric_expected=True, check_psd_eig=check_psd_eig),
    )


def compute_dominance_cross_grm(
    preprocessor: GenomicPreprocessor,
    geno_data: Genotype2kData,
    pred_hybrid_ids: Iterable[str],
    *,
    train_hybrid_ids: Iterable[str] | None = None,
    block_size: int = 512,
    out_dtype: type = np.float64,
    enforce_resource_guard: bool = True,
) -> GenomicKernelResult:
    """Compute rectangular prediction-by-training Vitezica dominance cross-kernel using frozen training stats."""
    st = preprocessor.state
    tr_ids = tuple(str(h) for h in train_hybrid_ids) if train_hybrid_ids is not None else st.training_hybrid_ids
    kept_tr, dom_mkrs, d_tr = preprocessor.transform_dominance(
        geno_data, tr_ids, mode="vitezica", dtype=np.float64
    )
    kept_pr, _, d_pr = preprocessor.transform_dominance(
        geno_data, pred_hybrid_ids, mode="vitezica", dtype=np.float64
    )
    gd_cross = _block_gram_matrix(
        d_pr,
        d_tr,
        st.dominance_denom_c_d,
        is_symmetric=False,
        block_size=block_size,
        out_dtype=out_dtype,
        enforce_resource_guard=enforce_resource_guard,
        task_name="compute_dominance_cross_grm",
    )
    return GenomicKernelResult(
        kernel_type="vitezica_dominance_cross",
        row_hybrid_ids=kept_pr,
        col_hybrid_ids=kept_tr,
        matrix=gd_cross,
        denominator=st.dominance_denom_c_d,
        n_markers_used=len(dom_mkrs),
        is_square_symmetric_expected=False,
        diagnostics=_kernel_diagnostics(gd_cross, is_symmetric_expected=False),
    )


def compute_dominance_grm_diagonal(
    preprocessor: GenomicPreprocessor,
    geno_data: Genotype2kData,
    hybrid_ids: Iterable[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Compute exact Vitezica dominance GRM diagonal values without materializing an n x n matrix."""
    st = preprocessor.state
    kept_ids, _, d_mat = preprocessor.transform_dominance(
        geno_data, hybrid_ids, mode="vitezica", dtype=np.float64
    )
    diag = np.sum(d_mat * d_mat, axis=1) / st.dominance_denom_c_d
    return kept_ids, diag


# ---------------------------------------------------------------------------
# 6. Parent-aware & reciprocal-cross feasibility audit (read-only)
# ---------------------------------------------------------------------------


def audit_parent_aware_feasibility(
    trait_df: pd.DataFrame,
    *,
    test_hybrid_ids: Iterable[str] | None = None,
    genotype_hybrid_ids: Iterable[str] | None = None,
    hybrid_col: str = "Hybrid",
    parent1_col: str = "Hybrid_Parent1",
    parent2_col: str = "Hybrid_Parent2",
) -> dict[str, Any]:
    """Read-only feasibility audit for future GCA/SCA and parent-aware modeling.

    Does NOT assume parent order, maternal/cytoplasmic effects, or heterotic group roles,
    and does NOT fit any target-derived parent effects.
    """
    for c in (hybrid_col, parent1_col, parent2_col):
        if c not in trait_df.columns:
            raise KeyError(f"Required column {c!r} not found in trait_df.")

    sub = trait_df[[hybrid_col, parent1_col, parent2_col]].drop_duplicates().copy()
    sub[hybrid_col] = sub[hybrid_col].astype(str)
    sub[parent1_col] = sub[parent1_col].where(sub[parent1_col].notna(), "").astype(str).str.strip()
    sub[parent2_col] = sub[parent2_col].where(sub[parent2_col].notna(), "").astype(str).str.strip()

    has_both = (sub[parent1_col] != "") & (sub[parent2_col] != "")
    hist_parents = set(sub.loc[has_both, parent1_col]).union(set(sub.loc[has_both, parent2_col]))

    # Check if distinct ordered (P1, P2) pairs share identical unordered {P1, P2} (reciprocal crosses)
    ordered_pairs = set(
        zip(sub.loc[has_both, parent1_col].tolist(), sub.loc[has_both, parent2_col].tolist())
    )
    reciprocal_pairs_found = 0
    seen_recip: set[tuple[str, str]] = set()
    for p1, p2 in ordered_pairs:
        if p1 != p2 and (p2, p1) in ordered_pairs:
            canon = tuple(sorted((p1, p2)))
            if canon not in seen_recip:
                seen_recip.add(canon)
                reciprocal_pairs_found += 1

    # Check Slash-delimited reciprocal crosses in genotype IDs (read-only diagnostic only!)
    geno_recip_pairs = 0
    if genotype_hybrid_ids is not None:
        g_set = set(str(h) for h in genotype_hybrid_ids)
        seen_g: set[tuple[str, str]] = set()
        for h in g_set:
            if h.count("/") == 1:
                a, b = h.split("/", 1)
                rev = f"{b}/{a}"
                if a != b and rev in g_set:
                    canon = tuple(sorted((a, b)))
                    if canon not in seen_g:
                        seen_g.add(canon)
                        geno_recip_pairs += 1

    out: dict[str, Any] = {
        "n_unique_trait_hybrids": int(sub[hybrid_col].nunique()),
        "n_trait_hybrid_rows_with_both_parents": int(has_both.sum()),
        "n_unique_historical_parent_ids": len(hist_parents),
        "n_unique_parent1_ids": int(sub.loc[has_both, parent1_col].nunique()),
        "n_unique_parent2_ids": int(sub.loc[has_both, parent2_col].nunique()),
        "n_reciprocal_parent_pairs_in_trait": reciprocal_pairs_found,
        "n_slash_reciprocal_pairs_in_genotype": geno_recip_pairs,
        "assumptions_not_made": [
            "parent_order_maternal_vs_paternal_role_unverified",
            "heterotic_group_assignment_unverified",
            "no_target_derived_parent_effects_fitted_outside_training_folds",
        ],
    }

    if test_hybrid_ids is not None:
        both_shared = 0
        one_shared = 0
        zero_shared = 0
        unparseable = 0
        test_set = set(str(h) for h in test_hybrid_ids)
        for h in test_set:
            if h.count("/") != 1:
                unparseable += 1
                continue
            p1, p2 = h.split("/", 1)
            hits = int(p1 in hist_parents) + int(p2 in hist_parents)
            if hits == 2:
                both_shared += 1
            elif hits == 1:
                one_shared += 1
            else:
                zero_shared += 1
        out["test_hybrid_parent_overlap_diagnostic"] = {
            "n_test_hybrids": len(test_set),
            "both_parents_in_historical_trait": both_shared,
            "one_parent_in_historical_trait": one_shared,
            "zero_parents_in_historical_trait": zero_shared,
            "unparseable_non_slash_ids": unparseable,
        }

    return out
