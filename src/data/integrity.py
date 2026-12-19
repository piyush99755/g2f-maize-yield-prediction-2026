"""Dataset-specific and cross-dataset key-only integrity validation contracts.

Distinguishes fatal integrity violations (`errors`) from known documented data
limitations (`warnings`, such as partial soil/EC modality coverage or leftover
non-template rows in raw auxiliary tables). Operates strictly on lightweight
key sets without constructing merged tables or joining daily weather to plots.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.loaders import Genotype2kData, MISSING_GENOTYPE_SENTINEL
from src.data.schemas import (
    DatasetSchema,
    GENOTYPE_2K_SCHEMA,
    SUBMISSION_TEMPLATE_SCHEMA,
    TEST_EC_SCHEMA,
    TEST_METADATA_SCHEMA,
    TEST_SOIL_SCHEMA,
    TEST_WEATHER_FULL_SCHEMA,
    TEST_WEATHER_SEASONS_SCHEMA,
    TRAIT_SCHEMA,
    TRAIN_EC_SCHEMA,
    TRAIN_METADATA_SCHEMA,
    TRAIN_SOIL_SCHEMA,
    TRAIN_WEATHER_FULL_SCHEMA,
    TRAIN_WEATHER_SEASONS_SCHEMA,
)


@dataclass
class IntegrityReport:
    """Structured result distinguishing fatal errors from expected warnings."""

    dataset_name: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_tabular_integrity(
    df: pd.DataFrame,
    schema: DatasetSchema,
) -> IntegrityReport:
    """Validate keys, nullability, finiteness, and schema metadata for a loaded DataFrame."""
    report = IntegrityReport(
        dataset_name=schema.name,
        metrics={
            "n_rows": int(df.shape[0]),
            "n_cols": int(df.shape[1]),
            "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4),
        },
    )

    # 1. Missing required columns check (defense-in-depth if DataFrame was not loaded via loader)
    missing_cols = [c for c in schema.required_columns if c not in df.columns]
    if missing_cols:
        report.errors.append(f"Missing required columns: {missing_cols[:10]}")
        return report

    if schema.exact_column_order and tuple(df.columns) != schema.required_columns:
        report.errors.append(
            f"Column order violation: expected {list(schema.required_columns)}, got {list(df.columns)}"
        )

    # 2. Non-nullable identifier / required fields
    for col in schema.non_nullable_columns:
        n_null = int(df[col].isna().sum())
        if n_null > 0:
            report.errors.append(f"Non-nullable column {col!r} has {n_null} missing values.")

    # 3. Primary / composite key uniqueness
    key_cols = list(schema.primary_key)
    if key_cols:
        dup_count = int(df.duplicated(subset=key_cols, keep=False).sum())
        report.metrics["duplicate_key_rows"] = dup_count
        if dup_count > 0:
            msg = f"Duplicate primary/composite key {tuple(key_cols)} detected across {dup_count} rows."
            if schema.duplicate_key_policy == "error":
                report.errors.append(msg)
            else:
                report.warnings.append(msg)

    # 4. Non-finite (+inf / -inf) check across all float columns
    nonfinite_cols: dict[str, int] = {}
    for col in (*schema.float64_columns, *schema.float32_columns):
        if col in df.columns:
            arr = df[col].to_numpy(dtype=np.float64, copy=False)
            n_inf = int(np.isinf(arr).sum())
            if n_inf > 0:
                nonfinite_cols[col] = n_inf
    if nonfinite_cols:
        report.errors.append(f"Infinite values detected in numeric columns: {nonfinite_cols}")

    # 5. Weather YYYYMMDD date format check when applicable
    if schema.granularity == "environment_date" and "Date" in df.columns:
        dates = df["Date"].dropna().astype(str)
        bad_dates = pd.to_datetime(dates, format="%Y%m%d", errors="coerce").isna()
        if bad_dates.any():
            report.errors.append(f"Unparseable YYYYMMDD Date values detected: {int(bad_dates.sum())}")

    # 6. Censored soil token visibility (non-fatal informational warning)
    censored = df.attrs.get("censored_tokens") or {}
    if censored:
        report.warnings.append(f"Preserved censored below-detection-limit tokens: {censored}")

    return report


def validate_genotype_integrity(geno: Genotype2kData) -> IntegrityReport:
    """Validate hybrid/marker uniqueness, dosage range, and missing-sentinel isolation."""
    n_hyb, n_markers = geno.shape
    missing_mask = geno.dosages_int8 == geno.missing_sentinel
    missing_count = int(missing_mask.sum())
    valid_vals = geno.dosages_int8[~missing_mask]

    report = IntegrityReport(
        dataset_name=GENOTYPE_2K_SCHEMA.name,
        metrics={
            "n_hybrids": n_hyb,
            "n_markers": n_markers,
            "memory_mb": round(geno.nbytes / (1024 * 1024), 4),
            "missing_cells": missing_count,
            "missing_pct": round(missing_count / max(n_hyb * n_markers, 1) * 100.0, 4),
        },
    )

    if geno.dosages_int8.dtype != np.int8:
        report.errors.append(f"Expected int8 dosage array, got {geno.dosages_int8.dtype}")
    if geno.missing_sentinel != MISSING_GENOTYPE_SENTINEL:
        report.errors.append(f"Expected missing sentinel -1, got {geno.missing_sentinel}")
    if len(set(geno.hybrid_ids.tolist())) != n_hyb:
        report.errors.append("Duplicate hybrid identifiers detected in Genotype2kData.")
    if len(set(geno.marker_ids.tolist())) != n_markers:
        report.errors.append("Duplicate marker identifiers detected in Genotype2kData.")
    if any(str(h).strip() == "" for h in geno.hybrid_ids):
        report.errors.append("Empty hybrid identifier detected in Genotype2kData.")
    if any(str(m).strip() == "" for m in geno.marker_ids):
        report.errors.append("Empty marker identifier detected in Genotype2kData.")
    if valid_vals.size > 0 and not bool(np.all(np.isin(valid_vals, [0, 1, 2]))):
        report.errors.append("Non-missing genotype dosages contain values outside {0, 1, 2}.")

    return report


def filter_auxiliary_to_active_envs(
    aux_df: pd.DataFrame,
    active_envs: set[str],
    env_col: str = "Env",
) -> tuple[pd.DataFrame, list[str]]:
    """Restrict an auxiliary environment table strictly to active template environments.

    Does not mutate the input DataFrame or any raw file on disk; returns the
    filtered view copy and a sorted list of excluded non-template environments.
    """
    if env_col not in aux_df.columns:
        raise KeyError(f"Expected environment column {env_col!r} in auxiliary table.")
    raw_envs = set(aux_df[env_col].dropna().astype(str))
    excluded = sorted(raw_envs - active_envs)
    filtered = aux_df[aux_df[env_col].astype(str).isin(active_envs)].copy()
    return filtered, excluded


def validate_submission_template_contract(
    template_df: pd.DataFrame,
    genotype_hybrid_ids: set[str] | None = None,
    expectations_path: Path | None = None,
    expectations: dict[str, Any] | None = None,
) -> IntegrityReport:
    """Validate the official v2 submission template contract.

    Real-data-specific counts and excluded environment identifiers are loaded
    optionally from a local Gitignored JSON file (`expectations_path`) or
    passed at runtime (`expectations`) so competition-derived counts never
    enter tracked source code.
    """
    report = validate_tabular_integrity(template_df, SUBMISSION_TEMPLATE_SCHEMA)
    if not report.ok:
        return report

    n_rows = int(len(template_df))
    unique_envs = set(template_df["Env"].astype(str))
    unique_hybrids = set(template_df["Hybrid"].astype(str))
    non_null_target = int(template_df["Yield_Mg_ha"].notna().sum())

    report.metrics.update(
        {
            "unique_envs": len(unique_envs),
            "unique_hybrids": len(unique_hybrids),
            "non_null_yield": non_null_target,
            "row_order_preserved": bool(template_df.attrs.get("original_row_order_preserved", True)),
        }
    )

    if non_null_target > 0:
        report.errors.append(
            f"Raw submission template must have empty Yield_Mg_ha, found {non_null_target} non-null values."
        )

    if genotype_hybrid_ids is not None:
        missing_geno = sorted(unique_hybrids - genotype_hybrid_ids)
        report.metrics["hybrids_missing_genotype"] = len(missing_geno)
        if missing_geno:
            report.errors.append(
                f"{len(missing_geno)} required submission hybrids lack 2k genotype records."
            )

    exp_cfg: dict[str, Any] = {}
    if expectations_path is not None:
        if not expectations_path.is_file():
            raise FileNotFoundError(f"Local validation expectations file not found: {expectations_path}")
        exp_cfg = json.loads(expectations_path.read_text(encoding="utf-8"))
    if expectations is not None:
        exp_cfg = {**exp_cfg, **expectations}

    if "expected_rows" in exp_cfg and n_rows != int(exp_cfg["expected_rows"]):
        report.errors.append(
            f"Submission row count mismatch: expected {exp_cfg['expected_rows']}, got {n_rows}."
        )
    if "expected_unique_envs" in exp_cfg and len(unique_envs) != int(exp_cfg["expected_unique_envs"]):
        report.errors.append(
            f"Submission unique env count mismatch: expected {exp_cfg['expected_unique_envs']}, got {len(unique_envs)}."
        )
    if "expected_unique_hybrids" in exp_cfg and len(unique_hybrids) != int(exp_cfg["expected_unique_hybrids"]):
        report.errors.append(
            f"Submission unique hybrid count mismatch: expected {exp_cfg['expected_unique_hybrids']}, got {len(unique_hybrids)}."
        )
    if "excluded_envs" in exp_cfg:
        leaked_excluded = sorted(set(exp_cfg["excluded_envs"]) & unique_envs)
        if leaked_excluded:
            report.errors.append(
                f"Excluded environments detected in active submission template: {leaked_excluded}"
            )

    return report


def validate_cross_dataset_integrity(
    *,
    authoritative_envs: set[str],
    authoritative_hybrids: set[str],
    modality_env_sets: dict[str, set[str]],
    genotype_hybrids: set[str],
    required_complete_env_modalities: tuple[str, ...] = (),
    require_100pct_genotype_coverage: bool = False,
    split_label: str = "dataset",
) -> IntegrityReport:
    """Audit cross-dataset key coverage strictly via lightweight sets (zero merged tables)."""
    report = IntegrityReport(dataset_name=f"cross_dataset_{split_label}")
    report.metrics["authoritative_envs"] = len(authoritative_envs)
    report.metrics["authoritative_hybrids"] = len(authoritative_hybrids)

    coverage_summary: dict[str, dict[str, Any]] = {}
    for mod_name, mod_envs in modality_env_sets.items():
        covered = authoritative_envs & mod_envs
        missing = sorted(authoritative_envs - mod_envs)
        extra = sorted(mod_envs - authoritative_envs)
        coverage_summary[mod_name] = {
            "covered_envs": len(covered),
            "missing_envs": len(missing),
            "extra_non_authoritative_envs": len(extra),
            "coverage_pct": round(len(covered) / max(len(authoritative_envs), 1) * 100.0, 2),
        }
        if missing:
            msg = f"Modality {mod_name!r} is missing {len(missing)}/{len(authoritative_envs)} authoritative environments."
            if mod_name in required_complete_env_modalities:
                report.errors.append(msg)
            else:
                report.warnings.append(msg + " (Known non-fatal missing modality; retain rows via left joins.)")
        if extra:
            report.warnings.append(
                f"Modality {mod_name!r} contains {len(extra)} extra environment(s) outside the authoritative set "
                "(must be excluded via template/trait-anchored left joins)."
            )

    covered_hybs = authoritative_hybrids & genotype_hybrids
    missing_hybs = authoritative_hybrids - genotype_hybrids
    coverage_summary["genotype_2k"] = {
        "covered_hybrids": len(covered_hybs),
        "missing_hybrids": len(missing_hybs),
        "coverage_pct": round(len(covered_hybs) / max(len(authoritative_hybrids), 1) * 100.0, 2),
    }
    if missing_hybs:
        msg = f"Genotype 2k panel is missing {len(missing_hybs)}/{len(authoritative_hybrids)} hybrids."
        if require_100pct_genotype_coverage:
            report.errors.append(msg)
        else:
            report.warnings.append(msg + " (Known historical limitation; do not discard trait rows during ingestion.)")

    report.metrics["modality_coverage"] = coverage_summary
    return report


def compare_train_test_schema_differences() -> dict[str, dict[str, list[str]]]:
    """Summarize verified structural schema differences between training and testing contracts."""
    pairs = [
        ("metadata", TRAIN_METADATA_SCHEMA, TEST_METADATA_SCHEMA),
        ("soil", TRAIN_SOIL_SCHEMA, TEST_SOIL_SCHEMA),
        ("weather_full_year", TRAIN_WEATHER_FULL_SCHEMA, TEST_WEATHER_FULL_SCHEMA),
        ("weather_seasons_only", TRAIN_WEATHER_SEASONS_SCHEMA, TEST_WEATHER_SEASONS_SCHEMA),
        ("ec", TRAIN_EC_SCHEMA, TEST_EC_SCHEMA),
    ]
    diffs: dict[str, dict[str, list[str]]] = {}
    for label, tr_s, te_s in pairs:
        tr_set, te_set = set(tr_s.required_columns), set(te_s.required_columns)
        diffs[label] = {
            "train_only": sorted(tr_set - te_set),
            "test_only": sorted(te_set - tr_set),
        }
    return diffs
