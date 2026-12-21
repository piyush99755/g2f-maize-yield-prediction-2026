"""Reusable, deterministic, leakage-safe dataset loaders for G2F Maize 2026.

Every loader enforces explicit schema validation, preserves meaningful literal
categorical tokens (e.g., "None"), preserves censored soil strings (e.g.,
"< 0.01"), refuses to silently discard malformed numeric values, avoids any
imputation/standardization/filtering/aggregation, and preserves scientific
precision for yields, coordinates, and environmental measurements.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.paths import resolve_testing_paths, resolve_training_paths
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

CENSORED_VALUE_PATTERN = re.compile(r"^[<>]=?\s*\d+(?:\.\d+)?$")
MISSING_GENOTYPE_SENTINEL = np.int8(-1)

# Exact mapping from valid TASSEL numeric tokens to compact int8 dosages
_GENO_TOKEN_TO_INT8: dict[str, int] = {
    "0": 0,
    "0.0": 0,
    "0.5": 1,
    "1": 2,
    "1.0": 2,
}


class SchemaDriftError(ValueError):
    """Raised when a dataset violates its required schema contract."""


class MalformedNumericValueError(ValueError):
    """Raised when a numeric column contains an unexpected non-numeric token."""


class InvalidGenotypeTokenError(ValueError):
    """Raised when the numeric 2k genotype file contains invalid headers or dosage tokens."""


@dataclass(frozen=True)
class Genotype2kData:
    """Compact int8 representation of the 2k numeric SNP matrix.

    Encoding:
        0  -> original dosage 0.0
        1  -> original dosage 0.5
        2  -> original dosage 1.0
       -1  -> missing genotype (explicitly separate from valid dosages)
    """

    hybrid_ids: np.ndarray
    marker_ids: np.ndarray
    dosages_int8: np.ndarray
    missing_sentinel: np.int8 = MISSING_GENOTYPE_SENTINEL
    tassel_header_line1: str = "<Numeric>"
    marker_header_token: str = "<Marker>"

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.dosages_int8.shape[0]), int(self.dosages_int8.shape[1]))

    @property
    def nbytes(self) -> int:
        return int(self.dosages_int8.nbytes + self.hybrid_ids.nbytes + self.marker_ids.nbytes)

    def roundtrip_to_float32(self) -> np.ndarray:
        """Convert compact int8 dosages back to original {0.0, 0.5, 1.0, NaN} scale."""
        out = np.full(self.dosages_int8.shape, np.nan, dtype=np.float32)
        valid = self.dosages_int8 != self.missing_sentinel
        out[valid] = self.dosages_int8[valid].astype(np.float32) * np.float32(0.5)
        return out


def _read_raw_csv_as_strings(
    path: Path,
    encoding_candidates: tuple[str, ...],
) -> tuple[pd.DataFrame, str]:
    """Read CSV strictly as raw strings with keep_default_na=False."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    last_err: UnicodeDecodeError | None = None
    for enc in encoding_candidates:
        try:
            df = pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                encoding=enc,
                low_memory=False,
            )
            return df, enc
        except UnicodeDecodeError as exc:
            last_err = exc
    raise UnicodeDecodeError(
        last_err.encoding if last_err else "utf-8",
        last_err.object if last_err else b"",
        last_err.start if last_err else 0,
        last_err.end if last_err else 0,
        f"Failed to decode {path} with encodings {encoding_candidates}",
    )


def _validate_header_against_schema(columns: list[str], schema: DatasetSchema) -> list[str]:
    """Validate required columns, order, and unexpected schema drift."""
    col_set = set(columns)
    missing = [c for c in schema.required_columns if c not in col_set]
    if missing:
        raise SchemaDriftError(
            f"[{schema.name}] Missing required columns ({len(missing)}): {missing[:10]}"
        )

    allowed = set(schema.required_columns) | set(schema.optional_columns)
    unexpected = [c for c in columns if c not in allowed]
    if unexpected and not schema.allow_unexpected_columns:
        raise SchemaDriftError(
            f"[{schema.name}] Unexpected columns detected ({len(unexpected)}): {unexpected[:10]}"
        )

    if schema.exact_column_order and tuple(columns) != schema.required_columns:
        raise SchemaDriftError(
            f"[{schema.name}] Column order mismatch: expected {list(schema.required_columns)}, got {columns}"
        )
    return unexpected


def _parse_numeric_series(
    raw_series: pd.Series,
    col_name: str,
    schema_name: str,
    missing_tokens: tuple[str, ...],
    target_dtype: str,
) -> pd.Series:
    """Parse raw string series to numeric strictly without silently dropping malformed values."""
    stripped = raw_series.str.strip()
    is_missing = stripped.isin(missing_tokens)
    non_missing = stripped[~is_missing]

    if len(non_missing) == 0:
        if target_dtype == "Int64":
            return pd.Series(pd.array([pd.NA] * len(raw_series), dtype="Int64"), index=raw_series.index)
        return pd.Series(np.full(len(raw_series), np.nan, dtype=target_dtype), index=raw_series.index)

    parsed_non_missing = pd.to_numeric(non_missing, errors="coerce")
    bad_mask = parsed_non_missing.isna()
    if bad_mask.any():
        bad_examples = non_missing[bad_mask].unique()[:5].tolist()
        raise MalformedNumericValueError(
            f"[{schema_name}] Column {col_name!r} contains malformed numeric tokens: {bad_examples}"
        )

    if target_dtype == "Int64":
        # Verify exact integer values (no fractional truncation)
        vals = parsed_non_missing.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)) or not np.all(np.floor(vals) == vals):
            bad_examples = non_missing[~(np.floor(vals) == vals)].unique()[:5].tolist()
            raise MalformedNumericValueError(
                f"[{schema_name}] Integer column {col_name!r} contains non-integer values: {bad_examples}"
            )
        out_arr = pd.array([pd.NA] * len(raw_series), dtype="Int64")
        out_arr[~is_missing.to_numpy()] = vals.astype(np.int64)
        return pd.Series(out_arr, index=raw_series.index)

    out_np = np.full(len(raw_series), np.nan, dtype=target_dtype)
    out_np[~is_missing.to_numpy()] = parsed_non_missing.to_numpy(dtype=target_dtype)
    return pd.Series(out_np, index=raw_series.index)


def _validate_and_preserve_censored_series(
    raw_series: pd.Series,
    col_name: str,
    schema_name: str,
    missing_tokens: tuple[str, ...],
) -> tuple[pd.Series, list[str]]:
    """Preserve censored tokens (e.g., '< 0.01') and valid numeric strings; reject malformed tokens."""
    stripped = raw_series.str.strip()
    is_missing = stripped.isin(missing_tokens)
    censored_tokens: list[str] = []

    out = raw_series.copy()
    out[is_missing] = pd.NA

    non_missing = stripped[~is_missing]
    parsed = pd.to_numeric(non_missing, errors="coerce")
    non_num = non_missing[parsed.isna()]
    for tok in non_num.unique().tolist():
        if CENSORED_VALUE_PATTERN.match(tok):
            censored_tokens.append(tok)
        else:
            raise MalformedNumericValueError(
                f"[{schema_name}] Censored-numeric column {col_name!r} contains malformed token {tok!r}"
            )
    return out.astype("object"), sorted(set(censored_tokens))


def _load_tabular_with_schema(
    path: Path,
    schema: DatasetSchema,
    validate_dtypes: bool = True,
) -> pd.DataFrame:
    """Load a tabular CSV using its declarative DatasetSchema contract."""
    raw_df, used_encoding = _read_raw_csv_as_strings(path, schema.encoding_candidates)
    _validate_header_against_schema(list(raw_df.columns), schema)

    if not validate_dtypes:
        raw_df.attrs["schema_name"] = schema.name
        raw_df.attrs["encoding"] = used_encoding
        return raw_df

    parsed_cols: dict[str, Any] = {}
    censored_summary: dict[str, list[str]] = {}
    missing_tokens = schema.missing_value_tokens

    int_set = set(schema.int_columns)
    f64_set = set(schema.float64_columns)
    f32_set = set(schema.float32_columns)
    censored_set = set(schema.censored_numeric_columns)

    for col in raw_df.columns:
        s = raw_df[col]
        if col in int_set:
            parsed_cols[col] = _parse_numeric_series(s, col, schema.name, missing_tokens, "Int64")
        elif col in f64_set:
            parsed_cols[col] = _parse_numeric_series(s, col, schema.name, missing_tokens, "float64")
        elif col in f32_set:
            parsed_cols[col] = _parse_numeric_series(s, col, schema.name, missing_tokens, "float32")
        elif col in censored_set:
            cleaned, c_tokens = _validate_and_preserve_censored_series(s, col, schema.name, missing_tokens)
            parsed_cols[col] = cleaned
            if c_tokens:
                censored_summary[col] = c_tokens
        else:
            # String / date-string column: convert ONLY explicit missing tokens ("", "NA") to pd.NA,
            # preserving literal "None", "none", "All year", etc. verbatim!
            is_missing = s.str.strip().isin(missing_tokens)
            out_s = s.astype("object").copy()
            out_s[is_missing] = pd.NA
            parsed_cols[col] = out_s

    df = pd.DataFrame(parsed_cols, index=raw_df.index)
    df.attrs["schema_name"] = schema.name
    df.attrs["encoding"] = used_encoding
    df.attrs["censored_tokens"] = censored_summary
    df.attrs["approved_for_modeling"] = schema.approved_for_modeling_by_default
    return df


def load_training_trait(
    path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Load 1_Training_Trait_Data_2014_2025.csv under TRAIT_SCHEMA without aggregation or imputation."""
    csv_path = path if path is not None else resolve_training_paths(project_root=project_root)["trait"]
    return _load_tabular_with_schema(csv_path, TRAIT_SCHEMA)


def load_metadata(
    split: str = "train",
    path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Load training or official v2 testing metadata preserving literal 'None' tokens."""
    if split == "train":
        csv_path = path if path is not None else resolve_training_paths(project_root=project_root)["metadata"]
        return _load_tabular_with_schema(csv_path, TRAIN_METADATA_SCHEMA)
    if split == "test":
        csv_path = path if path is not None else resolve_testing_paths(project_root=project_root)["metadata"]
        return _load_tabular_with_schema(csv_path, TEST_METADATA_SCHEMA)
    raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'test'.")


def load_soil(
    split: str = "train",
    path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Load training or official v2 testing soil preserving censored tokens such as '< 0.01'."""
    if split == "train":
        csv_path = path if path is not None else resolve_training_paths(project_root=project_root)["soil"]
        return _load_tabular_with_schema(csv_path, TRAIN_SOIL_SCHEMA)
    if split == "test":
        csv_path = path if path is not None else resolve_testing_paths(project_root=project_root)["soil"]
        return _load_tabular_with_schema(csv_path, TEST_SOIL_SCHEMA)
    raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'test'.")


def load_weather(
    split: str = "train",
    variant: str = "full_year",
    path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Load training or official v2 testing daily weather (full_year or seasons_only)."""
    if variant not in ("full_year", "seasons_only"):
        raise ValueError(f"Unsupported weather variant {variant!r}; expected 'full_year' or 'seasons_only'.")
    key = f"weather_{variant}"
    if split == "train":
        csv_path = path if path is not None else resolve_training_paths(project_root=project_root)[key]
        schema = TRAIN_WEATHER_FULL_SCHEMA if variant == "full_year" else TRAIN_WEATHER_SEASONS_SCHEMA
        return _load_tabular_with_schema(csv_path, schema)
    if split == "test":
        csv_path = path if path is not None else resolve_testing_paths(project_root=project_root)[key]
        schema = TEST_WEATHER_FULL_SCHEMA if variant == "full_year" else TEST_WEATHER_SEASONS_SCHEMA
        return _load_tabular_with_schema(csv_path, schema)
    raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'test'.")


def load_ec(
    split: str = "train",
    path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Load training or official v2 testing APSIM environmental covariates without auto-approving features."""
    if split == "train":
        csv_path = path if path is not None else resolve_training_paths(project_root=project_root)["ec"]
        return _load_tabular_with_schema(csv_path, TRAIN_EC_SCHEMA)
    if split == "test":
        csv_path = path if path is not None else resolve_testing_paths(project_root=project_root)["ec"]
        return _load_tabular_with_schema(csv_path, TEST_EC_SCHEMA)
    raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'test'.")


def load_submission_template(
    path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Load official v2 submission template preserving exact row order and schema."""
    csv_path = path if path is not None else resolve_testing_paths(project_root=project_root)["submission_template"]
    df = _load_tabular_with_schema(csv_path, SUBMISSION_TEMPLATE_SCHEMA)
    df.attrs["original_row_order_preserved"] = True
    return df


def verify_genotype_roundtrip(
    dosages_int8: np.ndarray,
    expected_float32: np.ndarray,
    missing_sentinel: np.int8 = MISSING_GENOTYPE_SENTINEL,
) -> None:
    """Verify exact round-trip equivalence between compact int8 and original float32 dosages."""
    if dosages_int8.shape != expected_float32.shape:
        raise ValueError(f"Shape mismatch: {dosages_int8.shape} vs {expected_float32.shape}")
    missing_mask = dosages_int8 == missing_sentinel
    if not np.array_equal(missing_mask, np.isnan(expected_float32)):
        raise ValueError("Missing mask mismatch during genotype round-trip verification.")
    valid = ~missing_mask
    reconstructed = dosages_int8[valid].astype(np.float32) * np.float32(0.5)
    if not np.array_equal(reconstructed, expected_float32[valid]):
        raise ValueError("Non-missing dosage values failed exact round-trip equivalence.")


def verify_genotype_against_source_file(
    path: Path,
    geno_data: Genotype2kData,
) -> dict[str, Any]:
    """Independently stream-verify loaded int8 genotype matrix against original source tokens.

    Confirms exact alignment of TASSEL headers, hybrid IDs, marker IDs, missing tokens,
    and exact float reconstruction (0.5 * int8 == float(raw_token)) for every cell without
    allocating a second full matrix in memory.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Genotype source file not found: {path}")

    missing_set = set(GENOTYPE_2K_SCHEMA.missing_value_tokens)
    checked_rows = 0
    checked_valid_cells = 0
    checked_missing_cells = 0

    with path.open("r", encoding="utf-8", newline="") as fh:
        line1 = fh.readline().strip()
        if line1 != geno_data.tassel_header_line1:
            raise InvalidGenotypeTokenError(
                f"Header line-1 mismatch: file={line1!r} vs loaded={geno_data.tassel_header_line1!r}"
            )
        line2_tokens = fh.readline().rstrip("\r\n").split("\t")
        if not line2_tokens or line2_tokens[0] != geno_data.marker_header_token:
            raise InvalidGenotypeTokenError("TASSEL marker header token mismatch against source file.")
        file_markers = line2_tokens[1:]
        if len(file_markers) != len(geno_data.marker_ids) or any(
            m != str(lm) for m, lm in zip(file_markers, geno_data.marker_ids)
        ):
            raise InvalidGenotypeTokenError("Marker identifier sequence mismatch against source file.")

        n_markers = len(file_markers)
        for line_no, raw_line in enumerate(fh, start=3):
            stripped = raw_line.rstrip("\r\n")
            if not stripped:
                continue
            if checked_rows >= geno_data.dosages_int8.shape[0]:
                raise InvalidGenotypeTokenError("Source file has more hybrid rows than loaded matrix.")
            parts = stripped.split("\t")
            if len(parts) != n_markers + 1:
                raise InvalidGenotypeTokenError(
                    f"Line {line_no}: expected {n_markers + 1} fields, got {len(parts)}"
                )
            hyb_id = parts[0].strip()
            loaded_hyb = str(geno_data.hybrid_ids[checked_rows])
            if hyb_id != loaded_hyb:
                raise InvalidGenotypeTokenError(
                    f"Row {checked_rows}: hybrid ID mismatch (source={hyb_id!r}, loaded={loaded_hyb!r})"
                )

            loaded_row = geno_data.dosages_int8[checked_rows]
            for j, tok in enumerate(parts[1:]):
                t = tok.strip()
                val = int(loaded_row[j])
                if t in missing_set:
                    if val != int(geno_data.missing_sentinel):
                        raise InvalidGenotypeTokenError(
                            f"Row {checked_rows}, col {j}: source missing token {tok!r} encoded as {val}"
                        )
                    checked_missing_cells += 1
                else:
                    if val not in (0, 1, 2):
                        raise InvalidGenotypeTokenError(
                            f"Row {checked_rows}, col {j}: source token {tok!r} encoded as invalid int8 {val}"
                        )
                    expected_float = float(t)
                    reconstructed_float = val * 0.5
                    if reconstructed_float != expected_float:
                        raise InvalidGenotypeTokenError(
                            f"Row {checked_rows}, col {j}: source token {tok!r} ({expected_float}) "
                            f"!= reconstructed {reconstructed_float} from int8 {val}"
                        )
                    checked_valid_cells += 1
            checked_rows += 1

    if checked_rows != geno_data.dosages_int8.shape[0]:
        raise InvalidGenotypeTokenError(
            f"Row count mismatch: source={checked_rows}, loaded={geno_data.dosages_int8.shape[0]}"
        )

    return {
        "source_verified": True,
        "checked_rows": checked_rows,
        "checked_markers": int(geno_data.dosages_int8.shape[1]),
        "checked_valid_cells": checked_valid_cells,
        "checked_missing_cells": checked_missing_cells,
    }


def load_genotype_2k_numeric(
    path: Path | None = None,
    project_root: Path | None = None,
    verify_roundtrip: bool = True,
) -> Genotype2kData:
    """Stream-parse TASSEL <Numeric> 2k SNP file directly into compact int8 array.

    Encoding:
        0   <- original 0 / 0.0
        1   <- original 0.5
        2   <- original 1 / 1.0
       -1   <- missing ('NA' or '')

    Performs zero allele-frequency estimation, imputation, centering, scaling,
    PCA, GRM computation, or 400k VCF processing.
    """
    txt_path = (
        path
        if path is not None
        else resolve_training_paths(project_root=project_root)["genotype_2k_numeric"]
    )
    if not txt_path.is_file():
        raise FileNotFoundError(f"Genotype 2k numeric file not found: {txt_path}")

    with txt_path.open("r", encoding="utf-8", newline="") as fh:
        line1 = fh.readline()
        if not line1:
            raise InvalidGenotypeTokenError("Empty genotype file: missing TASSEL '<Numeric>' header line.")
        header1 = line1.strip()
        if header1 != "<Numeric>":
            raise InvalidGenotypeTokenError(
                f"Expected TASSEL line-1 header '<Numeric>', got {header1!r}"
            )

        line2 = fh.readline()
        if not line2:
            raise InvalidGenotypeTokenError("Missing TASSEL line-2 '<Marker>' header line.")
        header2_tokens = line2.rstrip("\r\n").split("\t")
        if not header2_tokens or header2_tokens[0] != "<Marker>":
            raise InvalidGenotypeTokenError(
                f"Expected TASSEL line-2 first column '<Marker>', got {header2_tokens[:1]!r}"
            )
        marker_ids_list = header2_tokens[1:]
        if not marker_ids_list:
            raise InvalidGenotypeTokenError("No marker columns found in TASSEL header.")
        if any(m.strip() == "" for m in marker_ids_list):
            raise InvalidGenotypeTokenError("Empty marker identifier detected in TASSEL header.")
        if len(set(marker_ids_list)) != len(marker_ids_list):
            raise InvalidGenotypeTokenError("Duplicate marker identifiers detected in TASSEL header.")

        n_markers = len(marker_ids_list)
        hybrid_ids_list: list[str] = []
        rows_int8: list[np.ndarray] = []

        # Stream rows line-by-line to keep peak RAM minimal (only int8 row buffers)
        missing_set = set(GENOTYPE_2K_SCHEMA.missing_value_tokens)
        for row_idx, raw_line in enumerate(fh, start=3):
            stripped_line = raw_line.rstrip("\r\n")
            if not stripped_line:
                continue
            parts = stripped_line.split("\t")
            if len(parts) != n_markers + 1:
                raise InvalidGenotypeTokenError(
                    f"Line {row_idx}: expected {n_markers + 1} tab-separated fields, got {len(parts)}"
                )
            hyb_id = parts[0].strip()
            if hyb_id == "" or hyb_id in missing_set:
                raise InvalidGenotypeTokenError(f"Line {row_idx}: missing hybrid identifier.")

            row_arr = np.empty(n_markers, dtype=np.int8)
            row_expected = np.full(n_markers, np.nan, dtype=np.float32) if verify_roundtrip else None
            for j, tok in enumerate(parts[1:]):
                t = tok.strip()
                if t in missing_set:
                    row_arr[j] = MISSING_GENOTYPE_SENTINEL
                elif t in _GENO_TOKEN_TO_INT8:
                    encoded = _GENO_TOKEN_TO_INT8[t]
                    row_arr[j] = encoded
                    if row_expected is not None:
                        row_expected[j] = np.float32(float(t))
                else:
                    raise InvalidGenotypeTokenError(
                        f"Line {row_idx}, marker {marker_ids_list[j]!r}: invalid genotype dosage token {tok!r}"
                    )
            if row_expected is not None:
                # Verify exact round-trip against the original parsed source tokens row-by-row
                verify_genotype_roundtrip(row_arr, row_expected)
            hybrid_ids_list.append(hyb_id)
            rows_int8.append(row_arr)

    if not hybrid_ids_list:
        raise InvalidGenotypeTokenError("No hybrid genotype rows found after TASSEL headers.")

    dosages = np.vstack(rows_int8)
    hybrid_ids = np.asarray(hybrid_ids_list, dtype=object)
    marker_ids = np.asarray(marker_ids_list, dtype=object)

    if len(set(hybrid_ids_list)) != len(hybrid_ids_list):
        raise InvalidGenotypeTokenError("Duplicate hybrid identifiers detected in genotype file.")

    geno_data = Genotype2kData(
        hybrid_ids=hybrid_ids,
        marker_ids=marker_ids,
        dosages_int8=dosages,
        missing_sentinel=MISSING_GENOTYPE_SENTINEL,
        tassel_header_line1=header1,
        marker_header_token=header2_tokens[0],
    )

    return geno_data
