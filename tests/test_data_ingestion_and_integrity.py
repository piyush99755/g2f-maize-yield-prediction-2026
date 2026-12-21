"""Synthetic unit tests for Phase 4.1 data ingestion, schemas, paths, and integrity contracts.

All tests use purely synthetic temporary fixtures (zero real competition data,
zero competition-derived counts or identifiers).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.integrity import (
    compare_train_test_schema_differences,
    filter_auxiliary_to_active_envs,
    validate_cross_dataset_integrity,
    validate_genotype_integrity,
    validate_submission_template_contract,
    validate_tabular_integrity,
)
from src.data.loaders import (
    InvalidGenotypeTokenError,
    MISSING_GENOTYPE_SENTINEL,
    MalformedNumericValueError,
    SchemaDriftError,
    load_ec,
    load_genotype_2k_numeric,
    load_metadata,
    load_soil,
    load_submission_template,
    load_training_trait,
    load_weather,
    verify_genotype_roundtrip,
)
from src.data.paths import (
    AmbiguousDatasetPathError,
    resolve_training_paths,
    resolve_unique_file,
)
from src.data.schemas import (
    SUBMISSION_TEMPLATE_SCHEMA,
    TEST_METADATA_SCHEMA,
    TEST_SOIL_SCHEMA,
    TEST_WEATHER_FULL_SCHEMA,
    TRAIT_SCHEMA,
    TRAIN_EC_SCHEMA,
    TRAIN_METADATA_SCHEMA,
    TRAIN_SOIL_SCHEMA,
    TRAIN_WEATHER_FULL_SCHEMA,
)


def _write_csv(path: Path, columns: tuple[str, ...] | list[str], rows: list[dict[str, str]], encoding: str = "utf-8") -> Path:
    df = pd.DataFrame([{c: r.get(c, "") for c in columns} for r in rows], columns=list(columns))
    df.to_csv(path, index=False, encoding=encoding)
    return path


def _make_valid_trait_csv(path: Path) -> Path:
    rows = [
        {
            "Env": "SYN1_2020",
            "Year": "2020",
            "Field_Location": "SYN1",
            "Experiment": "EXP1",
            "Replicate": "1",
            "Block": "1",
            "Plot": "101",
            "Range": "1",
            "Pass": "2",
            "Hybrid": "P1/P2",
            "Hybrid_orig_name": "P1/P2",
            "Hybrid_Parent1": "P1",
            "Hybrid_Parent2": "P2",
            "Plot_Area_ha": "0.000912345",
            "Date_Planted": "5/1/20",
            "Date_Harvested": "10/1/20",
            "Yield_Mg_ha": "11.234567",
        },
        {
            "Env": "SYN1_2020",
            "Year": "2020",
            "Field_Location": "SYN1",
            "Experiment": "EXP1",
            "Replicate": "2",
            "Block": "1",
            "Plot": "102",
            "Hybrid": "P1/P2",
            "Yield_Mg_ha": "NA",
        },
    ]
    return _write_csv(path, TRAIT_SCHEMA.required_columns, rows)


def _make_valid_metadata_csv(path: Path, is_test: bool = False) -> Path:
    schema = TEST_METADATA_SCHEMA if is_test else TRAIN_METADATA_SCHEMA
    row = {
        "Year": "2026" if is_test else "2020",
        "Env": "SYN1_2026" if is_test else "SYN1_2020",
        "Experiment_Code": "SYN1",
        "Treatment": "Standard",
        "City": "Saint-Jean-sur-Richelieu" if not is_test else "Ames",
        "Previous_Crop": "Soybean",
        "Pre-plant_tillage_method(s)": "None",
        "In-season_tillage_method(s)": "none",
        "Weather_Station_Latitude (in decimal numbers NOT DMS)": "42.012345",
        "Weather_Station_Longitude (in decimal numbers NOT DMS)": "-93.654321",
        "Date_weather_station_placed": "All year",
        "Irrigated": "no",
    }
    if is_test:
        row["Date_Planted"] = "5/10/26"
        row["Plot_Area_ha"] = "0.000836128"
    return _write_csv(path, schema.required_columns, [row], encoding="latin-1" if not is_test else "utf-8")


def _make_valid_soil_csv(path: Path, envs: list[str] | None = None) -> Path:
    env_list = envs or ["SYN1_2020"]
    rows = []
    for idx, env in enumerate(env_list):
        rows.append(
            {
                "Year": env.split("_")[-1],
                "Env": env,
                "LabID": "Synthetic Lab",
                "Date Received": "6/1/20",
                "Date Reported": "6/3/20",
                "E Depth": "8",
                "1:1 Soil pH": "6.5",
                "%H Sat": "< 0.01" if idx == 0 else "12.0",
                "%Na Sat": "< 0.01" if idx == 0 else "1.0",
                "Texture": "Silt Loam",
            }
        )
    return _write_csv(path, TRAIN_SOIL_SCHEMA.required_columns, rows)


def _make_valid_weather_csv(path: Path, env: str = "SYN1_2026") -> Path:
    rows = [
        {
            "Env": env,
            "Date": "20260501",
            "T2M": "18.25",
            "T2M_MIN": "11.10",
            "T2M_MAX": "24.80",
            "ALLSKY_SFC_SW_DWN": "21.45",
            "PS": "98.12",
            "RH2M": "62.5",
            "T2MDEW": "10.2",
            "T2MWET": "14.1",
            "WS2M": "3.4",
            "ALLSKY_SFC_PAR_TOT": "112.5",
            "QV2M": "8.1",
            "GWETTOP": "0.52",
            "GWETROOT": "0.61",
            "GWETPROF": "0.64",
            "ALLSKY_SFC_SW_DNI": "19.8",
            "PRECTOTCORR": "0.0",
        },
        {
            "Env": env,
            "Date": "20260831",
            "T2M": "22.00",
            "T2M_MIN": "15.00",
            "T2M_MAX": "29.00",
            "ALLSKY_SFC_SW_DWN": "18.10",
            "PS": "98.05",
            "RH2M": "70.0",
            "T2MDEW": "16.0",
            "T2MWET": "19.0",
            "WS2M": "2.1",
            "ALLSKY_SFC_PAR_TOT": "",
            "QV2M": "11.2",
            "GWETTOP": "0.48",
            "GWETROOT": "0.55",
            "GWETPROF": "0.59",
            "ALLSKY_SFC_SW_DNI": "",
            "PRECTOTCORR": "4.2",
        },
    ]
    return _write_csv(path, TRAIN_WEATHER_FULL_SCHEMA.required_columns, rows)


def _make_valid_ec_csv(path: Path, env: str = "SYN1_2026") -> Path:
    row = {"Env": env}
    for col in TRAIN_EC_SCHEMA.float64_columns:
        row[col] = "1.25"
    return _write_csv(path, TRAIN_EC_SCHEMA.required_columns, [row])


def _make_valid_genotype_txt(path: Path) -> Path:
    lines = [
        "<Numeric>",
        "<Marker>\tS1_100\tS1_200\tS2_300\tS2_400",
        "P1/P2\t0\t0.5\t1\tNA",
        "P3/P4\t1.0\t0.0\t0.5\t0.5",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_valid_loading_precision_literal_none_and_censored_soil(tmp_path: Path) -> None:
    trait_df = load_training_trait(_make_valid_trait_csv(tmp_path / "trait.csv"))
    assert trait_df["Yield_Mg_ha"].dtype == np.float64
    assert trait_df["Plot_Area_ha"].dtype == np.float64
    assert np.isclose(trait_df.loc[0, "Yield_Mg_ha"], 11.234567)
    assert pd.isna(trait_df.loc[1, "Yield_Mg_ha"])  # No target imputation
    assert validate_tabular_integrity(trait_df, TRAIT_SCHEMA).ok

    # Literal "None" and "none" preserved in metadata (not turned into NaN)
    tr_meta = load_metadata("train", _make_valid_metadata_csv(tmp_path / "tr_meta.csv", is_test=False))
    assert tr_meta.loc[0, "Pre-plant_tillage_method(s)"] == "None"
    assert tr_meta.loc[0, "In-season_tillage_method(s)"] == "none"
    assert tr_meta.loc[0, "Date_weather_station_placed"] == "All year"
    assert tr_meta.attrs["approved_for_modeling"] is False
    assert validate_tabular_integrity(tr_meta, TRAIN_METADATA_SCHEMA).ok

    te_meta = load_metadata("test", _make_valid_metadata_csv(tmp_path / "te_meta.csv", is_test=True))
    assert validate_tabular_integrity(te_meta, TEST_METADATA_SCHEMA).ok

    # Censored soil values "< 0.01" preserved verbatim without error
    soil_df = load_soil("train", _make_valid_soil_csv(tmp_path / "soil.csv"))
    assert soil_df.loc[0, "%H Sat"] == "< 0.01"
    assert soil_df.loc[0, "%Na Sat"] == "< 0.01"
    soil_rep = validate_tabular_integrity(soil_df, TRAIN_SOIL_SCHEMA)
    assert soil_rep.ok
    assert any("censored" in w.lower() for w in soil_rep.warnings)

    weather_df = load_weather("test", "full_year", _make_valid_weather_csv(tmp_path / "w.csv"))
    assert weather_df["T2M"].dtype == np.float64
    assert pd.isna(weather_df.loc[1, "ALLSKY_SFC_PAR_TOT"])  # No weather imputation
    assert validate_tabular_integrity(weather_df, TEST_WEATHER_FULL_SCHEMA).ok

    ec_df = load_ec("train", _make_valid_ec_csv(tmp_path / "ec.csv"))
    assert ec_df.shape == (1, 204)
    assert validate_tabular_integrity(ec_df, TRAIN_EC_SCHEMA).ok


def test_missing_required_columns_unexpected_schema_and_malformed_numeric(tmp_path: Path) -> None:
    # Missing required column
    bad_sub = _write_csv(tmp_path / "bad_sub.csv", ["Env", "Hybrid"], [{"Env": "E1", "Hybrid": "H1"}])
    with pytest.raises(SchemaDriftError, match="Missing required columns"):
        load_submission_template(bad_sub)

    # Unexpected extra column
    extra_sub = _write_csv(
        tmp_path / "extra_sub.csv",
        ["Env", "Hybrid", "Yield_Mg_ha", "ExtraCol"],
        [{"Env": "E1", "Hybrid": "H1", "Yield_Mg_ha": "", "ExtraCol": "x"}],
    )
    with pytest.raises(SchemaDriftError, match="Unexpected columns"):
        load_submission_template(extra_sub)

    # Malformed numeric value is never silently discarded
    bad_soil = _make_valid_soil_csv(tmp_path / "bad_soil.csv")
    df_tmp = pd.read_csv(bad_soil, dtype=str, keep_default_na=False)
    df_tmp.loc[0, "1:1 Soil pH"] = "not_a_number"
    df_tmp.to_csv(bad_soil, index=False)
    with pytest.raises(MalformedNumericValueError, match="1:1 Soil pH"):
        load_soil("train", bad_soil)

    # Malformed non-censored token in censored soil column raises error
    bad_cens = _make_valid_soil_csv(tmp_path / "bad_cens.csv")
    df_c = pd.read_csv(bad_cens, dtype=str, keep_default_na=False)
    df_c.loc[0, "%H Sat"] = "approx_zero"
    df_c.to_csv(bad_cens, index=False)
    with pytest.raises(MalformedNumericValueError, match="%H Sat"):
        load_soil("train", bad_cens)


def test_duplicate_keys_and_missing_identifiers_detected(tmp_path: Path) -> None:
    dup_meta = _make_valid_metadata_csv(tmp_path / "dup_meta.csv", is_test=True)
    df = pd.read_csv(dup_meta, dtype=str, keep_default_na=False)
    df = pd.concat([df, df], ignore_index=True)
    df.to_csv(dup_meta, index=False)
    loaded = load_metadata("test", dup_meta)
    rep = validate_tabular_integrity(loaded, TEST_METADATA_SCHEMA)
    assert not rep.ok
    assert any("Duplicate primary/composite key" in e for e in rep.errors)

    # Missing Env identifier
    miss_sub = _write_csv(
        tmp_path / "miss_sub.csv",
        SUBMISSION_TEMPLATE_SCHEMA.required_columns,
        [{"Env": "", "Hybrid": "P1/P2", "Yield_Mg_ha": ""}],
    )
    sub_df = load_submission_template(miss_sub)
    sub_rep = validate_submission_template_contract(sub_df)
    assert not sub_rep.ok
    assert any("Non-nullable column 'Env'" in e for e in sub_rep.errors)


def test_tassel_genotype_parsing_int8_roundtrip_and_invalid_tokens(tmp_path: Path) -> None:
    geno_path = _make_valid_genotype_txt(tmp_path / "geno.txt")
    geno = load_genotype_2k_numeric(geno_path, verify_roundtrip=True)

    assert geno.shape == (2, 4)
    assert geno.dosages_int8.dtype == np.int8
    assert geno.missing_sentinel == MISSING_GENOTYPE_SENTINEL == np.int8(-1)
    assert list(geno.hybrid_ids) == ["P1/P2", "P3/P4"]
    assert list(geno.marker_ids) == ["S1_100", "S1_200", "S2_300", "S2_400"]
    np.testing.assert_array_equal(geno.dosages_int8[0], np.array([0, 1, 2, -1], dtype=np.int8))
    np.testing.assert_array_equal(geno.dosages_int8[1], np.array([2, 0, 1, 1], dtype=np.int8))

    # Verify exact float32 round-trip and separate missing sentinel
    rt = geno.roundtrip_to_float32()
    expected = np.array([[0.0, 0.5, 1.0, np.nan], [1.0, 0.0, 0.5, 0.5]], dtype=np.float32)
    verify_genotype_roundtrip(geno.dosages_int8, expected)
    np.testing.assert_allclose(rt[~np.isnan(expected)], expected[~np.isnan(expected)])
    assert np.isnan(rt[0, 3])
    assert validate_genotype_integrity(geno).ok

    # Bad TASSEL line-1 header
    bad_hdr = tmp_path / "bad_hdr.txt"
    bad_hdr.write_text("<NotNumeric>\n<Marker>\tM1\nH1\t0\n", encoding="utf-8")
    with pytest.raises(InvalidGenotypeTokenError, match="<Numeric>"):
        load_genotype_2k_numeric(bad_hdr)

    # Invalid dosage token (e.g., 2 instead of 0/0.5/1)
    bad_tok = tmp_path / "bad_tok.txt"
    bad_tok.write_text("<Numeric>\n<Marker>\tM1\nH1\t2\n", encoding="utf-8")
    with pytest.raises(InvalidGenotypeTokenError, match="invalid genotype dosage token"):
        load_genotype_2k_numeric(bad_tok)

    # Duplicate hybrid ID
    dup_hyb = tmp_path / "dup_hyb.txt"
    dup_hyb.write_text("<Numeric>\n<Marker>\tM1\nH1\t0\nH1\t1\n", encoding="utf-8")
    with pytest.raises(InvalidGenotypeTokenError, match="Duplicate hybrid"):
        load_genotype_2k_numeric(dup_hyb)

    # Duplicate marker ID
    dup_m = tmp_path / "dup_m.txt"
    dup_m.write_text("<Numeric>\n<Marker>\tM1\tM1\nH1\t0\t1\n", encoding="utf-8")
    with pytest.raises(InvalidGenotypeTokenError, match="Duplicate marker"):
        load_genotype_2k_numeric(dup_m)


def test_submission_row_order_expectations_and_missing_modality_handling(tmp_path: Path) -> None:
    sub_rows = [
        {"Env": "ENVB_2026", "Hybrid": "H2", "Yield_Mg_ha": ""},
        {"Env": "ENVA_2026", "Hybrid": "H1", "Yield_Mg_ha": ""},
        {"Env": "ENVB_2026", "Hybrid": "H1", "Yield_Mg_ha": ""},
    ]
    sub_path = _write_csv(tmp_path / "sub.csv", SUBMISSION_TEMPLATE_SCHEMA.required_columns, sub_rows)
    sub_df = load_submission_template(sub_path)
    # Row order preserved exactly (not sorted)
    assert list(zip(sub_df["Env"], sub_df["Hybrid"])) == [
        ("ENVB_2026", "H2"),
        ("ENVA_2026", "H1"),
        ("ENVB_2026", "H1"),
    ]

    exp_file = tmp_path / "expectations.json"
    exp_file.write_text(
        json.dumps(
            {
                "expected_rows": 3,
                "expected_unique_envs": 2,
                "expected_unique_hybrids": 2,
                "excluded_envs": ["ENVX_2026"],
            }
        ),
        encoding="utf-8",
    )
    rep = validate_submission_template_contract(
        sub_df,
        genotype_hybrid_ids={"H1", "H2", "H3"},
        expectations_path=exp_file,
    )
    assert rep.ok

    # Auxiliary soil table has missing active env (ENVB_2026) and leftover excluded env (ENVX_2026)
    soil_df = load_soil("test", _make_valid_soil_csv(tmp_path / "soil_te.csv", envs=["ENVA_2026", "ENVX_2026"]))
    active_envs = set(sub_df["Env"])
    filtered_soil, excluded = filter_auxiliary_to_active_envs(soil_df, active_envs)
    assert excluded == ["ENVX_2026"]
    assert set(filtered_soil["Env"]) == {"ENVA_2026"}

    # Missing optional modality (soil) emits warning, NOT fatal error
    cross = validate_cross_dataset_integrity(
        authoritative_envs=active_envs,
        authoritative_hybrids=set(sub_df["Hybrid"]),
        modality_env_sets={
            "metadata": {"ENVA_2026", "ENVB_2026"},
            "soil": set(soil_df["Env"]),
        },
        genotype_hybrids={"H1", "H2"},
        required_complete_env_modalities=("metadata",),
        require_100pct_genotype_coverage=True,
        split_label="synthetic_test",
    )
    assert cross.ok
    assert any("soil" in w and "missing" in w for w in cross.warnings)
    assert any("soil" in w and "extra environment" in w for w in cross.warnings)

    # Verified schema differences helper identifies relocated Date_Planted and Plot_Area_ha
    diffs = compare_train_test_schema_differences()
    assert diffs["metadata"]["test_only"] == ["Date_Planted", "Plot_Area_ha"]
    assert diffs["soil"]["train_only"] == [] and diffs["soil"]["test_only"] == []


def test_missing_and_ambiguous_dataset_paths(tmp_path: Path) -> None:
    d = tmp_path / "raw"
    d.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_unique_file(d, "*_Trait_*.csv")

    (d / "1_Trait_a.csv").write_text("Env\nE1\n", encoding="utf-8")
    (d / "1_Trait_b.csv").write_text("Env\nE1\n", encoding="utf-8")
    with pytest.raises(AmbiguousDatasetPathError, match="Ambiguous dataset match"):
        resolve_unique_file(d, "*_Trait_*.csv")

    # Missing training files fail cleanly with FileNotFoundError
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "training_dataset_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "active_version": "train_syn",
                "versions": {
                    "train_syn": {
                        "status": "active_official",
                        "directory": "data/raw/training/missing_dir",
                        "files": {"trait": "1_Trait.csv"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="directory missing"):
        resolve_training_paths(project_root=tmp_path, require_exists=True, config_path=cfg_path)


def test_genotype_source_token_verification_and_sha256_integrity(tmp_path: Path) -> None:
    from src.data.loaders import verify_genotype_against_source_file
    from src.data.smoke_validate import compute_file_sha256, verify_raw_file_checksums

    geno_path = _make_valid_genotype_txt(tmp_path / "geno_src.txt")
    geno = load_genotype_2k_numeric(geno_path, verify_roundtrip=True)

    # Independent second-pass verification against raw source tokens passes
    src_report = verify_genotype_against_source_file(geno_path, geno)
    assert src_report["source_verified"] is True
    assert src_report["checked_rows"] == 2
    assert src_report["checked_valid_cells"] == 7
    assert src_report["checked_missing_cells"] == 1

    # Corrupting an encoded cell is caught immediately by source-token verification
    geno.dosages_int8[0, 1] = np.int8(2)  # raw source token was 0.5 (int8=1)
    with pytest.raises(InvalidGenotypeTokenError, match="reconstructed"):
        verify_genotype_against_source_file(geno_path, geno)

    # Byte-level SHA-256 verification distinguishes file existence from verified/mismatch/unrecorded
    good_file = tmp_path / "good.csv"
    good_file.write_text("Env\nE1\n", encoding="utf-8")
    good_sha = compute_file_sha256(good_file)

    other_file = tmp_path / "unrecorded.csv"
    other_file.write_text("Env\nE2\n", encoding="utf-8")
    missing_file = tmp_path / "missing.csv"

    chk = verify_raw_file_checksums(
        {
            "good": good_file,
            "bad_digest": good_file,
            "unrecorded": other_file,
            "missing": missing_file,
        },
        recorded_digests={
            "good": good_sha,
            "bad_digest": "0" * 64,
        },
    )
    assert chk["good"]["file_exists"] is True and chk["good"]["byte_integrity_status"] == "verified"
    assert chk["bad_digest"]["file_exists"] is True and chk["bad_digest"]["byte_integrity_status"] == "mismatch"
    assert chk["unrecorded"]["file_exists"] is True and chk["unrecorded"]["byte_integrity_status"] == "no_reference_digest"
    assert chk["missing"]["file_exists"] is False and chk["missing"]["byte_integrity_status"] == "missing_file"

