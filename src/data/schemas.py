"""Explicit declarative dataset schema contracts for G2F Maize Yield Prediction.

All contracts encode structural column expectations, key definitions,
granularity, nullability, missing-token rules, censored-value columns,
literal-string preservation columns, schema-drift policies, and known
historical data-quality exceptions without embedding competition-specific
counts or environment/hybrid identifiers.

Ingestion contracts preserve raw data faithfully and do NOT approve columns for
modeling; all leakage and feature eligibility restrictions remain enforced
downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Explicit missing-value tokens during raw ingestion.
# Deliberately excludes "None", "none", "N/A", etc. so meaningful agronomic
# strings (e.g., tillage method = "None") are never silently coerced to NaN.
EXPLICIT_MISSING_TOKENS: tuple[str, ...] = ("", "NA")

# Official APSIM EC base variables (23 families) and phenological stages (9)
EC_BASE_VARIABLES: tuple[str, ...] = (
    "TT",
    "CumTT",
    "Eo",
    "Eos",
    "Es",
    "ESW",
    "Flow",
    "Flux",
    "Infiltration",
    "PotInf",
    "PotRunoff",
    "Runoff",
    "SW",
    "T",
    "WaterTable",
    "CoverGreen",
    "CoverTotal",
    "LAI",
    "biomass",
    "yield",
    "SDR",
    "HI32",
    "CumHI32",
)

EC_PHENOLOGICAL_STAGES: tuple[str, ...] = (
    "GerEme",
    "EmeEnJ",
    "EnJFlo",
    "FloFla",
    "FlaFlw",
    "FlwStG",
    "StGEnG",
    "EnGMat",
    "MatHar",
)

# Note: In APSIM output, yield is produced across the 5 post-flag/reproductive stages
# (FlaFlw, FlwStG, StGEnG, EnGMat, MatHar), yielding 22*9 + 5 = 203 EC columns + Env = 204.
EC_YIELD_STAGES: tuple[str, ...] = ("FlaFlw", "FlwStG", "StGEnG", "EnGMat", "MatHar")

WEATHER_MEASUREMENT_COLUMNS: tuple[str, ...] = (
    "T2M",
    "T2M_MIN",
    "T2M_MAX",
    "ALLSKY_SFC_SW_DWN",
    "PS",
    "RH2M",
    "T2MDEW",
    "T2MWET",
    "WS2M",
    "ALLSKY_SFC_PAR_TOT",
    "QV2M",
    "GWETTOP",
    "GWETROOT",
    "GWETPROF",
    "ALLSKY_SFC_SW_DNI",
    "PRECTOTCORR",
)

SOIL_CENSORED_NUMERIC_COLUMNS: tuple[str, ...] = ("%H Sat", "%Na Sat")

SOIL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "E Depth",
    "1:1 Soil pH",
    "WDRF Buffer pH",
    "1:1 S Salts mmho/cm",
    "Texture No",
    "Organic Matter LOI %",
    "Nitrate-N ppm N",
    "lbs N/A",
    "Potassium ppm K",
    "Sulfate-S ppm S",
    "Calcium ppm Ca",
    "Magnesium ppm Mg",
    "Sodium ppm Na",
    "CEC/Sum of Cations me/100g",
    "%K Sat",
    "%Ca Sat",
    "%Mg Sat",
    "Mehlich P-III ppm P",
    "% Sand",
    "% Silt",
    "% Clay",
    "BpH",
    "Zinc ppm Zn",
    "Iron ppm Fe",
    "Manganese ppm Mn",
    "Copper ppm Cu",
    "Boron ppm B",
)

METADATA_NUMERIC_COLUMNS: tuple[str, ...] = (
    "Weather_Station_Latitude (in decimal numbers NOT DMS)",
    "Weather_Station_Longitude (in decimal numbers NOT DMS)",
    "Pounds_Needed_Grain_Moisture",
    "Latitude_of_Field_Corner_#1 (lower left)",
    "Longitude_of_Field_Corner_#1 (lower left)",
    "Latitude_of_Field_Corner_#2 (lower right)",
    "Longitude_of_Field_Corner_#2 (lower right)",
    "Latitude_of_Field_Corner_#3 (upper right)",
    "Longitude_of_Field_Corner_#3 (upper right)",
    "Latitude_of_Field_Corner_#4 (upper left)",
    "Longitude_of_Field_Corner_#4 (upper left)",
    "Cardinal_Heading_Pass_1",
)

METADATA_COMMON_COLUMNS: tuple[str, ...] = (
    "Year",
    "Env",
    "Experiment_Code",
    "Treatment",
    "City",
    "Farm",
    "Field",
    "Trial_ID (Assigned by collaborator for internal reference)",
    "Soil_Taxonomic_ID and horizon description, if known",
    "Weather_Station_Serial_Number (Last four digits, e.g. m2700s#####)",
    "Weather_Station_Latitude (in decimal numbers NOT DMS)",
    "Weather_Station_Longitude (in decimal numbers NOT DMS)",
    "Date_weather_station_placed",
    "Date_weather_station_removed",
    "Previous_Crop",
    "Pre-plant_tillage_method(s)",
    "In-season_tillage_method(s)",
    "Type_of_planter (fluted cone; belt cone; air planter)",
    "System_Determining_Moisture",
    "Pounds_Needed_Grain_Moisture",
    "Latitude_of_Field_Corner_#1 (lower left)",
    "Longitude_of_Field_Corner_#1 (lower left)",
    "Latitude_of_Field_Corner_#2 (lower right)",
    "Longitude_of_Field_Corner_#2 (lower right)",
    "Latitude_of_Field_Corner_#3 (upper right)",
    "Longitude_of_Field_Corner_#3 (upper right)",
    "Latitude_of_Field_Corner_#4 (upper left)",
    "Longitude_of_Field_Corner_#4 (upper left)",
    "Cardinal_Heading_Pass_1",
    "Irrigated",
    "Issue/comment_#1",
    "Issue/comment_#2",
    "Issue/comment_#3",
    "Issue/comment_#4",
    "Issue/comment_#5",
    "Issue/comment_#6",
    "Issue/comment_#7",
    "Issue/comment_#8",
)

TEST_METADATA_COLUMNS: tuple[str, ...] = (
    *METADATA_COMMON_COLUMNS[:30],
    "Date_Planted",
    "Plot_Area_ha",
    *METADATA_COMMON_COLUMNS[30:],
)


def expected_ec_feature_columns() -> tuple[str, ...]:
    """Return the 203 canonical EC variable-stage feature names."""
    cols: list[str] = []
    for var in EC_BASE_VARIABLES:
        stages = EC_YIELD_STAGES if var == "yield" else EC_PHENOLOGICAL_STAGES
        for stage in stages:
            cols.append(f"{var}_{stage}")
    return tuple(cols)


@dataclass(frozen=True)
class DatasetSchema:
    """Declarative ingestion and integrity contract for a single dataset."""

    name: str
    granularity: str
    primary_key: tuple[str, ...]
    required_columns: tuple[str, ...]
    optional_columns: tuple[str, ...] = ()
    non_nullable_columns: tuple[str, ...] = ()
    int_columns: tuple[str, ...] = ()
    float64_columns: tuple[str, ...] = ()
    float32_columns: tuple[str, ...] = ()
    censored_numeric_columns: tuple[str, ...] = ()
    date_string_columns: tuple[str, ...] = ()
    string_columns: tuple[str, ...] = ()
    preserve_literal_none_columns: tuple[str, ...] = ()
    exact_column_order: bool = False
    allow_unexpected_columns: bool = False
    duplicate_key_policy: str = "error"
    missing_value_tokens: tuple[str, ...] = EXPLICIT_MISSING_TOKENS
    encoding_candidates: tuple[str, ...] = ("utf-8",)
    approved_for_modeling_by_default: bool = False
    known_historical_exceptions: tuple[str, ...] = field(default_factory=tuple)


TRAIT_SCHEMA = DatasetSchema(
    name="train_trait",
    granularity="plot",
    primary_key=("Env", "Experiment", "Replicate", "Block", "Plot"),
    required_columns=(
        "Env",
        "Year",
        "Field_Location",
        "Experiment",
        "Replicate",
        "Block",
        "Plot",
        "Range",
        "Pass",
        "Hybrid",
        "Hybrid_orig_name",
        "Hybrid_Parent1",
        "Hybrid_Parent2",
        "Plot_Area_ha",
        "Date_Planted",
        "Date_Harvested",
        "Stand_Count_plants",
        "Pollen_DAP_days",
        "Silk_DAP_days",
        "Plant_Height_cm",
        "Ear_Height_cm",
        "Root_Lodging_plants",
        "Stalk_Lodging_plants",
        "Yield_Mg_ha",
        "Grain_Moisture",
        "Twt_kg_m3",
    ),
    non_nullable_columns=("Env", "Year", "Field_Location", "Experiment", "Replicate", "Plot", "Hybrid"),
    int_columns=("Year", "Replicate", "Plot"),
    float64_columns=("Plot_Area_ha", "Yield_Mg_ha"),
    float32_columns=(
        "Block",
        "Range",
        "Pass",
        "Stand_Count_plants",
        "Pollen_DAP_days",
        "Silk_DAP_days",
        "Plant_Height_cm",
        "Ear_Height_cm",
        "Root_Lodging_plants",
        "Stalk_Lodging_plants",
        "Grain_Moisture",
        "Twt_kg_m3",
    ),
    date_string_columns=("Date_Planted", "Date_Harvested"),
    string_columns=("Env", "Field_Location", "Experiment", "Hybrid", "Hybrid_orig_name", "Hybrid_Parent1", "Hybrid_Parent2"),
    known_historical_exceptions=(
        "Local checks and commercial hybrids have Yield_Mg_ha set to NA.",
        "Block may be nullable in some historical plots; pandas treats NaN==NaN in composite key deduplication.",
        "Multiple plots share (Env, Hybrid) due to genuine experimental field replication.",
        "Date_Harvested and all ten co-measured in-season/harvest traits are absent in testing and prohibited as test-time predictors.",
    ),
)

TRAIN_METADATA_SCHEMA = DatasetSchema(
    name="train_metadata",
    granularity="environment",
    primary_key=("Env",),
    required_columns=METADATA_COMMON_COLUMNS,
    non_nullable_columns=("Year", "Env"),
    int_columns=("Year",),
    float64_columns=METADATA_NUMERIC_COLUMNS,
    date_string_columns=("Date_weather_station_placed", "Date_weather_station_removed"),
    string_columns=tuple(
        c
        for c in METADATA_COMMON_COLUMNS
        if c not in ("Year", *METADATA_NUMERIC_COLUMNS, "Date_weather_station_placed", "Date_weather_station_removed")
    ),
    preserve_literal_none_columns=(
        "Previous_Crop",
        "Pre-plant_tillage_method(s)",
        "In-season_tillage_method(s)",
        "Irrigated",
        "Treatment",
    ),
    encoding_candidates=("utf-8", "latin-1"),
    known_historical_exceptions=(
        "Historical training metadata contains non-UTF-8 byte sequences requiring latin-1 decoding.",
        "Literal 'None' and 'none' in tillage columns denote zero tillage and must not be coerced to missing.",
        "Station placement/removal date columns occasionally contain literal 'All year'.",
        "Collaborator issue comments, station removal dates, and moisture-system fields are post-season/unapproved.",
    ),
)

TEST_METADATA_SCHEMA = DatasetSchema(
    name="test_metadata",
    granularity="environment",
    primary_key=("Env",),
    required_columns=TEST_METADATA_COLUMNS,
    non_nullable_columns=("Year", "Env", "Date_Planted", "Plot_Area_ha"),
    int_columns=("Year",),
    float64_columns=(*METADATA_NUMERIC_COLUMNS, "Plot_Area_ha"),
    date_string_columns=("Date_weather_station_placed", "Date_weather_station_removed", "Date_Planted"),
    string_columns=tuple(
        c
        for c in TEST_METADATA_COLUMNS
        if c
        not in (
            "Year",
            *METADATA_NUMERIC_COLUMNS,
            "Plot_Area_ha",
            "Date_weather_station_placed",
            "Date_weather_station_removed",
            "Date_Planted",
        )
    ),
    preserve_literal_none_columns=(
        "Previous_Crop",
        "Pre-plant_tillage_method(s)",
        "In-season_tillage_method(s)",
        "Irrigated",
        "Treatment",
    ),
    encoding_candidates=("utf-8", "latin-1"),
    known_historical_exceptions=(
        "Date_Planted and Plot_Area_ha appear at environment granularity in testing metadata rather than plot-level trait data.",
        "Collaborator comments include post-season weather narratives and external URLs that remain prohibited.",
    ),
)

_SOIL_ALL_COLUMNS: tuple[str, ...] = (
    "Year",
    "Env",
    "LabID",
    "Date Received",
    "Date Reported",
    "E Depth",
    "1:1 Soil pH",
    "WDRF Buffer pH",
    "1:1 S Salts mmho/cm",
    "Texture No",
    "Organic Matter LOI %",
    "Nitrate-N ppm N",
    "lbs N/A",
    "Potassium ppm K",
    "Sulfate-S ppm S",
    "Calcium ppm Ca",
    "Magnesium ppm Mg",
    "Sodium ppm Na",
    "CEC/Sum of Cations me/100g",
    "%H Sat",
    "%K Sat",
    "%Ca Sat",
    "%Mg Sat",
    "%Na Sat",
    "Mehlich P-III ppm P",
    "% Sand",
    "% Silt",
    "% Clay",
    "Texture",
    "BpH",
    "Zinc ppm Zn",
    "Iron ppm Fe",
    "Manganese ppm Mn",
    "Copper ppm Cu",
    "Boron ppm B",
    "Comments",
)

TRAIN_SOIL_SCHEMA = DatasetSchema(
    name="train_soil",
    granularity="environment",
    primary_key=("Env",),
    required_columns=_SOIL_ALL_COLUMNS,
    non_nullable_columns=("Year", "Env", "LabID"),
    int_columns=("Year",),
    float64_columns=SOIL_NUMERIC_COLUMNS,
    censored_numeric_columns=SOIL_CENSORED_NUMERIC_COLUMNS,
    date_string_columns=("Date Received", "Date Reported"),
    string_columns=("Env", "LabID", "Texture", "Comments"),
    preserve_literal_none_columns=("Texture", "Comments", "LabID"),
    known_historical_exceptions=(
        "No soil data was collected in 2014; soil modality coverage is intentionally partial.",
        "%H Sat and %Na Sat contain below-detection-limit censored strings such as '< 0.01' that must be preserved verbatim.",
        "Date Received and Date Reported record laboratory timing, not verified field sampling dates.",
    ),
)

TEST_SOIL_SCHEMA = DatasetSchema(
    name="test_soil",
    granularity="environment",
    primary_key=("Env",),
    required_columns=_SOIL_ALL_COLUMNS,
    non_nullable_columns=("Year", "Env", "LabID"),
    int_columns=("Year",),
    float64_columns=SOIL_NUMERIC_COLUMNS,
    censored_numeric_columns=SOIL_CENSORED_NUMERIC_COLUMNS,
    date_string_columns=("Date Received", "Date Reported"),
    string_columns=("Env", "LabID", "Texture", "Comments"),
    preserve_literal_none_columns=("Texture", "Comments", "LabID"),
    known_historical_exceptions=(
        "Raw official v2 soil file retains a leftover removed non-template environment row that must be excluded via template-anchored left joins.",
        "Micronutrients, Texture No, BpH, and Comments are completely missing in testing soil.",
        "Most active testing soil lab receipt dates occur after Date_Planted; field sampling dates are unverified.",
    ),
)


def _make_weather_schema(name: str, is_testing: bool, is_seasons_only: bool) -> DatasetSchema:
    exceptions = [
        "Direct join on Env alone to plot-level trait records causes many-to-many row multiplication and is prohibited.",
    ]
    if is_seasons_only:
        exceptions.append(
            "Historical seasons_only end dates align to harvest dates while testing ends at a fixed cutoff; harvest-aligned windows are prohibited."
        )
    if is_testing:
        exceptions.append(
            "Testing solar-radiation channels exhibit documented NASA POWER release-lag missingness prior to the non-radiation cutoff."
        )
    return DatasetSchema(
        name=name,
        granularity="environment_date",
        primary_key=("Env", "Date"),
        required_columns=("Env", "Date", *WEATHER_MEASUREMENT_COLUMNS),
        non_nullable_columns=("Env", "Date"),
        int_columns=("Date",),
        float64_columns=WEATHER_MEASUREMENT_COLUMNS,
        string_columns=("Env",),
        exact_column_order=True,
        known_historical_exceptions=tuple(exceptions),
    )


TRAIN_WEATHER_FULL_SCHEMA = _make_weather_schema("train_weather_full_year", is_testing=False, is_seasons_only=False)
TRAIN_WEATHER_SEASONS_SCHEMA = _make_weather_schema("train_weather_seasons_only", is_testing=False, is_seasons_only=True)
TEST_WEATHER_FULL_SCHEMA = _make_weather_schema("test_weather_full_year", is_testing=True, is_seasons_only=False)
TEST_WEATHER_SEASONS_SCHEMA = _make_weather_schema("test_weather_seasons_only", is_testing=True, is_seasons_only=True)

_EC_REQUIRED_COLUMNS: tuple[str, ...] = ("Env", *expected_ec_feature_columns())

TRAIN_EC_SCHEMA = DatasetSchema(
    name="train_ec",
    granularity="environment",
    primary_key=("Env",),
    required_columns=_EC_REQUIRED_COLUMNS,
    non_nullable_columns=("Env",),
    float64_columns=expected_ec_feature_columns(),
    string_columns=("Env",),
    known_historical_exceptions=(
        "Non-US environments lack SSURGO soil profiles and are absent from APSIM EC coverage.",
        "Simulated yield_*, biomass_*, *_MatHar, exact duplicate column pairs, and extreme SDR_* values remain unapproved pending temporal eligibility audit.",
    ),
)

TEST_EC_SCHEMA = DatasetSchema(
    name="test_ec",
    granularity="environment",
    primary_key=("Env",),
    required_columns=_EC_REQUIRED_COLUMNS,
    non_nullable_columns=("Env",),
    float64_columns=expected_ec_feature_columns(),
    string_columns=("Env",),
    known_historical_exceptions=(
        "Non-US active test environment lacks APSIM EC coverage.",
        "Unresolved simulated outputs, duplicate column pairs, and extreme positive SDR_* values persist and remain unapproved.",
    ),
)

GENOTYPE_2K_SCHEMA = DatasetSchema(
    name="genotype_2k_numeric",
    granularity="hybrid",
    primary_key=("Hybrid",),
    required_columns=("<Marker>",),
    non_nullable_columns=("<Marker>",),
    allow_unexpected_columns=True,
    known_historical_exceptions=(
        "TASSEL <Numeric> format uses a two-line header: line 1 is '<Numeric>', line 2 starts with '<Marker>' followed by SNP IDs.",
        "Original numeric encodings are scaled major-allele dosages in {0, 0.5, 1} with 'NA' missing tokens; compact int8 maps {0:0, 0.5:1, 1:2, NA:-1}.",
        "400kSites.vcf.gz remains strictly deferred and must not be extracted.",
    ),
)

SUBMISSION_TEMPLATE_SCHEMA = DatasetSchema(
    name="submission_template",
    granularity="environment_hybrid",
    primary_key=("Env", "Hybrid"),
    required_columns=("Env", "Hybrid", "Yield_Mg_ha"),
    non_nullable_columns=("Env", "Hybrid"),
    float64_columns=("Yield_Mg_ha",),
    string_columns=("Env", "Hybrid"),
    exact_column_order=True,
    allow_unexpected_columns=False,
    known_historical_exceptions=(
        "Original Yield_Mg_ha column must be entirely empty in the raw template.",
        "Original row ordering is authoritative and must be preserved for EvalAI submissions.",
    ),
)

SCHEMA_REGISTRY: dict[str, DatasetSchema] = {
    s.name: s
    for s in (
        TRAIT_SCHEMA,
        TRAIN_METADATA_SCHEMA,
        TEST_METADATA_SCHEMA,
        TRAIN_SOIL_SCHEMA,
        TEST_SOIL_SCHEMA,
        TRAIN_WEATHER_FULL_SCHEMA,
        TRAIN_WEATHER_SEASONS_SCHEMA,
        TEST_WEATHER_FULL_SCHEMA,
        TEST_WEATHER_SEASONS_SCHEMA,
        TRAIN_EC_SCHEMA,
        TEST_EC_SCHEMA,
        GENOTYPE_2K_SCHEMA,
        SUBMISSION_TEMPLATE_SCHEMA,
    )
}
