# Project Journal — G2F Maize Yield Prediction 2026

This journal records chronological development milestones, technical concepts, implementation details, errors encountered, debugging notes, experiment observations, and lessons learned throughout the 2026 G2F Maize Genotype × Environment Prediction Competition.

---

## Entry Template

```markdown
## YYYY-MM-DD — [Milestone / Topic Title]

### Context & Objective
- What is being worked on and why.

### Technical Concepts & Implementation Details
- Key methods, design choices, or code paths introduced.

### Experiments & Observations
- Concrete, verified results (link to `reports/metrics/` or `configs/`).

### Errors, Debugging & Resolutions
- Issues encountered, root causes, and fixes applied.

### Lessons Learned & Next Steps
- Actionable takeaways and next concrete milestone.
```

---

## 2026-11-26 — Phase 1: Project Initialization

### Context & Objective
- Initialized the `g2f-maize-yield-prediction-2026` repository to establish a clean, reproducible engineering foundation before ingesting or inspecting competition datasets.
- Scope restricted strictly to project scaffolding, Python environment setup, `.gitignore` safeguards, documentation, and initial Git/GitHub configuration.

### Technical Concepts & Implementation Details
- **Directory Architecture:** Created modular separation between immutable raw data (`data/raw/training/`, `data/raw/testing/`), derived artifacts (`data/processed/`), reusable source packages (`src/data/`, `src/features/`, `src/models/`, `src/evaluation/`), configurations (`configs/`), experiments (`experiments/`), reporting (`reports/figures/`, `reports/metrics/`), submissions (`submissions/`), tests (`tests/`), notebooks (`notebooks/`), and project documentation (`docs/`).
- **Python Environment:** Provisioned an isolated `.venv` using **Python 3.11.9** with only the core exploration and baseline ML stack (`numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`, `ipykernel`, `pytest`, `pyarrow`). Deferred deep learning and advanced modeling libraries until justified by EDA and baseline benchmarks.
- **Jupyter Kernel:** Registered a dedicated project kernel (`g2f-maize-2026`) pointing to `.venv`.
- **Git & Data Hygiene:** Configured `.gitignore` to exclude virtual environments, caches, raw/processed datasets, model binaries, submissions, experiment artifacts, secrets, and temporary files while preserving empty directory placeholders via `.gitkeep`.

### Errors, Debugging & Resolutions
- **Stale Python 3.12 launcher entry:** `py -0p` listed Python 3.12 as the default launcher entry, but invoking `py -3.12 --version` failed because `<USER_HOME>\AppData\Local\Programs\Python\Python312\python.exe` was missing on disk. Resolved by targeting the verified Python 3.11.9 installation (`py -3.11 -m venv .venv`).

### Lessons Learned & Next Steps
- Always verify interpreter binaries directly before building virtual environments rather than relying solely on `py -0p` registry listings.
- **Next Step:** Complete remaining Phase 1 verification checks (Jupyter kernel execution, dependency verification, Git safety audit, and hardware assessment) before moving to Phase 2.

---

## 2026-11-26 — Phase 1: Environment Verification & Hardware Assessment

### Context & Objective
- Completed the remaining Phase 1 verification checks to confirm end-to-end Jupyter kernel execution, exact dependency alignment with `requirements.txt`, Git repository safety, and local hardware capacity prior to Phase 2.

### Verification Results

#### 1. Manual VS Code Verification (User-Confirmed)
- Virtual environment activation (`.venv`): **PASSED**
- Python `3.11.9`: **PASSED**
- NumPy, Pandas, Scikit-learn, and SciPy imports: **PASSED**
- Git status: clean and synchronized with `origin/main`
- `pip check`: No broken requirements found

#### 2. Jupyter Execution Smoke Test (`g2f-maize-2026` Kernel)
- Created a temporary synthetic notebook (`notebooks/_tmp_phase1_smoke_test.ipynb`) and executed all 4 cells programmatically via `nbclient` using the registered `g2f-maize-2026` kernel.
- **Active Kernel Interpreter:** `<PROJECT_ROOT>\.venv\Scripts\python.exe` (exact match with project `.venv`).
- **Python Version:** `3.11.9` (`MSC v.1938 64 bit (AMD64)`).
- **Verified Imports Inside Kernel:** `numpy`, `pandas`, `scipy`, `sklearn`, `matplotlib`, `pyarrow`.
- **Synthetic Computation:** Built a 5-element NumPy array (`[10.5, 11.2, 12.8, 9.5, 11.0]`) and Pandas DataFrame; computed verified mean `11.00`.
- **Plot Rendering:** Generated and rendered a Matplotlib figure to an in-memory PNG buffer (`10,233 bytes`, valid PNG header).
- **Cleanup:** Deleted the temporary notebook immediately after verification; `notebooks/` contains only `.gitkeep`.

#### 3. Dependency Verification (`requirements.txt` vs. `.venv`)
- Verified via `importlib.metadata` that all 10 direct dependencies installed in `.venv` match `requirements.txt` exactly:
  - `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `pyarrow==26.0.1`
  - `matplotlib==3.11.2`, `seaborn==0.13.2`, `scikit-learn==1.9.1`
  - `jupyter==1.1.1`, `ipykernel==7.4.0`, `pytest==9.2.0`

#### 4. Git Safety Audit
- Audited all 20 tracked files via `git ls-files`: confirmed zero raw datasets, processed datasets, credentials, virtual environment files, or model binaries are tracked.
- Ran `git fetch origin`: confirmed local `HEAD` (`31c489baed6406bb432c86ec4e80337db7895c3c`) matched `origin/main` (`31c489baed6406bb432c86ec4e80337db7895c3c`).
- Audited `.gitignore` via `git check-ignore -v --no-index`: confirmed protection for `data/raw/training/*`, `data/raw/testing/*`, `data/processed/*`, `.venv/`, model binaries (`*.pkl`), `submissions/*`, `experiments/*`, `.env`, and `secrets.*`.

#### 5. Hardware Specifications
- **Operating System:** Microsoft Windows 11 Home, Version `10.0.26200` (Build `26200`), 64-bit
- **CPU:** Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz — **6 physical cores / 12 logical processors**
- **System RAM:** **15.85 GB** total (`2.63 GB` available at measurement time)
- **GPU (Dedicated):** **NVIDIA GeForce GTX 1660 Ti** — **6,144 MiB (6 GB) dedicated VRAM** (`5,956 MiB` free via `nvidia-smi`; driver `616.92`)
- **GPU (Integrated):** Intel(R) UHD Graphics 630 (driver `30.0.101.1660`)
- **NVIDIA CUDA Availability:** NVIDIA driver (`616.92`) reports **CUDA UMD Version 13.4** via `nvidia-smi`. No standalone local CUDA Toolkit (`nvcc` not found on `PATH`; `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA` not present).
- **Project Drive (`C:`, NTFS):** **464.04 GB** total, **~21.07–21.90 GB** available free space at measurement time.

### Errors, Debugging & Resolutions
- **PowerShell inline quoting in smoke-test script:** First inline `-c` invocation failed because PowerShell interpreted an escaped single quote inside a double-quoted string (`PNG : The term 'PNG' is not recognized...`). Resolved cleanly by passing the smoke-test script via a single-quoted PowerShell here-string (`@' ... '@ | .\.venv\Scripts\python.exe -`) with zero shell interpolation.
- **Benign Windows ZMQ/IPKernel warnings during programmatic `nbclient` execution:** `zmq` emitted a `RuntimeWarning` regarding Windows `ProactorEventLoop` (handled automatically via Tornado's selector thread) and `IPKernelApp` logged a local TCP transport warning. All 4 notebook cells executed without errors and passed all assertions.
- **WMI 32-bit VRAM cap:** `Win32_VideoController.AdapterRAM` reported `4 GB` for the GTX 1660 Ti due to Windows WMI's 32-bit unsigned integer limit; verified true dedicated VRAM (`6,144 MiB`) directly with `nvidia-smi`.

### Lessons Learned & Next Steps
- **Resource Planning Note:** With `15.85 GB` system RAM (`2.63 GB` currently free), `6 GB` GPU VRAM, and `~21 GB` free disk space on `C:`, future Phase 2+ workflows should use memory-efficient formats (Parquet/PyArrow, compact numeric dtypes, chunked genomic loading), monitor disk usage carefully before caching large datasets or pretrained checkpoints, and close unnecessary background applications prior to heavy runs.
- **Next Step:** Phase 1 verification is complete. Proceed to Phase 2.1 (Training Dataset Inventory) upon approval.

---

## 2026-11-26 — Phase 2.1: Training Dataset Inventory

### Context & Objective
- Performed a strictly read-only filesystem metadata inventory of `data/raw/training/` after the raw competition training folder was copied locally.
- Verified file counts, sizes, nested paths, compression states, likely dataset categories (distinguishing verified metadata from filename assumptions), hardware/memory/storage constraints, recommended loading strategies, and Git ignore safety.

### Key Findings (Verified Filesystem Metadata)
- **Location:** All 9 dataset files reside inside `data/raw/training/Training_Data-20261123T123657Z-1-001/Training_Data/`.
- **Total Files & Storage:** **9 files** totaling **571.07 MB (MiB)** / **0.5577 GB (GiB)** (`598,808,324 bytes`; `598.81 MB` SI).
  - Tabular `.csv` files (6 files): `53.96 MB` combined — Trait (`35.54 MB`), Weather full-year (`11.64 MB`), Weather seasons-only (`6.10 MB`), EC (`0.54 MB`), Metadata (`0.11 MB`), Soil (`0.03 MB`).
  - Genotype files (3 files): `517.11 MB` combined (~90.6% of total) — `2kSites.vcf` (`58.28 MB`), `2kSites_numeric.txt` (`41.38 MB`), and gzip-compressed `400kSites.vcf.gz` (`417.45 MB`).
- **Documentation Files:** None present inside `data/raw/training/`.
- **Updated Free Disk Space (`C:`):** `20.49 GB` available (`464.04 GB` total).
- **Full Inventory Document:** Recorded in [docs/DATASET_INVENTORY.md](DATASET_INVENTORY.md).

### Hardware Risks & Notable Filename Observations
- **Primary Memory/Storage Risk:** `5_Genotype_Data_All_2014_2027_hybrids_400kSites.vcf.gz` (`417.45 MB` compressed) must **not** be extracted to uncompressed `.vcf` on disk (given only `20.49 GB` free on `C:`) and must **not** be loaded as a dense `float64`/string DataFrame into RAM (`15.85 GB` total; `2.63 GB` free during Phase 1 check). It requires chunked streaming directly from `.vcf.gz` with `int8`/`uint8` encoding.
- **Filename Observations to Verify in Phase 2.2:**
  - Soil filename covers `2015_2025` (omitting `2014`).
  - Two weather datasets exist (`full_year` vs. `seasons_only`).
  - Genotype filenames specify `All_2014_2027_hybrids`, requiring strict leakage safeguards when fitting any genotype preprocessing or dimensionality reduction.

### Git Safety Verification
- Verified all 9 dataset files individually via `git check-ignore -q --no-index` (`9/9` ignored).
- Verified `git status -uall -s` reports zero untracked or staged training data files.

### Errors, Debugging & Resolutions
- None encountered during Phase 2.1.

### Lessons Learned & Next Steps
- Separating the 2k-site numeric genotype panel (`41.38 MB`) from the 400k-site `.vcf.gz` panel (`417.45 MB`) gives a practical two-tier path: rapid low-memory baselines on `2kSites_numeric.txt`, followed by chunked streaming representations on `400kSites.vcf.gz` once baseline CV is established.
- **Next Step:** Proceed to Phase 2.2 (Phenotype and Trait Data EDA) upon approval.

---

## 2026-11-26 — Phase 2.2: Phenotype & Trait Data EDA

### Context & Objective
- Performed read-only exploratory data analysis exclusively on `1_Training_Trait_Data_2014_2025.csv` via [notebooks/01_trait_data_eda.ipynb](../notebooks/01_trait_data_eda.ipynb) using the `g2f-maize-2026` kernel.
- Documented complete aggregate findings, leakage risks, and open questions in [docs/TRAIT_DATA_EDA.md](TRAIT_DATA_EDA.md) and saved 5 non-sensitive aggregate plots under `reports/figures/`.

### Key Empirical Findings
- **Scale & Loading:** `203,185` observations × `26` columns; loaded with Pandas C engine (`low_memory=False`) using `58.65 MB` deep RAM.
- **Official EvalAI Target & Metric Verification:** Verified from `https://eval.ai/api/challenges/challenge/2742/` and `https://www.maizegxeprediction.org/about/` that `Yield_Mg_ha` is absolute grain yield in `Mg/ha` adjusted to `15.5%` moisture, and the competition metric is **average within-environment Pearson correlation ($r$)** (missing submission values disallowed; organizers may drop failed/unusual test environments or hybrids). Unspecified metric edge cases (environment weighting, constant predictions, minimum hybrids per environment, undefined Pearson $r$ handling) are explicitly marked **unresolved**.
- **Target (`Yield_Mg_ha`):** `192,974` valid finite numerical labels (`10,211` / `5.03%` `NaN`, `0` non-numeric, `0` `+inf`, `0` `-inf`, `0` zero, `0` negative), range `0.4282–23.2680 Mg/ha`, mean `9.7504`, median `9.9179`, SD `3.1278`, IQR `4.2209` (`7.7062–11.9271`), skewness `-0.2164`, `982` IQR-flagged tail observations (`0.51%`, retained untouched).
- **Missingness Patterns:** Highest missingness in `Root_Lodging_plants` (`35.13%`), `Stalk_Lodging_plants` (`28.14%`), `Silk_DAP_days` (`23.47%`), `Pollen_DAP_days` (`22.26%`), and `Twt_kg_m3` (`19.44%`). Missing target rate peaked in `2017` (`17.41%`) and environment `SCH1_2024` (`78.40%`), with **`0` environments** having entirely missing yield. Raw CSV missing tokens are strictly `"NA"` or `""`; `Plot == 999` (`57` rows) is a legitimate sequential plot number, not a sentinel code.
- **Granularity & Replicates:** `0` exact duplicate rows; `(Env, Experiment, Replicate, Block, Plot)` uniquely identifies all `203,185` field plots. Across `321` environments and `6,203` hybrids, there are **`132,635` unique `(Env, Hybrid)` pairs**: **`56,233`** (`42.40%`) with multiple observations (genuine experimental replicates), **`128,597`** (`96.96%`) with valid yield, and **`4,038`** (`3.04%`) without valid yield.
- **Temporal & Plot-Weighted Variance Structure:** Complete `2014–2025` coverage (24–30 environments/year). Plot-weighted variance decomposition across `192,974` valid plots yields **`57.37%` between-environment** and **`42.63%` within-environment** variation (note: within-environment variation combines genetic main effects, G × E interaction, field spatial heterogeneity, and plot-level residual noise — it must not be equated solely with genetic variance).
- **Provisional Leakage Safeguard:** Ten co-measured harvest/in-season trait columns (`Date_Harvested`, `Grain_Moisture`, `Twt_kg_m3`, `Stand_Count_plants`, `Pollen_DAP_days`, `Silk_DAP_days`, `Plant_Height_cm`, `Ear_Height_cm`, `Root_Lodging_plants`, `Stalk_Lodging_plants`) are **provisionally excluded from direct prediction inputs** pending verification of the 2026 test schema and permitted prediction-time information (logged in `DEC-004`).

### Errors, Debugging & Quality-Review Corrections
- **Windows CLI command-length limit:** Passing the full notebook-generation script inline via PowerShell triggered `The filename or extension is too long`. Resolved by using an external scratch script executed via `.venv\Scripts\python.exe`.
- **Matplotlib 3.11 deprecation warning:** Replaced `boxplot(..., vert=True)` with `orientation="vertical"`.
- **Phase 2.2 Quality Review Refinements:**
  1. Verified redundant `hybrid_yield` aggregation is absent from the committed notebook (only `hyb_meta` is used).
  2. Replaced hardcoded counts/year ranges in plot titles and Section 8 notebook summaries with live dynamically computed values (added dedicated dynamic summary code cell).
  3. Added explicit finite-value filtering (`np.isfinite`) and explicit `+inf` (`0`) / `-inf` (`0`) reporting for `Yield_Mg_ha`.
  4. Refined variance decomposition wording to **plot-weighted between-environment and within-environment variation**, explicitly noting that within-environment variance includes genetic, G × E, spatial, and plot-level residual noise.
  5. Documented official competition evaluation rules and explicitly marked unspecified Pearson $r$ edge cases (weighting, constant predictions, minimum hybrids, undefined $r$) as **unresolved**.
  6. Clarified actual EvalAI / `maizegxeprediction.org` data-sharing terms (open-access model publication does **not** automatically authorize broad dataset redistribution; logged conservative policy in `DEC-005`).
  7. Softened leakage exclusion of the 10 potentially outcome-derived traits to **provisional exclusion pending 2026 test-schema verification** (`DEC-004`).
  8. Re-executed `notebooks/01_trait_data_eda.ipynb` from a fresh `g2f-maize-2026` kernel (`20/20` code cells passed, `0` errors/warnings), cleared the 2 raw-record preview cell outputs, and verified zero raw plot records appear in the committed `.ipynb`.

### Lessons Learned & Next Steps
- Distinguish rigorously between plot-weighted within-environment variation and true genetic variance, and verify every competition rule (metric edge cases, data redistribution licensing, test schema availability) rather than extrapolating beyond official text.
- **Next Step:** Proceed to Phase 2.3 (Training Metadata EDA) upon approval.

---

## 2026-11-27 — Phase 2.3: Training Metadata EDA (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per updated Phase 2.3 policy, all data-derived statistics, counts, raw-record previews, and visualizations from the training metadata dataset are stored strictly locally (`docs/METADATA_EDA.md` and `reports/figures/local/`, both excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, reproducibility checks, leakage-review structure, and unresolved technical questions only.

### Context & Objective
- Built and verified [notebooks/02_metadata_eda.ipynb](../notebooks/02_metadata_eda.ipynb) to perform strictly read-only exploratory data analysis on the raw training metadata table (`2_Training_Meta_Data_2014_2025.csv`) and a read-only environment-key relationship audit against the previously inspected trait dataset (`1_Training_Trait_Data_2014_2025.csv`).
- Preserved all original raw files, avoided cleaning/imputation/merging/feature engineering/modeling, and did not inspect soil, weather, genotype, or environmental covariate datasets.

### Methodology & Implementation Details
- **Reproducible Loading & Dynamic Computation:** Resolved all dataset paths relative to the repository root, inspected headers and sample rows with Pandas' C engine prior to full load, and derived all summary metrics and visualization titles dynamically at runtime.
- **Schema, Sentinel & Parsing Audit:** Implemented dual-layer missingness inspection (both default-parsed dtypes and raw `keep_default_na=False` token scanning) plus finite/infinity validation on numeric columns — specifically designed to detect default Pandas NA-coercion traps (such as literal `"None"` in agronomic text fields) without altering raw values.
- **Granularity, Geographical & Management Audits:** Audited primary-key uniqueness on `Env`, identifier consistency across `Env`/`Year`/`Experiment_Code`/`City`, coordinate bounds and weather-station-vs-field-centroid Haversine diagnostics, cross-year location coordinate consistency, available date fields (confirming metadata date-column scope vs. trait-table planting/harvest/plot-area scope), diagnostic station-deployment durations, and free-text management/comment heterogeneity.
- **Read-Only Cross-Dataset Relationship Audit:** Audited `Env` overlap and many-to-one join cardinality using only required identifier and target columns from the trait table without creating or persisting any merged dataset.
- **Preliminary Eligibility & Leakage Taxonomy:** Classified all metadata columns across six categories (identifiers, potential geographical features, potential temporal features, potential management features, provisionally excluded post-harvest/outcome-derived/unavailable fields, and unknown fields requiring investigation), deferring final feature eligibility to 2026 test-schema verification (`DEC-008`).

### Errors, Debugging & Resolutions
- **Pandas deprecation warning (`Series.dt.dayofyear`):** Initial fresh-kernel execution emitted a `Pandas4Warning` for `.dt.dayofyear`. Replaced with `.dt.day_of_year` and re-executed cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings.
- **Notebook output stripping & Git hygiene:** Verified all code cells executed cleanly from a fresh kernel, archived complete data-derived findings and visualizations locally (`docs/METADATA_EDA.md`, `reports/figures/local/`), updated `.gitignore` to exclude local data-derived outputs, and stripped all cell outputs and execution counts from `notebooks/02_metadata_eda.ipynb` before committing.

### Unresolved Technical Questions (Tracked for Phase 2.4+ / Phase 3)
1. **Unmatched Environment Coverage:** Verify whether environments missing from metadata appear in weather, soil, or EC datasets before defining Phase 3 left-join fallback policies.
2. **2026 Test Metadata Schema:** Confirm which geographical, temporal, and management fields are populated and consistently defined in 2026 testing inputs.
3. **Coordinate & Date Quality Exceptions:** Investigate large weather-station-to-field-centroid discrepancies, cross-year coordinate spread within shared `Experiment_Code`s, asymmetric corner missingness, and station date-year mismatches before Phase 3 preprocessing.
4. **Custom NA-Parsing Rules:** Design explicit per-column `na_values` handling in Phase 3 so meaningful agronomic values (e.g., `"None"` indicating no tillage) are not silently coerced to missing `NaN`.
5. **Competition Data-Sharing Terms:** Retain data-derived statistics, notebook outputs, and visualizations locally until explicit data-sharing permissions are confirmed.

### Next Step
- Proceed to Phase 2.4 (Training Soil Data EDA) upon approval.

---

## 2026-11-27 — Phase 2.4: Training Soil Data EDA (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, counts, raw-record previews, and visualizations from the training soil dataset are stored strictly locally (`docs/SOIL_DATA_EDA.md` and `reports/figures/local/`, both excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, reproducibility checks, leakage/timing considerations, and unresolved technical questions only.

### Context & Objective
- Created and executed [notebooks/03_soil_data_eda.ipynb](../notebooks/03_soil_data_eda.ipynb) to perform strictly read-only exploratory data analysis on `3_Training_Soil_Data_2015_2025.csv`, plus a read-only cross-dataset environment coverage audit against the previously analyzed trait and metadata tables.
- Preserved all original files unmodified; did not clean, impute, normalize, aggregate, merge, engineer features, train models, or inspect weather, genotype, or environmental covariate files.

### Methodology & Implementation Details
- **Reproducible Loading & Dynamic Computation:** Resolved paths relative to the repository root, inspected headers and sample rows with Pandas' C engine prior to full load, and computed all summary statistics and figure titles dynamically at runtime.
- **Schema & Scientific Documentation:** Documented soil chemistry and texture measurements in beginner-friendly terms, explicitly separating header-verified units/methods from inferred agronomic meanings and undocumented codes/units.
- **Data Quality & Physical Plausibility Audits:** Inspected exact duplicates, identifier completeness, string-coerced numerical columns (specifically detecting laboratory below-detection-limit strings), raw CSV NA tokens (`keep_default_na=False`), explicit `+inf`/`-inf`/negative checks, date formats and year alignment, lab-panel block missingness, soil texture composition sums (`% Sand + % Silt + % Clay`), and cation saturation sums — without replacing or removing any values and without treating legitimate zeros as missing.
- **Granularity, Stability & Cross-Dataset Coverage Audits:** Audited `Env` primary-key uniqueness, sampling depth and lab distribution, diagnostic within-site cross-year variability (distinguishing stable physical/chemical properties from mobile seasonal nutrients), and read-only `Env` overlap across trait, metadata, and soil datasets by year (including 2014 absence and multi-year coverage gaps).
- **Preliminary Eligibility & Leakage Classification:** Classified all soil columns across six eligibility categories, flagging administrative/post-season fields (`Date Reported`, `Comments`) as provisional leakage risks and noting sampling-timing sensitivity for mobile nutrients (`DEC-009`).

### Verification & Output Hygiene
- Executed all code cells cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings.
- Archived complete data-derived findings locally in `docs/SOIL_DATA_EDA.md` and generated four local aggregate plots under `reports/figures/local/`.
- Added `docs/SOIL_DATA_EDA.md` to `.gitignore` and stripped all cell outputs and execution counts from `notebooks/03_soil_data_eda.ipynb` prior to commit.

### Unresolved Technical Questions (Tracked for Phase 2.5+ / Phase 3)
1. **2026 Test Soil Availability & Schema:** Confirm which soil variables, laboratories, and test environments are populated in 2026 testing files before finalizing soil feature inclusion.
2. **Missing-Year & Incomplete-Coverage Strategy:** Decide in Phase 3 how to handle missing soil coverage (including the complete absence of 2014 soil records and partial coverage in subsequent seasons) without inducing temporal leakage.
3. **Below-Detection-Limit Handling:** Define a reproducible Phase 3 conversion strategy for censored laboratory string tokens in saturation columns.
4. **Undocumented Units & Cross-Lab Equivalence:** Verify units for sampling depth, coding rules for numeric texture codes, and analytical equivalence across testing laboratories.
5. **Sampling-Timing Leakage Audit:** Assess whether late-season or post-season soil sampling affects mobile nutrient measurements relative to pre-season samples.

### Next Step
- Proceed to Phase 2.5 (Training Weather Data EDA) upon approval.

---

## 2026-11-28 — Phase 2.5: Training Weather Data EDA (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, counts, raw-record previews, and visualizations from the training weather datasets are stored strictly locally (`docs/WEATHER_DATA_EDA.md` and `reports/figures/local/`, both excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, verification checks, leakage considerations, and unresolved technical questions only.

### Phase 2.4 Closeout
- Documented five unresolved soil-data precautions in the local `docs/SOIL_DATA_EDA.md` report (physical site identity vs. `Experiment_Code`, unverified plausible outliers, hypothesis-only agronomic explanations, post-season sampling & cross-lab differences, and separation of micronutrient definitions from predictive eligibility) without rerunning or modifying soil data.

### Context & Objective
- Built and executed [notebooks/04_weather_data_eda.ipynb](../notebooks/04_weather_data_eda.ipynb) to inspect both daily training weather tables (`4_Training_Weather_Data_2014_2025_full_year.csv` and `4_Training_Weather_Data_2014_2025_seasons_only.csv`) alongside read-only environment and date audits against previously analyzed trait, metadata, and soil tables.
- Preserved all original files unmodified; did not clean, impute, concatenate, merge, engineer features, train models, or inspect genotype or environmental covariate datasets.

### Methodology & Implementation Details
- **Reproducible Dual-File Inspection:** Resolved paths relative to the repository root, inspected headers and sample rows prior to full loads with Pandas' C engine, and computed all statistics and plot titles dynamically.
- **Temporal & Subset Audits:** Verified `YYYYMMDD` date parsing, daily frequency, chronological sorting, per-environment start/end date spans, leap-year handling, `(Env, Date)` composite-key uniqueness, and cell-by-cell subset equivalence between `seasons_only` and `full_year` without combining the files.
- **Data Quality & Physical Plausibility Audits:** Inspected missingness by variable/year/environment, raw NA/sentinel tokens (`keep_default_na=False`), raw numeric parsing errors, infinity checks, temperature ordering (`T2M_MIN <= T2M <= T2M_MAX`), dew-point/wet-bulb daily-mean exceedance magnitudes, non-negativity of precipitation/radiation/wind/pressure, humidity/wetness bounds, cross-year unit consistency, IQR outlier counts, and longest consecutive constant-value runs.
- **Cross-Dataset & Growing-Season Window Audits:** Evaluated four-table environment overlap (`Trait`, `Metadata`, `Soil`, `Weather`), quantified the many-to-many join hazard on `Env` alone, audited multi-planting/multi-harvest environments and `full_year` date coverage, and empirically tested the 14-day pre-planting and post-harvest `seasons_only` window alignment against trait planting/harvest dates.
- **Conceptual ML Framing:** Documented time-series aggregation, cumulative rainfall, growing degree days, heat/water stress, fixed vs. variable-length sequence modeling, and temporal/harvest-date leakage guardrails without implementing or locking in any feature definitions (`DEC-010`).

### Errors, Debugging & Resolutions
- **Pandas deprecation warning (`DataFrame.join` `lsuffix`/`rsuffix`):** Used `suffixes=(...)` instead of deprecated `lsuffix`/`rsuffix` arguments to ensure clean Pandas 3.1.1 execution with zero warnings.
- **Output stripping & Git hygiene:** Executed all code cells cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings, archived data-derived findings and six local figures under `docs/WEATHER_DATA_EDA.md` and `reports/figures/local/`, added `docs/WEATHER_DATA_EDA.md` to `.gitignore`, and stripped all cell outputs, execution counts, and execution metadata from `notebooks/04_weather_data_eda.ipynb`.

### Unresolved Technical Questions (Tracked for Phase 2.6+ / Phase 3)
1. **2026 Test Weather Schema & Cutoff Timing:** Verify whether 2026 testing includes `full_year`, `seasons_only`, or both, and confirm exact date boundaries before approving any temporal aggregation or sequence window.
2. **Harvest-Date Leakage in `seasons_only`:** Determine how to prevent `seasons_only` end dates or sequence lengths from leaking `Date_Harvested` during Phase 3–4 modeling.
3. **Unmatched Trait Environments Without Weather:** Audit whether trait environments missing weather appear in environmental covariates and establish a leakage-safe missing-weather strategy for Phase 3.
4. **Official Variable Units Verification:** Confirm inferred NASA POWER variable definitions and units against official competition documentation.
5. **Multi-Date Environments & Representation Choice:** Decide in Phase 3–4 how to align weather windows for environments with multiple planting/harvest dates and benchmark tabular temporal aggregations vs. sequence encoders under temporal CV.

### Next Step
- Proceed to Phase 2.6 (Genotype and SNP Data EDA) upon approval.

---

## 2026-11-28 — Phase 2.6: Genotype & SNP Data EDA (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, counts, raw-record previews, hybrid lists, and visualizations from the genotype datasets are stored strictly locally (`docs/GENOTYPE_DATA_EDA.md` and `reports/figures/local/`, both excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, verification checks, engineering guardrails, and unresolved technical questions only.

### Phase 2.5 Closeout
- Documented six unresolved weather-data precautions in local `docs/WEATHER_DATA_EDA.md` (official parameter/unit/provenance verification, preservation of plausible extremes, non-diagnostic interpretation of constant runs, distinction between chronological max date and latest seasonal DOY, harvest-aligned boundary & prediction-time eligibility audit, and retention of weather-missing environments).

### Context & Objective
- Built and executed [notebooks/05_genotype_data_eda.ipynb](../notebooks/05_genotype_data_eda.ipynb) to inspect both `2kSites` genotype files (`5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt` and `5_Genotype_Data_All_2014_2027_hybrids_2kSites.vcf`), perform a strictly bounded streaming safety inspection of `5_Genotype_Data_All_2014_2027_hybrids_400kSites.vcf.gz`, and audit read-only hybrid coverage against `1_Training_Trait_Data_2014_2025.csv`.
- Preserved all raw files untouched; did not extract or fully load the `400k` VCF, did not clean/impute/filter markers, did not implement PCA/GRM/modeling, and did not inspect environmental covariate files.

### Methodology & Implementation Details
- **Scientific Foundations & Encoding Verification:** Documented beginner-friendly genetics concepts while explicitly separating general diploid allele-dosage conventions (`{0, 1, 2}`) from dataset-specific encodings verified directly from raw text headers and full token scans (TASSEL `<Numeric>` format with `<Marker>` orientation and scaled major-allele dosage).
- **Genetic Data Quality Audit:** Audited duplicate hybrid/marker identifiers, raw NA tokens, missingness by hybrid and marker, heterozygosity per hybrid, constant/near-constant markers, minor allele frequency distributions, identical genotype profiles across distinct hybrid IDs (including reciprocal cross checks), and limitations of classical population-genetic assumptions (e.g., HWE) in F1 hybrid maize breeding panels.
- **2k VCF Investigation & Generalized Equivalence Proof:** Stream-parsed `2kSites.vcf` to audit all `##` metadata headers, fixed VCF fields (`CHROM`, `POS`, `ID`, `REF`, `ALT`, `QUAL`, `FILTER`, `INFO`, `FORMAT`), phasing notation (`/` vs. `|`), biallelic vs. multiallelic sites, and cell-by-cell numerical equivalence against `2kSites_numeric.txt` under both fixed (`REF=1`, `ALT=1`) and generalized site-major-allele dosage mappings (`DEC-011`).
- **400k VCF Streaming Safety Audit:** Inspected only `##` metadata headers, `#CHROM` sample identifiers, and a strictly bounded stream of the first 1,000 variant lines via `gzip.open` to verify sample alignment and project uncompressed disk and dense RAM footprints across `float64`, `float32`, `float16`, and `int8`.
- **Read-Only Hybrid Coverage & Leakage Clarification:** Audited exact matches, unmatched trait hybrids, genotype-only hybrids (`2014–2027`), case/whitespace/separator/reciprocal formatting discrepancies, and many-to-one left-join cardinality — clarifying that future hybrid genotypes in a shared reference file are not inherently leakage, whereas transductive preprocessing across all hybrids prior to CV would cause leakage.
- **Conceptual ML Framing:** Explained high-dimensionality, dense vs. sparse storage, genetic similarity, feature selection, PCA, GRMs/GBLUP, genomic prediction, $G \times E$ interactions, and neural/transformer trade-offs without implementing any modeling or preprocessing.

### Verification & Output Hygiene
- Executed all code cells cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings.
- Archived full data-derived findings in local `docs/GENOTYPE_DATA_EDA.md` and generated three local figures under `reports/figures/local/`.
- Added `docs/GENOTYPE_DATA_EDA.md` to `.gitignore` and stripped all outputs, execution counts, and execution metadata from `notebooks/05_genotype_data_eda.ipynb`.

### Unresolved Technical Questions (Tracked for Phase 2.7+ / Phase 3)
1. **Case-Variant & Unmatched Trait Hybrids:** Decide in Phase 3 whether to reconcile case-only identifier mismatches conservatively and define fallback/indicator handling for trait hybrids without genotype records.
2. **Identical 2k Profiles Across Distinct Hybrid Names:** Verify in Phase 3 whether distinct hybrid names sharing identical 2k profiles (beyond reciprocal crosses) remain identical at 400k marker density.
3. **2k vs. 400k Modeling Trade-off & Chunked Streaming:** Benchmark the compact `2k` panel first before building chunked `int8` streaming pipelines for `400kSites.vcf.gz`.
4. **Fold-Local Imputation & Polarity Handling:** Enforce strictly training-fold-local imputation/PCA/GRM fitting and explicit allele-polarity handling whenever converting VCF files to numerical arrays.
5. **2026 Test Hybrid Coverage:** Verify exact genotype coverage of 2026 testing hybrids in Phase 3.

### Next Step
- Proceed to Phase 2.7 (Training Environmental Covariates EDA) upon approval.

---

## 2026-11-29 — Phase 2.7: Training Environmental Covariates EDA (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, counts, raw-record previews, environment lists, and visualizations from the environmental covariates dataset are stored strictly locally (`docs/ENVIRONMENTAL_COVARIATES_EDA.md` and `reports/figures/local/`, both excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, verification checks, provenance/leakage guardrails, and unresolved technical questions only.

### Phase 2.6 Closeout
- Documented seven unresolved genotype-data precautions in local `docs/GENOTYPE_DATA_EDA.md` (selected SNP identity vs. complete genomic identity, biological differences in reciprocal crosses, biallelic MAF vs. collapsed multiallelic frequency, case-only hybrid ID verification prior to normalization, preserving supplied encoding semantics, fold-specific inductive preprocessing default vs. transductive evaluation, and deferral of full 400k-marker processing).

### Context & Objective
- Built and executed [notebooks/06_environmental_covariates_eda.ipynb](../notebooks/06_environmental_covariates_eda.ipynb) to inspect `6_Training_EC_Data_2014_2025.csv` alongside read-only environment-key and diagnostic target audits against previously analyzed trait, metadata, soil, and weather tables.
- Preserved all raw files unmodified; did not clean, impute, remove features, run PCA/feature selection, create merged datasets, inspect testing datasets, or process 400k genotype markers.

### Methodology & Implementation Details
- **Reproducible Schema & Structural Decomposition:** Resolved paths relative to the repository root, inspected headers and sample rows prior to full load with Pandas' C engine, decomposed all columns across `<BaseVariable>_<PhenologicalStage>` families, and explicitly separated empirically verified structure from APSIM-style inferred definitions and unknown/ambiguous abbreviations (notably flagging `T_*`, `Flow_*`, `Flux_*`, `PotInf_*`, `PotRunoff_*`, and `WaterTable_*` for official confirmation rather than inventing definitions).
- **Data Quality, Granularity & Redundancy Audits:** Checked duplicate rows, `Env` primary-key uniqueness, distinct environments sharing identical EC feature vectors, missingness by variable/environment/year, raw CSV NA tokens (`keep_default_na=False`), numeric parsing errors, infinities, sentinels, constant/near-constant columns, bitwise-identical feature columns (`PotInf_*` vs. `PotRunoff_*`, `yield_EnGMat` vs. `yield_MatHar`, `HI32_GerEme` vs. `CumHI32_GerEme`), physical plausibility (including negative and extreme `SDR_*` ratios), full pairwise Pearson correlation structure, and high-correlation feature clusters.
- **Provenance, Simulated Yield & Cross-Dataset Audits:** Audited simulated `yield_*` conceptually and diagnostically against environment-mean observed yield without approving or rejecting it prematurely (`DEC-012`), distinguished environment-level simulation outputs from plot-level `Yield_Mg_ha` under the within-environment Pearson $r$ metric, and ran a five-table read-only environment coverage audit (`Trait`, `Metadata`, `Soil`, `Weather`, `EC`) including cross-modality recovery checks.
- **Conceptual ML Framing & Provisional Eligibility:** Explained environmental covariates, derived features, crop simulation models, redundancy, multicollinearity, target proxies, prediction-time eligibility, and scientific feature engineering vs. learned representations, classifying columns provisionally into identifier, candidate, provisionally excluded, and unresolved groups pending 2026 test-schema audit.

### Verification & Output Hygiene
- Executed all code cells cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings.
- Archived full data-derived findings locally in `docs/ENVIRONMENTAL_COVARIATES_EDA.md` and generated four local figures under `reports/figures/local/`.
- Added `docs/ENVIRONMENTAL_COVARIATES_EDA.md` to `.gitignore` and stripped all cell outputs, execution counts, and execution metadata from `notebooks/06_environmental_covariates_eda.ipynb`.

### Unresolved Technical Questions (Tracked for Phase 2.8 / Phase 3)
1. **2026 Test EC Availability & Schema:** Confirm whether 2026 testing provides an EC table, which columns match training, and what share of 2026 test environments are covered.
2. **Official EC Provenance, Units & Ambiguous Variables:** Confirm simulation software/version, units, per-stage aggregation rules, exact definitions of `T`, `Flow`, `Flux`, `PotInf`/`PotRunoff`, `HI32`, and `WaterTable` zero encoding.
3. **Simulated `yield_*`, `biomass_*` & `*_MatHar` Leakage Review:** Verify whether simulator runs used observed harvest dates, cultivar-specific parameters, or historical yield calibration before approving or excluding simulated outputs.
4. **`SDR_*` Numerical Blowups & Negative Values:** Investigate root cause of negative and extreme `SDR` values before any Phase 3 preprocessing.
5. **Missing-EC Environment Strategy:** Design leakage-safe Phase 3 handling for trait environments absent from EC (especially non-US locations) without dropping plot rows.

### Next Step
- Proceed to Phase 2.8 (Testing Dataset Inspection and Training Compatibility Audit) upon approval.

---

## 2026-11-29 — Phase 2.8: Testing Dataset Inspection & Training Compatibility Audit (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, counts, environment/hybrid lists, compatibility counts, and visualizations from the 2026 testing datasets are stored strictly locally (`docs/TESTING_DATA_EDA.md` and `reports/figures/local/`, both excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, verification checks, structural compatibility discoveries, and unresolved technical questions only.

### Phase 2.7 Closeout
- Documented six unresolved environmental covariate precautions in local `docs/ENVIRONMENTAL_COVARIATES_EDA.md` (unverified simulation engine/units/aggregation rules, ambiguous abbreviations including `T_*`/`Flow_*`/`Flux_*`/`PotInf_*`/`PotRunoff_*`/`HI32_*`/`WaterTable_*`, exact duplicate columns and shared environment vectors, `SDR_*` numerical anomalies, unresolved simulated `yield_*`/`biomass_*`/`*_MatHar` provenance, and retention of missing-EC environments).

### Context & Objective
- Recursively inventoried `data/raw/testing/` (confirming presence of the official 2026 submission template, testing metadata, testing soil, full-year and seasons-only testing weather, and testing environmental covariates) and built/executed [notebooks/07_testing_data_eda.ipynb](../notebooks/07_testing_data_eda.ipynb) to audit schema compatibility, temporal cutoffs, genotype coverage (using only the smaller `2k` numeric file), generalization regimes, and feature eligibility against historical training datasets.
- Preserved all raw files unmodified; did not clean, impute, create merged tables, engineer features, train models, generate submissions, or process the `400k` VCF.

### Methodology & Key Structural Discoveries
- **Submission Template & Granularity Audit:** Verified exact column schema (`Env`, `Hybrid`, `Yield_Mg_ha`), primary-key uniqueness on `(Env, Hybrid)`, empty placeholder target column, and preservation of original template row order — confirming that prediction granularity is unique `(Env, Hybrid)` rather than plot-level replicates.
- **Metadata Relocation & Schema Alignment:** Confirmed that `Date_Planted` and `Plot_Area_ha` move from plot-level training trait records to environment-level testing metadata, while `Date_Harvested` and all co-measured harvest/in-season traits are absent in testing.
- **Soil Coverage & Timing Audit:** Audited schema identity, lab panel uniformity, sampling depth values, late post-planting soil receipt dates, and testing environment coverage gaps (`DEC-013`).
- **Weather Cutoff & Leakage Proof:** Audited daily granularity, per-variable missingness, and exact latest non-null dates across both full-year and seasons-only testing weather — confirming the November extraction cutoff, earlier solar-radiation cutoffs (including a mid-season single-day shortwave gap and an earlier late-summer cutoff for PAR and DNI), and the fundamental structural incompatibility between harvest-aligned historical `seasons_only` windows and fixed-cutoff testing `seasons_only` windows (`DEC-013`).
- **Genotype Coverage & Generalization Audit:** Audited 2026 testing hybrid coverage on `2kSites_numeric.txt`, reciprocal/identical selected 2k profiles, and location generalization explicitly distinguishing location identifiers (`Experiment_Code`) from verified physical GPS locations via Haversine proximity — confirming that unseen hybrids and unseen location–hybrid combinations dominate the 2026 evaluation grid and demonstrating concrete physical site relocation under reused `Experiment_Code` labels.
- **Testing EC & Distribution Shift Audit:** Verified identical 204-column schema, persistent exact column duplicates, persistent `SDR_*` anomalies, populated simulated `yield_*`/`biomass_*`, and two-sample KS distribution comparisons against training EC.
- **Training–Testing Feature Compatibility Inventory:** Synthesized a complete local feature compatibility inventory with mutually exclusive statuses (`Candidate`, `Provisionally Excluded`, `Unresolved`) and separate warning flags, explicitly deferring final feature approval to Phase 3–4 CV.

### Verification & Output Hygiene
- Executed all code cells cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings.
- Archived complete data-derived findings and compatibility inventory in local `docs/TESTING_DATA_EDA.md` and generated three local figures under `reports/figures/local/`.
- Added `docs/TESTING_DATA_EDA.md` to `.gitignore` and stripped all cell outputs, execution counts, and execution metadata from `notebooks/07_testing_data_eda.ipynb`.

### Unresolved Technical Questions (Tracked for Phase 2.9 / Phase 3)
1. **Leakage-Safe Weather Cutoff Alignment:** Define a unified Phase 3 weather aggregation cutoff matching testing availability across both non-radiation and earlier-truncated solar-radiation channels.
2. **EC Provenance & Simulated `yield_*` Policy:** Resolve whether EC simulated yield, biomass, and `*_MatHar` columns are eligible and safe to include after verifying simulation provenance and running CV ablations.
3. **Soil Missingness & Late-Sampling Policy:** Design Phase 3 handling for substantial testing soil missingness, post-planting sampling dates, and new sampling depth values without overfitting soil-available environments.
4. **Validation Scheme Design (Phase 3):** Construct temporal + unseen-hybrid + unseen-location grouped CV reflecting the true 2026 generalization mix (dominated by unseen hybrids and unseen location–hybrid pairs).

### Next Step
- Proceed to Phase 2.9 (Consolidated Exploratory Data Analysis and Data Readiness Assessment) upon approval.

---

## 2026-12-04 — Phase 2.9: Consolidated EDA & Data Readiness Assessment (Phase 2 Closeout)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, counts, compatibility inventories, risk evidence, and visualizations are archived strictly locally (`docs/CONSOLIDATED_EDA.md`, `docs/local/*`, and `reports/figures/local/`, all excluded via `.gitignore`) pending explicit clarification of competition data-sharing permissions. This committed journal entry records methodology, deliverables, phase governance, and readiness handoff only.

### Phase 2.8 Closeout
- Documented twelve unresolved testing-data and compatibility precautions in local `docs/TESTING_DATA_EDA.md` (distinguishing observed hybrid IDs from hybrids with valid historical yield labels, GPS proximity vs. identical physical fields, soil lab receipt vs. actual field sampling dates, KS test multiple-comparison/correlation/sample-size cautions, standardized mean-shift formula clarification, testing-only duplicate equality limits, mirroring weather/radiation cutoffs in validation, simulated yield/biomass availability vs. eligibility, planting-date/plot-area granularity differences, identical selected SNP profiles vs. full genomic identity, expanding the group inventory to exhaustive column level, and confirming Phase 3 as literature & pretrained model research).

### Context & Objective
- Built and executed [notebooks/08_consolidated_eda.ipynb](../notebooks/08_consolidated_eda.ipynb) as the final Phase 2 read-only consolidation across all historical training and 2026 testing datasets to quantify complete-case join loss, generate exhaustive machine-readable column-level and marker-level compatibility inventories, evaluate generalization structure (including valid-yield vs. ID-only history and historical cohort-rotation cycles), and establish a formal Leakage Risk Register and Phase 3 Research Question Register.
- Preserved all raw files unmodified; did not perform production preprocessing, cleaning, imputation, feature engineering, integrated dataset creation, model training, final validation split freezing, pretrained model downloads, literature searches, or full `400k` marker processing.

### Methodology & Deliverables Produced (Local Gitignored)
- **Consolidated 15-File Inventory & Relationship Architecture:** Cross-checked all training and testing datasets against Phases 2.1–2.8 and documented join keys, cardinalities, many-to-many daily weather hazards, and plot-to-`(Env, Hybrid)` granularity shifts (`docs/CONSOLIDATED_EDA.md` + local architecture diagram).
- **Consolidated Coverage & Complete-Case Join Loss Diagnostics:** Quantified progressive inner-join data loss across historical modalities and mapped testing environments missing multiple optional modalities, formally motivating mandatory left-join semantics and missing-modality learning (`DEC-014`).
- **Exhaustive Machine-Readable Compatibility Inventories:** Generated `docs/local/feature_compatibility_inventory.csv` (covering every original tabular column plus genotype file-level records) and `docs/local/genotype_2k_marker_inventory.csv` (covering every `2k` SNP marker with biallelic/multiallelic metadata), asserting 100% column coverage and strictly mutually exclusive primary statuses (`Candidate`, `Provisionally Excluded`, `Unresolved`) alongside separate identifier, target, leakage, redundancy, missingness, and provenance flags.
- **Generalization & Candidate Validation Synthesis:** Quantified observed-ID vs. valid-historical-yield distinction, parental inbred sharing diagnostics, and rolling historical unseen-hybrid cohort rotation patterns to propose four candidate validation strategies (year-based, hybrid-grouped, physical-site grouped, and combined year-plus-unseen-hybrid validation) without freezing splits prematurely.
- **Leakage Risk Register & Phase 3 Research Handoff:** Compiled `docs/local/LEAKAGE_RISK_REGISTER.md` (distinguishing confirmed incompatibilities, potential risks, and unresolved questions across twelve risk categories) and `docs/local/PHASE3_RESEARCH_QUESTIONS.md` (prioritizing eleven literature and pretrained-model research domains bounded by the competition date rule and local hardware constraints).

### Verification & Output Hygiene
- Executed all code cells in [notebooks/08_consolidated_eda.ipynb](../notebooks/08_consolidated_eda.ipynb) cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero warnings.
- Added `docs/CONSOLIDATED_EDA.md` and `docs/local/` to `.gitignore`, verified all local reports, CSV inventories, and figures remain untracked and ignored, and stripped all outputs, execution counts, and execution metadata from `notebooks/08_consolidated_eda.ipynb`.
- Updated `README.md` roadmap and project status to reflect Phase 2 completion and Phase 3 research handoff.

### Next Step
- **Phase 2 (Exploratory Data Analysis) is complete.** Await user approval before proceeding to **Phase 3 — Scientific Literature and Pretrained Model Research**.

---

## 2026-12-19 — Phase 2.10: Official Testing Dataset Update & Reconciliation (Workflow & Engineering Log)

> **Data-Sharing Guardrail (`DEC-007`):** Per repository policy, all data-derived statistics, SHA-256 file digests, exact row/cell diffs, environment/hybrid coverage counts, and visualizations from the updated testing dataset reconciliation are stored strictly locally (`docs/TESTING_DATA_RECONCILIATION.md`, versioned addenda in local `docs/TESTING_DATA_EDA.md`, `docs/CONSOLIDATED_EDA.md`, `docs/local/LEAKAGE_RISK_REGISTER.md`, and `reports/figures/local/`, all excluded via `.gitignore`). This committed journal entry records methodology, verification checks, engineering guardrails, and governance decisions only.

### Context & Objective
- Following the official December 15, 2026 competition testing update announcement, executed a strictly read-only reconciliation audit in [notebooks/09_testing_data_reconciliation.ipynb](../notebooks/09_testing_data_reconciliation.ipynb) comparing the preserved original testing baseline against the updated official testing archive and updated competition README without modifying, deleting, or overwriting any raw files.
- Did not repeat historical training EDA unnecessarily, did not perform data cleaning, imputation, feature engineering, model training, validation split freezing, or competition submissions, and did not extract or load the `400k` VCF file.

### Methodology & Key Structural Discoveries
- **Dual-Version Preservation & Read-Only In-Memory Reconciliation:** Verified recursively that both the original extracted testing folder and the newly downloaded updated testing archive coexist unmodified under `data/raw/testing/`. Verified distinct file versions via cryptographic SHA-256 digests and structural schema checks (never relying on timestamps alone) and streamed the updated CSVs directly from the archive in memory via Python's standard library `zipfile` module, enabling exact composite-key and cell-by-cell comparisons without altering raw files on disk.
- **Official README Change-Log & Provenance Parsing:** Extracted the competition README tables and change log directly from the `.docx` archive using Python's standard library (`zipfile` + `xml.etree.ElementTree`, zero added dependencies) to separate organizer-confirmed updates from independently verified file diffs and unresolved discrepancies. Confirmed official NASA POWER parameter units/release-lag explanations, APSIM NextGen generic simulation provenance for environmental covariates, soil laboratory column definitions, and PHG/TASSEL genotype provenance.
- **Template, Metadata, Soil, Weather, Genotype & EC Reconciliation:**
  - Verified exact submission template schema, composite `(Env, Hybrid)` key uniqueness, empty target column, relative row-ordering preservation, environment removals, and additional unscored row removals across retained environments.
  - Audited exact cell-by-cell metadata updates across retained environments (including improved management/plot-area/GPS completeness, date-typo and spreadsheet-format fixes, and newly populated post-season comments/external weather URLs reinforcing provisional exclusion).
  - Identified a critical discrepancy in the updated soil table: while new environments were added with zero edits to prior records, one removed environment remains present as a leftover row in the soil CSV — confirming that downstream pipelines must strictly anchor joins on the updated submission template rather than assuming identical environment sets across auxiliary files.
  - Confirmed exact bitwise/NaN equivalence across all retained environments for both weather files (`full_year` and `seasons_only`) and the environmental covariate table, preserving all previously established harvest-date, solar-radiation cutoff, and unresolved EC provenance guardrails (`DEC-012`, `DEC-013`).
  - Re-audited `2k` numeric genotype coverage, seen vs. unseen hybrids (with valid historical yield verification), parent-line familiarity, identical `2k` SNP profiles (distinguishing hybrid identity from selected-marker identity), physical GPS site proximity, updated multimodal complete-case loss, and historical even-year cohort alignment (`DEC-015`).

### Verification & Output Hygiene
- Executed all code cells in [notebooks/09_testing_data_reconciliation.ipynb](../notebooks/09_testing_data_reconciliation.ipynb) cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero stderr warnings.
- Archived full data-derived reconciliation tables and two local figures under `docs/TESTING_DATA_RECONCILIATION.md` and `reports/figures/local/`, appended versioned Phase 2.10 addenda to local `docs/TESTING_DATA_EDA.md`, `docs/CONSOLIDATED_EDA.md`, and `docs/local/LEAKAGE_RISK_REGISTER.md` (preserving all prior baseline records untouched), added `docs/TESTING_DATA_RECONCILIATION.md` and `*.docx` to `.gitignore`, and stripped all outputs, execution counts, and execution metadata from [notebooks/09_testing_data_reconciliation.ipynb](../notebooks/09_testing_data_reconciliation.ipynb).

### Operational Closure & Final Quality Review (`2026-12-19`)
- **Validated Versioned Extraction:** Validated archive member paths (preventing path traversal and overwrites) and safely extracted the official updated testing ZIP into `data/raw/testing/Testing_Data_v2_20261214/`, verifying every extracted CSV's SHA-256 digest byte-for-byte against its ZIP member while confirming that the archived `v1` folder (`data/raw/testing/Testing_Data/`), downloaded `.zip`, and updated README remain unmodified.
- **Explicit Versioned Testing Configuration:** Added [configs/testing_dataset_config.json](../configs/testing_dataset_config.json), [src/data/testing_config.py](../src/data/testing_config.py), and [tests/test_testing_config.py](../tests/test_testing_config.py) enforcing `v2_20261214` as the authoritative active testing release, designating its submission template as the prediction-row universe, enforcing template-anchored left joins to exclude leftover non-template auxiliary soil records without mutating raw files, and strictly prohibiting silent fallback to `v1` (verified via `pytest`).
- **Technical Clarifications Recorded in Local Reports:**
  - Distinguished unchanged original soil records belonging to retained active environments versus the unchanged original soil record belonging to a removed non-active environment (excluded via template-anchored left joins).
  - Reconciled historical rolling unseen-hybrid percentages between Phase 2.9 (plot-level valid-yield denominator) and Phase 2.10 (`(Env, Hybrid)` pair-level valid-yield denominator) alongside unique-hybrid and all-trait sensitivity definitions, demonstrating replication asymmetry on seen check hybrids while preserving all prior historical statistics intact.
  - Clarified that rolling even-year holdouts remain **promising provisional validation candidates supported by EDA** (not yet empirically validated or frozen).
  - Clarified that identical supplied EC records on retained environments demonstrate unchanged provided values rather than independent proof of whether APSIM was rerun.
- **Deep Committed-Content Audit & Hygiene:** Audited tracked files, notebook source, and Phase 2.10 diffs directly (beyond filename-only `.gitignore` checks), removed hardcoded data-derived constants and environment identifiers from [notebooks/09_testing_data_reconciliation.ipynb](../notebooks/09_testing_data_reconciliation.ipynb), redacted legacy personal local paths from Phase 1 journal lines, re-executed the notebook cleanly from a fresh `g2f-maize-2026` kernel with zero errors and zero stderr warnings, and stripped all outputs, execution counts, and execution metadata.

### Next Step
- **Phase 2.10 Operational Closure is complete.** Stop and await explicit instruction before beginning Phase 3 or Phase 4.

---

## 2026-12-19 — Phase 3: Focused Scientific Research & Model Selection (Research Synthesis & Architecture Log)

> **Data-Sharing Guardrail (`DEC-007`):** Detailed dataset-tied research syntheses, the comparative model selection matrix, the verified research paper register, and the Phase 4 implementation roadmap are stored locally under `docs/local/` (`PHASE_03_SCIENTIFIC_RESEARCH.md`, `RESEARCH_PAPER_REGISTER.md`, `MODEL_SELECTION_MATRIX.md`, `PROPOSED_IMPLEMENTATION_ROADMAP.md`, all excluded via `.gitignore`). This committed journal entry records research scope, verified peer-reviewed methodology, competition-rule findings, architectural selections, rejected alternatives, and hardware constraints without embedding competition data or data-derived statistics.

### Context & Objective
- Resumed from commit `f2fba0e` (active testing dataset `v2_20261214`) to execute strictly read-only scientific literature review, official competition-rule verification, pretrained-model eligibility screening, and hardware-aware model selection prior to Phase 4 engineering.
- Performed zero raw data modifications, zero cleaning/imputation/feature engineering, zero model training, zero package installations, zero pretrained model downloads, and zero competition submissions.

### Verified Competition Rules & Unresolved Interpretations
- **Confirmed Directly from `maizegxeprediction.org` (`/about/`) & Official README:** Equal (unweighted) arithmetic mean of per-location Pearson correlation coefficients (`Mean_r`) determines the winner; submissions must predict grain yield (`Mg/ha` at `15.5%` moisture) using `Public` EvalAI visibility (`December 15, 2026 – January 15, 2027`, max five submissions); any modeling strategy is permitted; external data must have been publicly and freely available on or before **February 1, 2026** (excluding G2F DOI releases); winners must release reproducible open-access code and non-G2F data.
- **Unresolved Interpretations Logged:**
  1. **Leaderboard Display vs. Final Scoring Policy:** The official `/about/` rules state that each team's highest-scoring submission is used for final evaluation, whereas the December 15 announcement notes the EvalAI leaderboard displays the most recent submission rather than necessarily the best. Policy: gate every upload strictly by local CV and ensure the final uploaded submission is always the highest-confidence model.
  2. **EvalAI Page Availability & Pretrained Models:** Automated fetch of the EvalAI challenge overview page returned HTTP `503` (marked temporarily inaccessible). Official rules do not explicitly name pretrained models, so any pretrained weights must conservatively satisfy the February 1, 2026 public-availability cutoff, zero contamination, and open-access reproducibility clauses.
  3. **Dataset Redistribution:** Official pages do not grant broad raw-dataset redistribution rights (`All Rights Reserved`), reinforcing `DEC-007`.

### Key Scientific Synthesis & Architectural Selections (`DEC-016`)
- **Multi-Paradigm Evidence from Previous G2F Studies:** Reviewed verified peer-reviewed G2F and quantitative-genetics studies — including Washburn et al. (2025, *Genetics*, `10.1093/genetics/iyae195`), Lopez-Cruz et al. (2023, *Nature Communications*, `10.1038/s41467-023-42687-4`), Kick et al. (2023, *G3*, `10.1093/g3journal/jkad006`), Kick & Washburn (2023, *in silico Plants*, `10.1093/insilicoplants/diad015`), Rogers & Holland (2022, *G3*, `10.1093/g3journal/jkab440`), Jarquín et al. (2021, *Frontiers in Genetics*, `10.3389/fgene.2020.592769`; 2014, *TAG*, `10.1007/s00122-013-2243-1`), Costa-Neto et al. (2021, *Heredity*, `10.1038/s41437-020-00353-1`; *G3*, `10.1093/g3journal/jkab040`), VanRaden (2008, `10.3168/jds.2007-0980`), Vitezica et al. (2013, `10.1534/genetics.113.155176`), Technow et al. (2014, `10.1534/genetics.114.165860`), Acosta-Pech et al. (2017, `10.1007/s00122-017-2898-0`), Millet et al. (2019, `10.1038/s41588-019-0414-y`), Möhring & Piepho (2009, `10.2135/cropsci2009.02.0083`), and Damesa et al. (2017, `10.2134/agronj2016.07.0395`).
- **Phenotype Preparation Strategy:** Selected two-stage analysis computing **within-environment Stage-1 BLUEs** (hybrids fixed, avoiding Stage-1 BLUP double shrinkage) with precision/replication weighting and within-environment centering/standardization ablations to align training loss directly with `Mean_r` while preserving realistic `Mg/ha` output scaling.
- **Tiered Model Ladder Selected:**
  1. *Minimal Baseline:* Fold-local additive Genomic Ridge / RR-BLUP (`2k` panel).
  2. *Intermediate Genomic:* Additive + orthogonal dominance GBLUP (`G_A + G_D`) + parental GCA/SCA + nonlinear genomic kernels (Gaussian RBF & Arc-Cosine level 1).
  3. *Advanced $G \times E$ & Multi-Paradigm Stack:* Factorized multi-kernel reaction-norm GBLUP using Khatri–Rao eigenvector-basis factorization (Lopez-Cruz et al., 2023) with modality-separated environmental kernels (weather, management, masked soil, ablated masked EC) paired with LightGBM and CatBoost trained on strictly nested fold-local OOF genetic features + leakage-safe agronomic stress features, combined via out-of-fold within-environment standardized ensembling.
- **Pretrained Models Screened & Rejected Alternatives:** Rejected plant DNA language models (`AgroNT`, `PlantCAD` / `PlantCAD2`) due to raw-sequence vs. SNP-dosage mismatch, local disk/VRAM infeasibility, and post-Feb-2026 release risk on `PlantCAD2`; rejected univariate time-series foundation models (`Chronos`, `TimesFM`); rejected post-Feb-2026 `TabICLv2` and dense plot-level covariance matrices (`O(n^2)` OOM). Retained lightweight from-scratch tabular deep learning (`TabM`/`RealMLP`) and subsampled `TabPFN v2` strictly as gated optional late-stage diversity experiments with explicit CV abandonment thresholds.
- **Critical Live Hardware Finding:** Live disk and RAM audit identified an urgent free-disk bottleneck on `C:` alongside limited free physical RAM. Documented mandatory pre-Phase-4 disk cleanup (`>= 15–20 GB` free) and strictly bounded factorized/matrix-free linear-algebra memory budgets (`< 1.5 GB` peak RAM for core models, zero `400k` VCF extraction).

### Next Step
- **Phase 3 (Scientific Research and Model Selection) is complete.** Stop and await human review and approval before beginning Phase 4 implementation.

---

## 2026-12-19 — Temporary Resource-Constrained Execution Mode (Pre-Phase 4 Operational Policy)

> **Policy Reference (`DEC-017`):** Phase 3 is approved subject to human-reviewed scientific corrections. Because a new external HDD has been ordered but has not yet arrived, the earlier `20 GB` free-disk recommendation is downgraded from an absolute blocker to an optional precondition for heavier downstream experiments, allowing safe lightweight Phase 4.1 development on existing hardware and installed dependencies.

### Operational Guardrails Implemented
- **Versioned Runtime Configuration ([configs/runtime_config.json](../configs/runtime_config.json)):** Declares `execution_mode = "resource_constrained_cpu"` with `device = "cpu"`, `use_existing_dependencies_only = true`, `allow_new_package_installs = false`, `allow_pretrained_downloads = false`, `allow_dense_plot_or_pair_covariance = false`, `use_persistent_cache = false`, `external_storage_root = null`, `allow_raw_duplication = false`, `allow_400k_vcf_extraction = false`, compact dtypes (`int8`/`float32` inputs, `float64` compact solver accumulators), chunked processing (`10,000`-row blocks), and explicit disk/RAM stability floors (`512 MB` hard disk stop and `512 MB` disk/RAM safety margins).
- **Pre-Flight Resource Guard & Storage Resolver ([src/data/runtime_guard.py](../src/data/runtime_guard.py)):**
  - Measures live free disk space, available system RAM (via stdlib OS APIs, zero extra dependencies), and optional GPU VRAM prior to every computational task.
  - Compares estimated peak RAM and disk requirements against live availability + stability margins and aborts safely (`ResourceConstraintError`) if resources are insufficient or Windows stability could be threatened.
  - Exposes `resolve_cache_dir()` so persistent caching and external HDD storage can be enabled later solely via `configs/runtime_config.json` without rewriting core pipeline code.
- **Unit Verification ([tests/test_runtime_guard.py](../tests/test_runtime_guard.py)):** Verifies default resource-constrained flags, zero-code-change external HDD cache switching, hard-stop budget enforcement on low disk/RAM, and live resource measurement.
- **Standing Non-Destructive & Scientific Guardrails Preserved:** Never delete existing datasets, virtual environments, project files, or research artifacts; save only essential source code, tests, compact evaluation results, and documentation; preserve all leakage-prevention (`LR-01`–`LR-15`) and Git safety (`DEC-007`) rules unchanged.

### Immediate Scope & Next Step
- Target before external HDD arrival: lightweight data preparation, evaluation infrastructure, and (if live resources permit) the first genomic Ridge / RR-BLUP baseline.
- **No model training has started.** Stop here and await the explicit Phase 4.1 implementation prompt.

---

## 2026-12-19 — Phase 4.1: Data Ingestion & Integrity Contracts (Engineering & Verification Log)

> **Data-Sharing Guardrail (`DEC-007`):** Real-data validation expectations (`docs/local/v2_template_expectations.json`), live hardware measurements, and Phase 4.1 real-data deferral details are stored strictly locally under `docs/local/PHASE_04_01_DATA_INGESTION.md` (excluded via `.gitignore`). Zero dataset-derived counts, environment/hybrid identifiers, or personal paths exist in tracked source code, tests, or documentation.

### Context & Objective
- Resumed from commit `3173f182b12d60bc296015a6da0211495f875dae` (active testing dataset `v2_20261214`) to convert prior EDA findings into executable, deterministic, memory-efficient data ingestion and integrity contracts under `src/data/` without modifying raw data, installing packages, creating persistent caches, or starting feature engineering/model training.

### Implementation Summary
- **Upgraded Resource Safety Reserves ([configs/runtime_config.json](../configs/runtime_config.json), [src/data/runtime_guard.py](../src/data/runtime_guard.py)):** Raised the internal disk safety reserve to `1.5 GiB` (`1,536 MiB`), raised the available RAM safety reserve to `1.0 GiB` (`1,024 MiB`), added mandatory internal system-drive verification even when external storage is configured later, added conservative numerical thread limiting (`max_num_threads = 4`), and implemented 64-bit Windows process RSS / peak working set measurement (`measure_process_memory_mb`).
- **Deterministic Path Configuration ([configs/training_dataset_config.json](../configs/training_dataset_config.json), [src/data/paths.py](../src/data/paths.py)):** Reused the versioned testing configuration (`v2_20261214`, no silent fallback to `v1`), added deterministic training path resolution with missing-file and ambiguous-match (`AmbiguousDatasetPathError`) validation, preserved raw files read-only, kept `400k` VCF deferred, and supported future `external_data_root` overrides.
- **Explicit Schema Contracts ([src/data/schemas.py](../src/data/schemas.py)):** Defined declarative `DatasetSchema` contracts for trait, training/testing metadata, training/testing soil, full-year/seasons-only weather, numeric `2k` genotype, training/testing EC, and official `v2` submission template — explicitly preserving meaningful literal categorical strings (`"None"`/`"none"`), censored soil detection-limit strings (`"< 0.01"`), high-precision measurement dtypes (`float64` for yields/coordinates/measurements), and marking ingested tables `approved_for_modeling = False` by default.
- **Reusable Loaders ([src/data/loaders.py](../src/data/loaders.py)):** Implemented strict, deterministic, zero-imputation/zero-filtering loaders for every supported dataset, raising `SchemaDriftError` on missing/unexpected columns, `MalformedNumericValueError` on unexpected non-numeric tokens, and `InvalidGenotypeTokenError` on bad TASSEL `<Numeric>`/`<Marker>` headers or invalid SNP dosages. Implemented streaming compact `int8` genotype loading (`0` for `0.0`, `1` for `0.5`, `2` for `1.0`, `-1` explicit missing sentinel) with chunked exact round-trip verification (`verify_genotype_roundtrip`).
- **Integrity & Cross-Key Validation ([src/data/integrity.py](../src/data/integrity.py), [src/data/smoke_validate.py](../src/data/smoke_validate.py)):** Implemented dataset-level uniqueness/nullability/finiteness validators, lightweight key-set cross-dataset coverage checks (zero merged tables, zero daily-weather-to-plot joins, non-fatal missing-modality warnings), `filter_auxiliary_to_active_envs`, externalized `v2` submission template validation via local Gitignored expectations, and a sequential resource-guarded smoke validation runner.
- **Phase 3 Scientific Clarifications Recorded:** Updated local `docs/local/PROPOSED_IMPLEMENTATION_ROADMAP.md` with all seven human-reviewed scientific clarifications (comparative evaluation of BLUEs/BLUPs/means, non-automatic leakage immunity of within-env adjustments, APSIM temporal eligibility preceding CV ablation, distinction between model publication dates and the February 1, 2026 external-data cutoff, location + scale restoration for standardized yield, provisional nature of unmeasured resource estimates, and experimental verification of ensemble superiority).

### Errors, Debugging & Resolutions
- **64-bit Windows `psapi.GetProcessMemoryInfo` handle truncation:** Initial live smoke check returned `null` for `process_rss_mb` because default `ctypes` `c_int` return type truncated the pseudo-handle from `GetCurrentProcess()`. Fixed by explicitly setting `restype = ctypes.c_void_p` and typed `argtypes`, restoring accurate live RSS and peak working set reporting.
- **Synthetic test fixture naming:** Strict numeric validation immediately caught synthetic non-numeric year tokens derived from placeholder names without `_<Year>` suffixes; updated synthetic fixture labels to valid `<Loc>_2026` strings. All **13 synthetic unit tests pass (`1.90s`)**.
- **Real-Data Smoke Validation Properly Deferred by Resource Guard (`DEC-018`):** Live pre-flight check measured internal `C:` free disk just below the mandatory `1.5 GiB` (`1,536 MiB`) safety reserve (while available RAM exceeded the `1.0 GiB` reserve). Per Phase 4.1 resource-safety rules, the guard was NOT bypassed; real-data smoke validation was cleanly deferred and documented as an active hardware blocker until internal disk free space exceeds `1.5 GiB`.

### Next Step
- **Phase 4.1 is complete (source code, contracts, and synthetic tests verified; real-data smoke validation cleanly deferred pending `>= 1.5 GiB` internal disk free space).** Stop and await human review before Phase 4.2.

---

## 2026-12-21 — Phase 4.2: Phenotype Preparation & Experimental Replication (Engineering & Verification Log)

> **Data-Sharing Guardrail (`DEC-007`):** Live hardware telemetry, real-data deferral details, and extended mathematical derivations are stored locally in `docs/local/PHASE_04_02_PHENOTYPE_PREPARATION.md` (excluded via `.gitignore`). Zero competition-derived counts, raw records, environment/hybrid identifiers, or personal paths exist in tracked source code, tests, or documentation.

### Context & Objective
- Resumed from commit `729a480d5f671215134484cf3d2a5b4a78233877` under active policies `DEC-017` and `DEC-018` (`>= 1.5 GiB` internal disk reserve, `>= 1.0 GiB` available RAM reserve, zero guard bypass).
- Hardened pending Phase 4.1 real-data smoke validation and implemented reusable, leakage-safe phenotype preparation functions in [src/data/phenotypes.py](../src/data/phenotypes.py) supporting multiple candidate target representations without prematurely locking the final modeling target.

### Implementation Summary
- **Phase 4.1 Validation Hardening ([src/data/loaders.py](../src/data/loaders.py), [src/data/smoke_validate.py](../src/data/smoke_validate.py)):**
  - Moved all `numpy`/`pandas`/`scipy`-backed imports in `smoke_validate.py` behind `apply_thread_limits(runtime_cfg)` so BLAS/OpenMP thread caps apply strictly before numerical library initialization (verified in a fresh Python subprocess: zero numerical modules imported at top level).
  - Added streaming byte-level SHA-256 verification (`compute_file_sha256`, `load_recorded_sha256_digests`, `verify_raw_file_checksums`) explicitly distinguishing `file_exists` from `byte_integrity_status` (`verified`, `mismatch`, `no_reference_digest`, `missing_file`).
  - Replaced self-reconstructing genotype round-trip checking in `load_genotype_2k_numeric` with genuine row-by-row verification against parsed raw source tokens plus an independent streaming second-pass verifier `verify_genotype_against_source_file`.
- **Reusable Phenotype Preparation Layer ([src/data/phenotypes.py](../src/data/phenotypes.py)):**
  - *Valid target selection (`select_valid_yield_observations`):* Selects finite `float64` observed targets without mutating raw inputs, without imputing missing values, and without removing biological outliers; explicitly audits `missing`, `malformed`, and `nonfinite` exclusions.
  - *Deterministic `(Env, Hybrid)` aggregation (`aggregate_env_hybrid_phenotypes`):* Computes mean, median, valid replicate count, total plot count, exclusion counts, unbiased sample variance/SD/SE (`ddof=1`), min, and max sorted deterministically by `(Env, Hybrid)`. Preserves `NaN` (never `0.0`) for single-observation groups and separates all-missing pairs into `all_missing_groups_df` so they are never used as supervised labels.
  - *Within-environment target transformations (`transform_within_environment_targets`):* Produces original-scale, centered, and standardized targets with pair-level statistics as default (avoiding overweighting heavily replicated checks), plus explicit `plot`-level and reliability-weighted unbiased variance options. Safely sets standardized targets to `NaN` (never `Inf` or silent `0.0`) for zero-variance and single-observation environments and flags that held-out environment parameters are unavailable at inference.
  - *Identifiable Within-Environment Fixed-Effect BLUE Candidate (`estimate_within_environment_blues`):* Solves each environment independently via nested blocking-stratum detection (`Experiment:Replicate:Block` $\to$ `Experiment:Replicate` $\to$ `Experiment`), exact hybrid-by-block bipartite graph connectedness checks ($C = 1$), exact residual df verification, and a compact $(K-1)\times(K-1)$ Schur-complement Cholesky solver under the sum-to-zero constraint $\sum \beta_k = 0$ (yielding exact equal-block-weighted marginal BLUEs and block-inverse BLUE SEs without arbitrary pseudoinverses). Supports explicit coarser-stratum downgrade and clearly labeled fallback to simple means whenever adjustment is not defensible.
  - *Candidate Precision & Replication Weights (`compute_candidate_precision_weights`):* Provides equal, replicate-count, $\sqrt{n}$, raw inverse-$\text{SE}^2$, environment-pooled precision, and BLUE inverse-$\text{SE}^2$ weight candidates with a strict zero-infinity invariant (`NaN` for single-observation and zero-variance groups unless an explicit positive floor is supplied).
  - *Stage-1 BLUP Deferral & Fold Isolation:* Documents Stage-1 BLUP benefits and double-shrinkage risks in `BLUP_DEFERRED_NOTES` without implementing a REML solver; separates `prepare_training_phenotypes` from `prepare_evaluation_targets` to enforce strict fold isolation.

### Verification, Errors & Live Resource Status
- **Bugs Identified & Fixed:** Replaced tautological `int8 -> float32 -> int8` self-comparison in `load_genotype_2k_numeric` with genuine raw-source-token comparison; removed top-level numerical imports in `smoke_validate.py` so `apply_thread_limits` always precedes library initialization.
- **Synthetic Unit Tests ([tests/test_phenotypes.py](../tests/test_phenotypes.py), [tests/test_data_ingestion_and_integrity.py](../tests/test_data_ingestion_and_integrity.py)):** Full `pytest -v` suite passed (**`22 passed in 8.62s`**), covering hand-calculable aggregation, `n=1` `NaN` variance/SE, pair vs. plot vs. weighted transforms, zero-variance/single-hybrid edge cases, exact balanced RCBD BLUEs, unbalanced/single-replicate BLUE recovery cross-checked against an independent dense OLS reference solver, disconnected/rank-deficient/zero-df fallbacks, zero-infinity weights, fold isolation, source-token genotype verification, and SHA-256 verification.
- **Real-Data Execution Status (`DEC-018` Guard Enforced):** Live `python -m src.data.smoke_validate` pre-flight check remained **deferred** without bypassing guards (internal disk cleared `1.5 GiB`, but live available RAM left `< 1.0 GiB` margin after subtracting the `350 MiB` provisional peak estimate). Per Phase 4.2 rules, real-data phenotype execution was NOT run before Phase 4.1 real-data smoke validation passes; verification is explicitly **synthetic-only with pending real-data acceptance**.

### Next Step
- **Phase 4.2 is complete (synthetic-verified; pending live resource clearance for Phase 4.1/4.2 real-data acceptance).** Stop and await human review before genotype preparation, environmental feature engineering, validation split construction, or model training.

---

## 2026-12-21 — Phase 4.2A: External HDD Integration & Real-Data Acceptance (Engineering & Verification Log)

> **Data-Sharing Guardrail (`DEC-007`):** Drive-specific local paths (`configs/local_storage.json`), migration checksum manifests (`docs/local/external_migration_manifest.json`, `docs/local/raw_file_sha256.json`), real-data smoke/phenotype JSON diagnostics, and all dataset-derived counts/identifiers are stored strictly locally under Gitignored paths. Zero personal paths, drive letters, competition records, or data-derived statistics exist in tracked files.

### Context & Objective
- Resumed from commit `34c95298694a57e4e4713c466a6581e994a22fed` to discover and confirm the external USB HDD, safely integrate external storage without silent fallbacks, perform copy-only SHA-256-verified dataset migration (preserving original internal-drive files), and execute the pending Phase 4.1 and Phase 4.2 real-data acceptance audits.

### Implementation Summary
- **External Storage Architecture ([src/data/external_storage.py](../src/data/external_storage.py), [configs/local_storage.example.json](../configs/local_storage.example.json), [configs/runtime_config.json](../configs/runtime_config.json), [src/data/runtime_guard.py](../src/data/runtime_guard.py), [src/data/paths.py](../src/data/paths.py)):**
  - Implemented standardized subdirectory layout (`raw`, `processed`, `cache`, `kernels`, `models`, `experiments`, `submissions`, `backups`) configured strictly via Gitignored `configs/local_storage.json` or `G2F_EXTERNAL_STORAGE_ROOT`.
  - Enforced hard boundaries (`StorageBoundaryError`), explicit missing-drive errors with zero silent fallback (`ExternalStorageUnavailableError`), explicit persistent-cache enablement and disk budgets (`CacheBudgetExceededError`; persistent caching kept **disabled**), and a separate configurable external-drive safety reserve alongside unchanged `1.5 GiB` internal disk and `1.0 GiB` RAM reserves.
  - Added copy-only SHA-256-verified migration (`migrate_raw_datasets_copy_only`) distinguishing previously verified digests from newly established baseline digests, preserving all source files unchanged, and refusing to extract compressed `400k` VCFs or overwrite differing destination files.
- **Real-Data Validation Runners & Tests ([src/data/phenotype_audit.py](../src/data/phenotype_audit.py), [tests/test_external_storage.py](../tests/test_external_storage.py)):**
  - Added a resource-guarded sequential Phase 4.2 phenotype & fixed-effect BLUE feasibility audit runner and five comprehensive synthetic unit tests covering storage layout, boundary escapes, disconnected-drive errors, cache budgets, copy-only migration integrity, and zero `v1` fallback.
  - Updated provisional phenotype-audit peak RAM estimate upward based on actual measured process peak working set.

### Bugs Caught & Fixed During Real-Data Acceptance
1. **Mixed-Type Metadata Schema Assumption ([src/data/schemas.py](../src/data/schemas.py)):** First live `smoke_validate` execution caught free-text collaborator notes and compass-direction strings inside `Pounds_Needed_Grain_Moisture` and `Cardinal_Heading_Pass_1`; both columns were moved from `METADATA_NUMERIC_COLUMNS` to verbatim `string_columns` preservation without silent coercion.
2. **Side-by-Side Versioned Digest Parsing ([src/data/smoke_validate.py](../src/data/smoke_validate.py)):** Fixed `load_recorded_sha256_digests` to distinguish explicit `v1 =` and `v2 =` entries appearing on the same Markdown line and added relative-path suffix lookup for unambiguous checksum verification against `raw_file_sha256.json`.
3. **Guard Error Message Compatibility ([src/data/runtime_guard.py](../src/data/runtime_guard.py)):** Preserved `'hard stop floor'` phrasing for internal/target drives while reporting `'external reserve floor'` for external volumes.

### Verification Status
- **External Storage Migration & Parity:** User confirmed external USB HDD before creating storage folders or copying files; copy-only migration completed with `0` SHA-256 mismatches, `0` source deletions, and compressed `400k` VCF kept unextracted.
- **Synthetic Unit Tests:** Full `pytest -v` suite passed (**`27 passed in 3.09s`**).
- **Phase 4.1 & Phase 4.2 Real-Data Acceptance:** Both `smoke_validate` (schema contracts, SHA-256 verification, pre-import thread capping, full source-token genotype verification, `v2` template contract, template-anchored exclusion of leftover non-template soil rows, non-fatal missing-modality audits) and `phenotype_audit` (exact EDA reconciliation, replication stats, pair/plot transforms, zero-infinity weights, per-environment BLUE connectedness/downgrade/fallback feasibility diagnostics) **PASSED** on real data loaded from external storage. Full numerical results are archived strictly locally in `docs/local/PHASE_04_02A_STORAGE_AND_REAL_DATA_ACCEPTANCE.md`.

### Scientific Caveats Preserved
- Connectedness ($C = 1$) establishes contrast estimability under the fixed-effects model, whereas positive residual degrees of freedom are required separately for residual variance and SE estimation.
- Differences between BLUEs and simple means do not prove adjustment automatically improves out-of-sample prediction accuracy; empirical CV comparison remains required.
- Diagonal BLUE inverse-variance weights remain an approximation because adjusted estimates sharing estimated block effects may be correlated.
- Original internal-drive raw datasets remain preserved pending separate explicit user approval for any future deletion.

### Next Step
- **Phase 4.2A is complete and accepted.** Stop and await human review before Phase 4.3, SNP imputation, GRM construction, environmental feature engineering, validation split construction, or model training.

---

## 2026-12-21 — Phase 4.3: Genotype Preparation & Genomic Relationship Kernels (Engineering & Verification Log)

> **Data-Sharing Guardrail (`DEC-007`):** Full genotype QC distributions, case-variant hybrid lists, chromosome/marker counts, parent-overlap diagnostics, GRM benchmarks, and the extreme BLUE adjustment follow-up are archived strictly locally in `docs/local/PHASE_04_03_GENOTYPE_PREPARATION.md` and `docs/local/phase_04_03_genotype_audit_result.json` (both excluded via `.gitignore`). Zero competition records, environment/hybrid identifiers, marker arrays, kernels, personal paths, or unapproved data-derived statistics are committed.

### Context & Objective
- Resumed from commit `cddeff336a4bdbe6efb91fedd5d3f6ef004c9aa9` using the configured external storage and unchanged resource guards (`DEC-017`, `DEC-018`, `DEC-020`) to implement leakage-safe genomic preprocessing, marker QC, VanRaden additive GRM, Vitezica orthogonal dominance GRM, and parent-aware feasibility utilities — plus the Phase 4.2 extreme BLUE-adjustment scientific follow-up — without training models, estimating variance components, or freezing final validation splits.

### Implementation Summary
- **VCF Fixed-Metadata & Identity Contracts ([src/data/genotypes.py](../src/data/genotypes.py)):**
  - Added streaming fixed-column VCF metadata parser (`parse_vcf_2k_marker_metadata`) reading only `CHROM`, `POS`, `ID`, `REF`, `ALT`, and sample IDs (never parsing full genotype strings).
  - Enforced unique IDs, compact `int8` dosage tokens (`0, 1, 2`, missing `-1`), exact numeric-to-VCF marker/sample alignment, and exact case-sensitive hybrid matching (never normalizing names or merging reciprocal crosses).
- **Marker QC & Duplicate Profiling:**
  - Implemented fold-local marker/hybrid QC (`compute_marker_qc`) strictly separating conventional biallelic MAF from collapsed non-major-allele frequency at confirmed multiallelic sites, detecting monomorphic/all-missing markers, and auditing collision-verified duplicate raw `int8` marker/hybrid profiles (missing sentinel preserved). No HWE filtering and no automatic removal of high-missingness hybrids.
- **Inductive Fit/Transform Architecture (`GenomicPreprocessor`):**
  - Deduplicates training hybrid identifiers before estimating allele frequencies so replicated phenotypes never overweight genetic frequency estimation.
  - Freezes retained marker indices/order, training allele frequencies $p_j$, fractional float imputation dosages $2p_j$ (preserving observed dosages and never rounding back to `int8`), additive centering/scaling parameters, and GRM denominators ($c_A$, $c_D$) inside an immutable read-only state applied identically to validation/testing hybrids.
- **Additive & Dominance Relationship Kernels:**
  - Implemented memory-budgeted block Gram computation (`_block_gram_matrix`) for VanRaden (2008) Method 1 additive GRMs, rectangular cross-kernels, and diagonal-only vectors without independently recentering prediction genotypes or constructing plot-level/pair-level dense covariance matrices.
  - Implemented Vitezica, Varona & Legarra (2013) orthogonal frequency-adjusted dominance encoding (excluding confirmed multiallelic markers by default) distinctly separated from simple heterozygosity indicators, assigning exact HWE expected dominance values for missing SNPs rather than inferring heterozygosity from mean-imputed additive dosages.
- **Parent-Aware Feasibility & Real-Data Audit Runner ([src/data/genotype_audit.py](../src/data/genotype_audit.py)):**
  - Added read-only parent/reciprocal-cross audit (`audit_parent_aware_feasibility`) without assuming maternal/paternal roles or fitting target-derived parent effects outside future training folds.
  - Added sequential, pre-import-thread-limited real-data runner benchmarking progressive kernel sizes against resource guards and investigating extreme `|BLUE - simple_mean|` pairs without removing, clipping, or relabeling any phenotype.

### Verification, Bugs Fixed & Scientific Follow-Up
- **Import Fix:** Corrected `MISSING_GENOTYPE_SENTINEL` import source from `src.data.schemas` to `src.data.loaders`.
- **Synthetic Unit Tests ([tests/test_genotypes.py](../tests/test_genotypes.py)):** Full `pytest -v` suite passed (**`34 passed in 3.92s`**), covering dosage validation, VCF metadata parsing, biallelic vs. multiallelic frequencies, duplicate profiling, fractional imputation, deduplication, held-out perturbation leakage isolation, marker reordering, hand-calculated VanRaden GRM/cross-kernel/diagonal consistency, Vitezica vs. `simple_het` dominance and missing-SNP handling, resource-guard rejection, parent feasibility, no caller mutation, and updated `phenotype_audit` RAM estimate verification (`550.0 MiB`).
- **Real-Data Acceptance & Extreme BLUE Insight:** Phase 4.3 real-data diagnostics and progressive GRM benchmarks PASSED on external storage with zero persisted matrices and `400k` VCF kept compressed/unextracted. Follow-up on the largest absolute BLUE-minus-mean adjustments revealed that large shifts concentrate overwhelmingly in single- and two-replicate hybrids and uncovered a major multi-experiment yield-level offset connected by shared checks (archived locally for Phase 4 investigation without altering raw phenotypes).

### Next Step
- **Phase 4.3 is complete (synthetic- and real-data-verified; zero models trained).** Stop and await human review before environmental feature engineering, formal validation split construction, hyperparameter optimization, model training, or submission generation.

---

## 2026-12-21 — Phase 5: Competition Evaluation, Historical Validation & Leakage Prevention (Engineering & Verification Log)

> **Data-Sharing Guardrail (`DEC-007`):** Full fold composition tables, environment-size distributions, exact hybrid/parent/profile overlap diagnostics, and the `v2` template universe audit are archived strictly locally in `docs/local/PHASE_05_01_EVALUATION_METRICS.md`, `docs/local/PHASE_05_02_HISTORICAL_VALIDATION.md`, `docs/local/PHASE_05_03_LEAKAGE_AND_REPRODUCIBILITY.md`, and `docs/local/phase_05_fold_manifest.json` (all Gitignored). Zero competition records, environment/hybrid identifiers, fold manifests, personal paths, or unapproved data-derived statistics are committed.

### Context & Objective
- Resumed from commit `f4526fe87424e626204a91b6de671ea0b13d0b7e` (`v2_20261214`, external storage active, persistent caching disabled). Temporarily deferred environmental feature engineering (Phases 4.4–4.5) to build a trustworthy, leak-free evaluation framework prior to genomic-only baselines. Zero models trained; zero official predictions generated.

### Implementation Summary
- **Phase 5.1 — Competition Metric & Strict Alignment ([src/evaluation/metrics.py](../src/evaluation/metrics.py)):**
  - Separated explicitly verified organizer rules (unweighted average within-environment Pearson correlation `Mean_r`, non-constant within-environment prediction requirement, organizer exclusion clause) from unresolved backend behaviors (constant predictions/targets, `n < 2` environments, missing/nonfinite values, exact hidden phenotype aggregation, and leaderboard-display vs. highest-score final-selection discrepancy).
  - Implemented `pearson_r_safe` with explicit status codes, `validate_and_align_predictions` enforcing unique `(Env, Hybrid)` keys and rejecting missing/duplicate/extra/NaN/nonfinite predictions (order-invariant), `evaluate_predictions` defaulting to `strict_flag` (setting `primary_valid=False` and `primary_mean_r=None` on any undefined environment while returning clearly labeled `defined_only` and `undefined_as_zero` diagnostics plus secondary global Pearson $r$, RMSE, MAE, mean bias, Spearman $r$, and seen/unseen summaries), and `aggregate_fold_evaluations` distinguishing equal-environment pooled `Mean_r` from fold-level averages whenever environment counts differ across folds.
- **Phase 5.2 & 5.3 — Rolling Validation, Nested Splits & Leakage Guards ([src/evaluation/validation.py](../src/evaluation/validation.py), [src/evaluation/\_\_init\_\_.py](../src/evaluation/__init__.py), [src/evaluation/phase5_audit.py](../src/evaluation/phase5_audit.py)):**
  - Implemented deterministic expanding-window rolling outer folds (`build_rolling_outer_folds`) with provisional internal evaluation reference `finite_observed_env_hybrid_mean_yield`, pre-registered `2024` confirmation holdout (`role = "confirmation_holdout"` decided before inspecting any model score), training-only nested inner rolling splits (`build_inner_rolling_splits`), exact case-sensitive hybrid classification (`classify_validation_hybrids` without merging reciprocal crosses or assuming parental roles), standardized prediction output interface (`format_model_predictions`), and carried-forward `Phase43AblationGuardrails`.
  - Implemented automated leakage checks (`verify_fold_isolation`, `verify_prediction_interface_isolation`) verifying temporal isolation, disjoint `(Env, Hybrid)` keys, disjoint plot PKs, target-free `val_features_df`, retention of missing-genotype validation pairs in the evaluation universe, and inner-split isolation.
  - Added lazy PEP 562 exports in `src/evaluation/__init__.py` so `phase5_audit.py` applies thread limits strictly before importing NumPy/Pandas/SciPy.

### Bugs Fixed & Verification Results
- **Fixes:** Replaced read-only NumPy view in-place `.sort()` in `phase5_audit.py` with direct `np.median`; converted `src/evaluation/__init__.py` to lazy exports to satisfy pre-import thread limiting (`PRE_IMPORT_THREAD_CHECK: PASSED`).
- **Synthetic Unit Tests ([tests/test_evaluation.py](../tests/test_evaluation.py)):** Full `pytest -v` suite passed (**`38 passed in 11.78s`**), including SciPy cross-checks, all correlation edge cases, alignment rejections, Simpson-like `Mean_r` vs. global Pearson $r$ test, unequal-fold aggregation warning, temporal/plot/feature/interface leakage checks, reciprocal-cross separation, missing-genotype retention, and nested split isolation.
- **Real-Data Fold Audit (`phase5_audit.py`):** Passed all `6/6` isolation assertions on all three outer folds, verified fold-local `GenomicPreprocessor` refits independently per fold (zero reuse of the Phase 4.3 dev-reference artifact), and verified the active `v2` submission template universe without `v1` fallback.

### Next Step
- **Phase 5 is complete (zero models trained; zero official predictions generated).** Stop and await human review before beginning Ridge Regression, RR-BLUP, GBLUP, environmental feature engineering, hyperparameter optimization, or competition submission.

---

## 2026-12-30 — Phase 6.1–6.2A: Historical Reference Baselines & Genomic Ridge Regression (Engineering & Verification Log)

> **Data-Sharing Guardrail (`DEC-007`):** All outer development scores, inner hyperparameter curves, per-environment correlations, subgroup metrics, raw-scale diagnostics, and predictions are stored strictly locally under Gitignored `docs/local/PHASE_06_01_REFERENCE_BASELINES.md`, `docs/local/PHASE_06_02A_GENOMIC_RIDGE.md`, `docs/local/EXPERIMENT_REGISTER.md`, `docs/local/phase_06_01_02a_results.json`, and external storage `experiments/phase_06_01_02a/`. Zero competition records, environment/hybrid identifiers, fitted models, prediction records, personal paths, or unapproved data-derived statistics are committed.

### Context & Objective
- Resumed from commit `bcff8388799eef4f2d9de710ca9ef0669d7379b2` to implement and evaluate our first supervised prediction baselines (`M0A`, `M0B`, and additive `M1` genomic Ridge Regression) on outer development folds (`2020`, `2022`) while keeping the pre-registered `2024` confirmation holdout strictly untouched.

### Implementation Summary
- **Phase 6.1 Reference Baselines ([src/models/baselines.py](../src/models/baselines.py)):**
  - `M0A` (`HistoricalRawHybridMeanModel`): equal-weighted training-only raw `(Env, Hybrid)` mean per hybrid with training population-mean fallback for unseen hybrids.
  - `M0B` (`HistoricalCenteredHybridMeanModel`): training-only within-environment centered hybrid mean with zero-effect unseen fallback and a separately documented training-only intercept (never held-out environment means).
- **Phase 6.2A Additive Genomic Ridge ([src/models/genomic_ridge.py](../src/models/genomic_ridge.py), [src/data/genotypes.py](../src/data/genotypes.py)):**
  - Added optional `biallelic_only_additive=True` filter requiring confirmed VCF metadata in `GenomicPreprocessor` and lazy PEP 562 exports in [src/models/\_\_init\_\_.py](../src/models/__init__.py) to preserve pre-import thread limiting (`PRE_IMPORT_THREAD_CHECK: PASSED`).
  - Implemented exact hybrid-level weighted aggregation (`aggregate_training_targets_by_hybrid`) for both `equal_pair` and `equal_hybrid` objectives, proven mathematically equivalent to expanded pair-level weighted Ridge when rows for the same hybrid share identical genomic features (verified to `1e-11` in tests).
  - Implemented unpenalized-intercept `GenomicRidgeModel` (`sklearn.linear_model.Ridge(solver='svd')`) across raw, within-environment centered, and within-environment standardized training targets (evaluated against the common `yield_mean` reference), retaining missing-genotype validation rows via explicit scale-matched fallbacks.
  - Optimized nested training-only inner validation (`select_ridge_alpha_nested`) to reuse a single exact weighted economy SVD per inner fold (releasing $U, V, X_{\text{tr}}$ immediately; numerically verified to `1e-11` against explicit `sklearn` SVD), with automatic boundary extension strictly via inner validation.
- **Runner, Guardrails & Tests ([src/models/phase6_runner.py](../src/models/phase6_runner.py), [src/evaluation/metrics.py](../src/evaluation/metrics.py), [tests/test_models_phase6.py](../tests/test_models_phase6.py)):**
  - Enforced hard confirmation-holdout protection (`allow_confirmation_fold=False`), external-storage verification with zero silent fallback (`ExternalStorageUnavailableError`), resource-guard preflight checks, and standardized subgroup undefined-correlation reporting (`primary_valid`, `undefined_envs`, `mean_r_undefined_as_zero`).

### Bugs, Operational Events & Scientific Lessons
- **Disconnected external HDD guard worked as intended:** Initial preflight detected external storage disconnected and halted cleanly without silently falling back to internal storage; real-data runs executed only after the user reconnected the confirmed external drive.
- **Repeated-SVD bottleneck resolved:** Replacing repeated `sklearn` SVDs across the alpha grid inside nested tuning with one cached weighted economy SVD per inner fold dramatically reduced runtime and memory while preserving exact mathematical equivalence.
- **Key modeling insights (archived quantitatively in local reports):** Heavy replication of checks under `equal_pair` weighting pushed nested inner-CV `alpha` to the upper grid boundary and exposed a fallback scale-mismatch artifact when mixing unshrunk historical fallbacks with heavily shrunk genomic predictions; `equal_hybrid` weighting yielded a cleaner interior peak. Purely additive genomic-only models produced identical predictions per hybrid across environments (zero $G \times E$ re-ranking capability) and trailed centered historical means on seen hybrids.

### Next Step
- **Phase 6.1–6.2A is complete (`2024` confirmation holdout strictly untouched).** Stop and await human review before RR-BLUP, GBLUP, dominance modeling, environmental feature engineering, or competition submission.
















