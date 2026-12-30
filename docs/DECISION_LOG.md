# Decision Log — G2F Maize Yield Prediction 2026

This document tracks significant technical, methodological, and architectural decisions made during the project. Each entry captures the context, decision, rationale, alternatives considered, and validation evidence.

---

## Decision Template

```markdown
## DEC-XXX — [Short Decision Title]

- **Date:** YYYY-MM-DD
- **Status:** Proposed | Accepted | Superseded
- **Context:** What problem or requirement prompted this decision?
- **Decision:** What was chosen?
- **Rationale:** Why was this option selected?
- **Alternatives Considered:** What other approaches were evaluated and why were they deferred or rejected?
- **Validation Evidence:** Empirical results, verification checks, or references supporting this decision.
```

---

## DEC-001 — Modular Project Directory Layout

- **Date:** 2026-11-26
- **Status:** Accepted
- **Context:** Multi-modal G × E crop yield prediction combines phenotypic, genetic, weather, soil, management, and environmental covariate datasets across 2014–2025. Without strict separation of concerns, notebooks and ad-hoc scripts rapidly cause reproducibility issues and data leakage.
- **Decision:** Adopted a structured ML research layout separating immutable raw data (`data/raw/{training,testing}`), derived data (`data/processed`), modular Python source code (`src/{data,features,models,evaluation}`), configurations (`configs`), experiments (`experiments`), reports (`reports/{figures,metrics}`), submissions (`submissions`), tests (`tests`), notebooks (`notebooks`), and documentation (`docs`).
- **Rationale:** Enforces clear boundaries between raw data, reusable pipeline code, exploratory notebooks, and generated outputs; supports automated testing and clean version control.
- **Alternatives Considered:** Flat script directory or notebook-only workflow — rejected due to poor maintainability, weak testability, and high risk of preprocessing leakage.
- **Validation Evidence:** Directory structure verified against Phase 1 specification with `.gitkeep` placeholders and Python package `__init__.py` files.

---

## DEC-002 — Python 3.11.9 Environment and Minimal Initial Dependency Set

- **Date:** 2026-11-26
- **Status:** Accepted
- **Context:** Phase 1 requires a stable, reproducible Python environment for EDA and baseline ML without premature framework commitments.
- **Decision:** Created `.venv` with Python 3.11.9 and installed only the core initial stack (`numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`, `ipykernel`, `pytest`, `pyarrow`), recording exact installed direct versions in `requirements.txt`.
- **Rationale:** Python 3.11.9 is installed and verified locally (a stale Windows launcher entry for Python 3.12 had no backing executable), and has mature wheel support across the scientific Python ecosystem. Keeping dependencies minimal avoids bloated environments before EDA informs modeling choices.
- **Alternatives Considered:**
  - Python 3.12 via `py -3.12`: unavailable due to missing executable on disk.
  - Pre-installing gradient boosting / deep learning frameworks (e.g., LightGBM, XGBoost, PyTorch): deferred until Phase 3+ after EDA and validation design.
- **Validation Evidence:** Verified `.venv` interpreter version, direct dependency installation, package imports, and dedicated Jupyter kernel registration (`g2f-maize-2026`).

---

## DEC-003 — Strict Git Exclusion Policy for Data and Generated Artifacts

- **Date:** 2026-11-26
- **Status:** Accepted
- **Context:** Competition datasets, intermediate feature tables, trained models, experiment artifacts, and submission files are large, reproducible from code, or subject to competition data handling rules.
- **Decision:** Configured `.gitignore` to exclude `.venv/`, Python/Jupyter caches, everything inside `data/raw/training/`, `data/raw/testing/`, `data/processed/`, `submissions/`, and `experiments/`, common binary/data/model file formats, secrets, and temporary files, while explicitly preserving `.gitkeep` placeholders.
- **Rationale:** Prevents accidental uploads of competition data to GitHub, keeps Git history lightweight, and preserves expected folder structure on fresh clones.
- **Alternatives Considered:** Tracking processed summaries or raw samples in Git — rejected to maintain a zero-risk policy against uploading competition datasets.
- **Validation Evidence:** Verified `.gitignore` behavior across datasets, caches, secrets, artifacts, and `.gitkeep` placeholders using `git check-ignore -v`.

---

## DEC-004 — Provisional Exclusion of Potentially Outcome-Derived Trait Columns from Direct Inputs

- **Date:** 2026-11-26
- **Status:** Proposed *(Provisional — pending 2026 test-schema verification)*
- **Context:** Phase 2.2 EDA of `1_Training_Trait_Data_2014_2025.csv` identified 10 agronomic/harvest trait columns (`Date_Harvested`, `Grain_Moisture`, `Twt_kg_m3`, `Stand_Count_plants`, `Pollen_DAP_days`, `Silk_DAP_days`, `Plant_Height_cm`, `Ear_Height_cm`, `Root_Lodging_plants`, `Stalk_Lodging_plants`) that are measured during crop growth or at harvest alongside `Yield_Mg_ha`.
- **Decision:** Provisionally exclude all 10 columns from direct prediction inputs until the 2026 testing files and permitted prediction-time inputs are audited. Do not approve any column for modeling solely due to correlation with `Yield_Mg_ha`.
- **Rationale:** Using post-harvest measurements (e.g., `Grain_Moisture`, `Twt_kg_m3`, `Date_Harvested`) or in-season plot phenotypes unavailable in 2026 test inputs introduces severe target/temporal leakage and invalidates local cross-validation.
- **Alternatives Considered:**
  - Permanently discarding these columns prior to Phase 3 — deferred because some traits may later be tested strictly as **auxiliary multi-task training targets** (never as test-time inputs), and exact 2026 test-input availability has not yet been verified.
- **Validation Evidence:** Verified schema of `1_Training_Trait_Data_2014_2025.csv` (`203,185` rows × `26` columns) and EvalAI challenge evaluation details (`https://eval.ai/api/challenges/challenge/2742/`).

---

## DEC-005 — Conservative Data-Sharing & Notebook Output Sanitization Policy

- **Date:** 2026-11-26
- **Status:** Accepted
- **Context:** Official EvalAI and `maizegxeprediction.org/about/` rules require winners to open-source their models and treat submitted predictions as public, but do **not** include an explicit dataset redistribution license authorizing broad third-party redistribution of raw competition files or every derived artifact.
- **Decision:** Keep all raw and processed competition datasets strictly outside Git; clear outputs from any notebook cell displaying raw competition records before committing; commit only non-sensitive aggregate statistics and aggregate visualizations containing zero reconstructable plot records; mark broader dataset redistribution terms as requiring confirmation before external dataset sharing.
- **Rationale:** Avoids assuming that open-access model publication automatically authorizes dataset redistribution while preserving full code and aggregate-analysis reproducibility.
- **Alternatives Considered:**
  - Committing full executed notebook outputs including `df.head(5)` previews — rejected to prevent leaking raw competition records into Git history.
  - Clearing all notebook outputs entirely — rejected where non-sensitive aggregate summaries and aggregate plots aid code review without exposing raw rows.
- **Validation Evidence:** Verified zero raw competition files in `git ls-files`, explicit `.gitignore` coverage, and automated raw-record token scan on committed `notebooks/01_trait_data_eda.ipynb`.

---

## DEC-006 — Retention of Unmodified Raw Observations & Statistical Tail Values Through EDA

- **Date:** 2026-11-26
- **Status:** Accepted *(for Phase 2 EDA; Phase 3 modeling policy pending)*
- **Context:** `1_Training_Trait_Data_2014_2025.csv` contains `56,233` replicated `(Env, Hybrid)` pairs (`132,635` unique pairs; `128,597` with valid yield; `4,038` without valid yield), `10,211` missing plot targets, and `982` IQR-flagged tail yield observations (`0.51%` of `192,974` finite valid yields).
- **Decision:** Retain all original observations untouched throughout Phase 2 without dropping IQR-flagged yields, imputing missing values, or aggregating experimental replicates. Defer plot-level vs. `(Env, Hybrid)`-level modeling and high-missingness environment handling (`SCH1_2024`, `2017`) to Phase 3 after auditing metadata, weather, soil, and evaluation edge cases.
- **Rationale:** Zero exact duplicate rows exist (`(Env, Experiment, Replicate, Block, Plot)` is a unique primary key), and extreme yields in field trials frequently represent legitimate biological/weather stress rather than recording errors.
- **Alternatives Considered:** Immediately filtering IQR outliers or averaging replicates during EDA — rejected as premature preprocessing before inspecting metadata and weather context.
- **Validation Evidence:** Composite key uniqueness audit (`0` collisions), finite numerical check (`0` `+inf`, `0` `-inf`, `0` non-numeric), and full distribution analysis in [docs/TRAIT_DATA_EDA.md](TRAIT_DATA_EDA.md).

---

## DEC-007 — Local-Only Storage of Data-Derived EDA Outputs Pending Permission Clarification

- **Date:** 2026-11-27
- **Status:** Accepted *(supersedes DEC-005 for Phase 2.3+ artifacts)*
- **Context:** Competition terms on EvalAI and `maizegxeprediction.org/about/` require open-access model publication for winners but do not explicitly define broad redistribution rights for dataset-derived statistics, notebook outputs, or visualizations.
- **Decision:** Starting in Phase 2.3, keep all data-derived EDA statistics (`docs/METADATA_EDA.md`), raw-record previews, executed notebook outputs, and data-derived visualizations (`reports/figures/local/`) strictly local and excluded via `.gitignore`. Commit only clean, output-stripped notebooks and non-data-derived methodology/decision documentation to GitHub until explicit data-sharing permissions are confirmed.
- **Rationale:** Provides maximum legal/compliance safety with zero risk of prematurely publishing restricted data-derived content while keeping 100% of executable code reproducible locally.
- **Alternatives Considered:**
  - Continuing to commit aggregate summary documents and aggregate plots — paused starting Phase 2.3 until explicit organizer/license confirmation is obtained.
- **Validation Evidence:** Updated `.gitignore` rules verified via `git check-ignore`, output-stripped `notebooks/02_metadata_eda.ipynb`, and `git ls-files` audit.

---

## DEC-008 — Provisional Metadata Feature Eligibility & Strict Non-Persistence of Merged Tables in EDA

- **Date:** 2026-11-27
- **Status:** Proposed *(Provisional — pending 2026 test-schema verification)*
- **Context:** Metadata columns span identifiers, geographical coordinates, weather-station deployment dates, agronomic management records, harvest-stage moisture instrumentation, and free-text collaborator issue logs.
- **Decision:**
  1. Provisionally exclude post-season/harvest-stage metadata fields (station removal date, harvest moisture instrumentation, and free-text collaborator issue/comment columns) from direct prediction inputs pending 2026 test-schema audit.
  2. Do not approve any geographical, temporal, or management metadata column for modeling solely because it is present in historical training data; final eligibility requires 2026 test-schema verification.
  3. Keep all Phase 2 cross-dataset relationship checks strictly read-only without persisting merged tables or engineered features; enforce left-join semantics on `Env` in future Phase 3 integration pipelines.
- **Rationale:** Prevents silent data loss from unmatched environments, avoids subtle leakage from post-hoc collaborator notes or harvest-stage fields, and maintains clean separation between EDA (Phase 2) and preprocessing/integration (Phase 3).
- **Alternatives Considered:** Pre-approving coordinates or management columns for modeling during EDA — rejected until 2026 test metadata availability, formatting consistency, and anomaly resolution are verified.
- **Validation Evidence:** Verified via fresh-kernel execution of [notebooks/02_metadata_eda.ipynb](../notebooks/02_metadata_eda.ipynb) and detailed local findings in `docs/METADATA_EDA.md`.

---

## DEC-009 — Provisional Soil Feature Eligibility, Sampling-Timing & Censored-Value Guardrails

- **Date:** 2026-11-27
- **Status:** Proposed *(Provisional — pending 2026 test-schema & timing verification)*
- **Context:** Phase 2.4 soil EDA revealed multi-lab analyte panel differences, censored below-detection-limit strings in cation saturation columns, incomplete historical environment/year coverage (including absent 2014 records), and a subset of late-season or post-season lab receipts/comments.
- **Decision:**
  1. Provisionally exclude administrative/post-season soil fields (`Date Reported`, `Comments`) from direct prediction inputs and flag mobile nutrients (`Nitrate-N ppm N`, `lbs N/A`) for sampling-timing review before Phase 3 modeling.
  2. Defer numeric conversion of censored below-detection-limit tokens, lab-panel harmonization, undocumented code interpretation (`Texture No`, `E Depth` units), and ultra-sparse micronutrient filtering to Phase 3 preprocessing after auditing 2026 test soil availability.
  3. Enforce many-to-one **left joins** on `Env` when integrating soil data in Phase 3+ so trait rows lacking soil measurements are never silently dropped; never classify legitimate zero soil measurements (e.g., neutral/alkaline `%H Sat`) as missing.
- **Rationale:** Preserves raw data integrity during EDA, prevents leakage from post-season reporting artifacts, and avoids premature assumptions about 2026 testing soil schema or laboratory panels.
- **Alternatives Considered:** Immediately dropping sparse soil columns, replacing censored strings, or imputing missing soil years during EDA — rejected to preserve strict Phase 2 read-only boundaries.
- **Validation Evidence:** Fresh-kernel execution of [notebooks/03_soil_data_eda.ipynb](../notebooks/03_soil_data_eda.ipynb) and local report `docs/SOIL_DATA_EDA.md`.

---

## DEC-010 — Weather Join Cardinality, Harvest-Date Leakage Guardrail & Deferred Temporal Feature Selection

- **Date:** 2026-11-28
- **Status:** Proposed *(Provisional — pending 2026 test weather schema & cutoff verification)*
- **Context:** Daily training weather is supplied in two parallel files (`full_year` and `seasons_only`) keyed by `(Env, Date)` with a many-to-many relationship to plot-level trait records on `Env` alone, and `seasons_only` start/end dates track trial planting/harvest windows.
- **Decision:**
  1. Never join raw daily weather directly onto plot-level trait tables on `Env` alone; Phase 3+ pipelines must aggregate weather to `Env`-level summaries (many-to-one left join) or index daily weather tensors separately by `Env`.
  2. Never combine/concatenate `full_year` and `seasons_only`; select a single authoritative weather source in Phase 3 after auditing 2026 test weather files.
  3. Provisionally prohibit using `seasons_only` sequence length, end date, or post-harvest weather dates as direct predictors to prevent harvest-date / temporal leakage.
  4. Defer selection of all temporal aggregation windows, growing degree day thresholds, stress indices, and tabular-vs-sequence representations until 2026 test weather coverage and temporal CV benchmarks are established.
- **Rationale:** Prevents catastrophic memory blowup from many-to-many joins, eliminates subtle harvest-timing leakage from `seasons_only` boundaries, and avoids premature feature-engineering assumptions before inspecting 2026 test inputs.
- **Alternatives Considered:** Pre-defining fixed monthly windows or GDD temperature thresholds during EDA — rejected to maintain strict separation between Phase 2 EDA and Phase 3–4 modeling decisions.
- **Validation Evidence:** Fresh-kernel execution of [notebooks/04_weather_data_eda.ipynb](../notebooks/04_weather_data_eda.ipynb) and local report `docs/WEATHER_DATA_EDA.md`.

---

## DEC-011 — Genotype Polarity Verification, 400k Streaming-Only Storage & Fold-Local Preprocessing Guardrail

- **Date:** 2026-11-28
- **Status:** Proposed *(Provisional — pending Phase 3 test-hybrid coverage and baseline benchmarks)*
- **Context:** Phase 2.6 genotype EDA revealed that `2kSites_numeric.txt` uses TASSEL `<Numeric>` scaled major-allele dosage (`{0.0, 0.5, 1.0}`, `NA`) rather than `{0, 1, 2}`, that `2kSites.vcf` contains site-level `REF` vs. `ALT` major-allele polarity reversals plus multiallelic loci, that `400kSites.vcf.gz` cannot be extracted or loaded densely as `float64` within local hardware limits, and that the shared `2014–2027` genotype panel includes hybrids absent from `2014–2025` training traits.
- **Decision:**
  1. Never assume `{0, 1, 2}` dosage or fixed `REF=1` orientation across TASSEL numeric and VCF files; any Phase 3+ VCF-to-numeric pipeline must document and enforce an explicit allele-encoding convention (including multiallelic handling).
  2. Never extract `400kSites.vcf.gz` to uncompressed disk or load it densely as `float64`; benchmark compact `2k` baselines first and use chunked streaming directly from `.vcf.gz` into compact `int8` representations if/when `400k` features are justified.
  3. Enforce many-to-one **left joins** on `Hybrid` when integrating genotypes with plot-level trait records so unmatched trait observations are never silently dropped, and keep case-variant reconciliation conservative and explicitly audited in Phase 3.
  4. Treat the presence of `2014–2027` genotype-only hybrids as non-leakage reference inputs, but strictly prohibit fitting any unsupervised genotype preprocessing (missing-value imputation, scaling, marker filtering, PCA, or GRM standardization) across all panel hybrids prior to CV; all genotype transformations must be fit strictly inside training folds.
- **Rationale:** Prevents silent allele-flip bugs between VCF and numeric pipelines, protects local RAM/disk hardware from OOM/exhaustion, prevents silent data loss on left joins, and eliminates transductive preprocessing leakage across future evaluation hybrids.
- **Alternatives Considered:** Extracting `400kSites.vcf.gz` to disk, converting all genotypes eagerly into dense `float64` tables, or computing global PCA/GRM across the full `2014–2027` panel before CV — rejected due to hardware limits and transductive leakage risks.
- **Validation Evidence:** Fresh-kernel execution of [notebooks/05_genotype_data_eda.ipynb](../notebooks/05_genotype_data_eda.ipynb) and local report `docs/GENOTYPE_DATA_EDA.md`.

---

## DEC-012 — Provisional EC Eligibility, Unresolved Crop-Simulation Provenance & Redundancy Guardrails

- **Date:** 2026-11-29
- **Status:** Proposed *(Provisional — pending 2026 test EC schema, provenance, and competition-rule verification)*
- **Context:** Phase 2.7 EDA of `6_Training_EC_Data_2014_2025.csv` revealed an environment-level (`1 row per Env`) phenological-stage simulation grid lacking a local data dictionary, containing bitwise-identical column pairs (`PotInf_* == PotRunoff_*`, `yield_EnGMat == yield_MatHar`, `HI32_GerEme == CumHI32_GerEme`), dense cross-stage correlation clusters, negative/extreme numerical anomalies in `SDR_*`, ambiguous abbreviations (`T_*`, `Flow_*`, `Flux_*`, `WaterTable_*`), incomplete historical environment coverage, and environment-level simulated `yield_*` / `biomass_*` / `*_MatHar` outputs with unverified simulation provenance.
- **Decision:**
  1. Neither approve nor permanently reject simulated `yield_*` or `biomass_*` as model inputs during EDA; classify them as **unresolved** until official simulation provenance (inputs, calibration, harvest-date usage) and 2026 testing EC availability are verified.
  2. Provisionally exclude exact duplicate columns (`PotRunoff_*` and one member of duplicate initial-stage pairs) and post-maturity `*_MatHar` columns pending Phase 3 test-schema and cutoff audit, while retaining raw files unmodified.
  3. Flag `SDR_*` numerical blowups/negatives and ambiguous abbreviations (`T_*`, `Flow_*`, `Flux_*`, `PotInf_*`, `WaterTable_*`) as **unresolved** requiring confirmation before preprocessing or modeling.
  4. Enforce many-to-one **left joins** on `Env` when integrating EC with plot-level trait records in Phase 3+ so environments lacking EC data are never silently dropped; defer feature pruning, regularization, or learned-vs-EC benchmarking to Phase 3–4 temporal CV.
- **Rationale:** Prevents premature leakage from unverified simulation outputs or post-maturity windows, avoids inventing unverified scientific meanings, eliminates exact collinearity traps cleanly in Phase 3, and preserves all historical training environments across incomplete modalities.
- **Alternatives Considered:** Immediately approving all EC features including `yield_MatHar`, or immediately discarding the entire EC table before auditing 2026 testing files — both rejected as premature prior to test-schema verification.
- **Validation Evidence:** Fresh-kernel execution of [notebooks/06_environmental_covariates_eda.ipynb](../notebooks/06_environmental_covariates_eda.ipynb) and local report `docs/ENVIRONMENTAL_COVARIATES_EDA.md`.

---

## DEC-013 — Testing Compatibility Guardrails, Unified Weather Cutoffs & Generalization-Aligned Validation Requirements

- **Date:** 2026-11-29
- **Status:** Proposed *(Provisional — establishes Phase 3 design constraints; final feature selection deferred to Phase 3–4 CV)*
- **Context:** Phase 2.8 audit of the 2026 testing datasets against historical `2014–2025` training datasets revealed: (a) submission granularity is unique `(Env, Hybrid)` rather than plot-level; (b) `Date_Planted` and `Plot_Area_ha` shift from training Trait to testing Metadata while `Date_Harvested` and all harvest/in-season traits are absent in testing; (c) testing `seasons_only` weather ends at a fixed November cutoff (rather than `Date_Harvested + 14d` as in training) and solar-radiation channels truncate even earlier; (d) substantial testing soil missingness and post-planting soil receipt dates; (e) reused `Experiment_Code` labels can correspond to physically relocated GPS sites; and (f) unseen hybrids and unseen location–hybrid pairs dominate the 2026 evaluation grid.
- **Decision:**
  1. **Prohibit harvest-aligned weather windows:** Never use `seasons_only` end dates, sequence lengths, or `Date_Harvested`-anchored aggregations; Phase 3 weather pipelines must align training and testing identically using planting-relative fixed-DAP windows and/or fixed calendar cutoffs respecting both the November weather cutoff and earlier solar-radiation cutoffs.
  2. **Preserve submission granularity & order:** Phase 3–4 pipelines must train and evaluate with explicit plot-to-`(Env, Hybrid)` aggregation discipline matching the exact official submission template key order.
  3. **Prioritize unseen-hybrid & temporal/spatial CV:** Phase 3 validation must explicitly evaluate generalization to **new years**, **unseen hybrids**, and **unseen/physically shifted locations** (verifying GPS coordinates rather than relying solely on `Experiment_Code`).
  4. **Non-final feature compatibility status:** Maintain the mutually exclusive (`Candidate`, `Provisionally Excluded`, `Unresolved`) compatibility inventory in local `docs/TESTING_DATA_EDA.md` without finalizing model features until Phase 3 preprocessing and Phase 4 CV ablations verify predictive value and leakage safety.
- **Rationale:** Eliminates structural train–test skew and harvest-date leakage in weather features, ensures local validation mirrors the actual 2026 unseen-hybrid generalization task, and prevents feature approval based solely on column presence.
- **Alternatives Considered:** Using raw `seasons_only` summary statistics directly across training and testing, or evaluating models only via random plot-level K-fold CV — both rejected due to severe harvest-date leakage and overoptimistic validation on seen hybrids/environments.
- **Validation Evidence:** Fresh-kernel execution of [notebooks/07_testing_data_eda.ipynb](../notebooks/07_testing_data_eda.ipynb) and local report `docs/TESTING_DATA_EDA.md`.

---

## DEC-014 — Phase 2 Closure, Exhaustive Compatibility Governance & Phase 3 Research Sequencing

- **Date:** 2026-12-04
- **Status:** Accepted *(governs transition from Phase 2 EDA to Phase 3 Literature & Pretrained Model Research)*
- **Context:** Phases 2.1–2.9 completed strictly read-only inspection of all historical training files and 2026 testing files, culminating in an exhaustive machine-readable column/marker compatibility inventory, a twelve-category Leakage Risk Register, complete-case join loss diagnostics, and generalization structure analysis.
- **Decision:**
  1. **Formal Phase 2 Closure & Non-Final Feature Governance:** Treat the local exhaustive column-level (`docs/local/feature_compatibility_inventory.csv`) and 2k marker-level (`docs/local/genotype_2k_marker_inventory.csv`) inventories as the authoritative pre-modeling audit baseline with mutually exclusive primary statuses (`Candidate`, `Provisionally Excluded`, `Unresolved`) — without finalizing production feature selection during EDA.
  2. **Mandatory Left-Join & Missing-Modality Architecture:** Prohibit complete-case inner joins across environmental/soil/EC/genotype modalities in future pipelines due to severe historical and testing observation loss; require left joins anchored on trait plots (training) and `(Env, Hybrid)` submission keys (testing) paired with explicit missing-modality handling.
  3. **Cohort-Rotation & Cutoff-Mirrored Validation Requirement:** Defer final validation split freezing until after Phase 3 research, while requiring Phase 4 validation designs to account for two-year hybrid cohort rotation, unseen hybrids, physical GPS site identity, `(Env, Hybrid)` granularity, and mirrored 2026 weather/radiation cutoffs.
  4. **Phase 3 Scope Boundary:** Sequence **Phase 3 strictly as Scientific Literature and Pretrained Model Research** (guided by `docs/local/PHASE3_RESEARCH_QUESTIONS.md` and `docs/local/LEAKAGE_RISK_REGISTER.md`), deferring production preprocessing, feature engineering, pretrained model downloads, and model training to Phase 4+ after research synthesis and competition-rule/hardware screening.
- **Rationale:** Consolidates all empirical Phase 2 safeguards into reproducible governance artifacts so Phase 3 literature review and Phase 4 engineering directly target verified bottlenecks (unseen-hybrid genomic prediction, $G \times E$ interactions, weather cutoffs, missing modalities, and EC provenance) without premature implementation.
- **Alternatives Considered:** Jumping directly from EDA into production feature engineering or freezing ad-hoc validation splits prior to reviewing published G2F competition methodology and pretrained-model contamination constraints — rejected to preserve research rigor and leakage discipline.
- **Validation Evidence:** Fresh-kernel execution of [notebooks/08_consolidated_eda.ipynb](../notebooks/08_consolidated_eda.ipynb), local report `docs/CONSOLIDATED_EDA.md`, and local Gitignored inventories/registers under `docs/local/`.

---

## DEC-015 — Official December 2026 Testing Update Reconciliation, Versioned Audit Preservation & Submission Integrity Guardrails

- **Date:** 2026-12-19
- **Status:** Accepted *(governs official updated testing dataset reconciliation and downstream pipeline/submission integrity)*
- **Context:** On December 15, 2026, competition organizers released an updated testing archive and updated competition README announcing environment removals, unscored-row filtering in the submission template, collaborator metadata revisions, additional soil records, EvalAI submission rules (five-submission cap; leaderboard displays the most recent submission rather than necessarily the best), and the within-environment Pearson correlation (`Mean_r`) non-constant prediction requirement. Read-only reconciliation in Phase 2.10 verified both original (`v1`) and updated (`v2`) datasets side-by-side and identified an auxiliary-file discrepancy (a removed environment remains present in the updated soil CSV) as well as newly added post-season narrative comments and external weather URLs in testing metadata.
- **Decision:**
  1. **Preserve Versioned Audit Provenance & Explicit `v2` Extraction:** Retain all Phase 2.8–2.9 (`v1`) findings intact as historical version-specific records and document all December 2026 (`v2`) deltas strictly as dated addenda (`docs/TESTING_DATA_RECONCILIATION.md` and versioned addenda in local reports). Safely extract the official `v2` archive (with path-traversal, no-overwrite, and SHA-256 verification) into `data/raw/testing/Testing_Data_v2_20261214/` while preserving the archived `v1` folder, ZIP archive, and README unchanged.
  2. **Explicit Versioned Configuration & No Silent `v1` Fallback:** Govern all downstream testing file resolution through [configs/testing_dataset_config.json](../configs/testing_dataset_config.json) and [src/data/testing_config.py](../src/data/testing_config.py) (`active_version = "v2_20261214"`, `allow_fallback_to_v1 = false`), raising explicit errors if active `v2` files are absent rather than silently falling back to `v1`.
  3. **Template-Anchored Left Joins & Leftover-Environment Exclusion:** Anchor all future testing joins strictly on the official updated (`v2`) `1_Submission_Template_2026.csv` `(Env, Hybrid)` keys via left joins, automatically excluding any leftover non-template rows in auxiliary tables (such as the unremoved environment row retained in raw `3_Testing_Soil_Data_2026.csv`) without modifying raw files and preserving mandatory missing-modality handling (`DEC-014`).
  4. **Preserve Unresolved Leakage & Provenance Restrictions:** Maintain all prior harvest-date weather (`DEC-013`), radiation-cutoff, late soil lab-receipt, and unresolved EC simulation guardrails (`DEC-012`), recognizing that unchanged supplied EC records on retained environments do not independently prove whether APSIM was rerun, and explicitly prohibiting use of newly added collaborator post-season comments or external 2026 weather URLs cited in metadata comments.
  5. **Provisional Even-Year Candidate Framing, Definition Transparency & Submission Gating:** Retain rolling even-year holdouts (`2020`, `2022`, `2024`) strictly as **promising provisional validation candidates supported by EDA** (not yet empirically validated or frozen), preserving both plot-level (Phase 2.9) and `(Env, Hybrid)` pair-level (Phase 2.10) historical unseen-hybrid definitions transparently, and tracking both full unweighted `Mean_r` and large-trial sensitivity diagnostics in future CV. Gate every EvalAI submission behind automated verification asserting exact `v2` template row count, exact `(Env, Hybrid)` key and row-order alignment, zero missing/non-finite predictions, strictly positive within-environment prediction variance in every test environment, and strict local CV gating respecting the five-submission cap and most-recent leaderboard display rule.
- **Rationale:** Prevents silent version drift or accidental `v1` fallback, prevents auxiliary-table environment mismatches from corrupting test summaries or joins, enforces scientific accuracy regarding provisional CV candidates and EC provenance, ensures committed files contain no embedded competition data or personal paths, and eliminates catastrophic submission rejections or last-submission leaderboard regressions.
- **Alternatives Considered:** Overwriting the original `v1` testing folder in place or silently editing historical Phase 2.8–2.9 numbers — rejected to preserve reproducible audit provenance; allowing implicit fallback to `v1` paths — rejected due to silent evaluation-universe drift; dropping incomplete-modality testing environments — rejected because EvalAI requires predictions for every template row.
- **Validation Evidence:** Passing unit tests in [tests/test_testing_config.py](../tests/test_testing_config.py), fresh-kernel execution of [notebooks/09_testing_data_reconciliation.ipynb](../notebooks/09_testing_data_reconciliation.ipynb), local report `docs/TESTING_DATA_RECONCILIATION.md`, and updated local `docs/local/LEAKAGE_RISK_REGISTER.md` (`LR-13`–`LR-15`).

---

## DEC-016 — Phase 3 Model Architecture Selection, Two-Stage BLUE Strategy, Pretrained Model Screening & Factorized Hardware Strategy

- **Date:** 2026-12-19
- **Status:** Accepted *(governs Phase 4 implementation architecture and dependency/hardware guardrails; final feature and model weights remain gated by Phase 4 CV)*
- **Context:** Phase 3 verified official 2026 competition rules (`Mean_r` unweighted per-location Pearson correlation, February 1, 2026 external-data cutoff, open-source winner reproducibility, `Public` EvalAI visibility), synthesized peer-reviewed G2F maize prediction literature and previous competition solutions, screened candidate pretrained models/transformers, and audited live local hardware (highlighting constrained free disk space on `C:` and `16 GB` total RAM / `6 GB` GTX 1660 Ti VRAM).
- **Decision:**
  1. **Two-Stage Within-Environment BLUE Phenotype Preparation:** Adopt two-stage training using within-environment Stage-1 **BLUEs** (hybrids fixed within each training environment independently to prevent Stage-1 BLUP double shrinkage and cross-fold leakage) benchmarked against simple `(Env, Hybrid)` means, replicate/precision weighting, and within-environment centered/z-scored targets directly aligned with `Mean_r`.
  2. **Progressive Multi-Paradigm Model Ladder:** Implement Phase 4 in four strictly CV-gated tiers:
     - *Minimal Baseline:* Fold-local additive Genomic Ridge / RR-BLUP on the `2k` SNP panel.
     - *Intermediate Genomic:* Additive (`VanRaden`) + orthogonal dominance (`Vitezica`) GBLUP + parental GCA/SCA + nonlinear genomic kernels (`Gaussian` RBF & `Arc-Cosine` level 1).
     - *Advanced $G \times E$ Kernel Model:* Factorized multi-kernel reaction-norm GBLUP (`G_A`, `G_D`, nonlinear genomic kernels interacted via Hadamard products with modality-separated environmental kernels for cutoff-mirrored planting-relative weather, management, masked soil, and CV-ablated masked EC).
     - *Nonlinear ML & Ensemble Stack:* `LightGBM` and `CatBoost` trained on strictly nested fold-local out-of-fold genetic predictions, parental GCA encodings, genomic SVD/heterozygosity, and agronomic stress features (routing missing soil/EC natively), blended with the kernel models via out-of-fold `Mean_r`-optimized within-environment standardized ensembling.
  3. **Hardware-Aware Factorized Solvers & Zero `400k` Extraction:** Prohibit dense plot-level or `(Env, Hybrid)`-level $n \times n$ covariance matrices and prohibit extracting the compressed `400k` VCF. Solve multi-kernel reaction-norm models exclusively via hybrid-level/environment-level eigendecompositions, Khatri–Rao eigenvector-basis factorization with chunked streaming sufficient-statistics Cholesky or matrix-free iterative solvers (`CG`/`LSQR`), and Nyström/RFF approximations where needed. Require freeing disk space before installing any optional Phase 4 packages.
  4. **Pretrained Model & Transformer Screening:** Reject plant DNA language models (`AgroNT`, `PlantCAD`/`PlantCAD2`), univariate time-series foundation models (`Chronos`, `TimesFM`), and post-February-1-2026 tabular foundation models (`TabICLv2`, `TabPFN v2.5+`) due to representation mismatch, competition date-cutoff risk, or local VRAM/disk infeasibility. Restrict lightweight from-scratch tabular neural networks (`TabM`/`RealMLP`) and subsampled `TabPFN v2` strictly to late-stage optional diversity experiments subject to disk cleanup and explicit CV abandonment gates.
  5. **Preserved Leakage, Cutoff & Submission Guardrails:** Maintain all Phase 2 leakage restrictions (`LR-01`–`LR-15`), mirror exact 2026 weather/radiation cutoffs across all historical years without using harvest dates, keep unresolved APSIM EC outputs strictly gated by CV ablation, and treat the final EvalAI upload as decisive under both `/about/` and December 15 leaderboard interpretations.
- **Rationale:** Aligns model capacity directly with the `Mean_r` within-environment ranking objective and predominantly unseen hybrid structure, reflects the strongest replicated empirical evidence from G2F competitions and quantitative genetics, remains strictly compliant with the February 1, 2026 rule and local hardware constraints, and prevents wasted effort on hype-driven incompatible foundation models.
- **Alternatives Considered:** One-stage plot-level dense mixed models (OOM on `16 GB` RAM); Stage-1 BLUP targets (double-shrinkage bias); standalone deep learning or DNA language models (high overfitting/hardware/compatibility risk); raw `Hybrid`-ID GBDTs (fail on unseen hybrids).
- **Validation Evidence:** Local Gitignored Phase 3 deliverables under `docs/local/` (`PHASE_03_SCIENTIFIC_RESEARCH.md`, `RESEARCH_PAPER_REGISTER.md`, `MODEL_SELECTION_MATRIX.md`, `PROPOSED_IMPLEMENTATION_ROADMAP.md`).

---

## DEC-017 — Temporary Resource-Constrained Execution Mode & Config-Driven External Storage Readiness

- **Date:** 2026-12-19
- **Status:** Accepted *(temporary active execution policy until external HDD arrives; supersedes the earlier `20 GB` free-disk pre-blocker for lightweight CPU tasks)*
- **Context:** Phase 3 is approved, and an external HDD has been ordered to relieve local `C:` disk pressure, but has not yet arrived. Lightweight Phase 4.1–4.2 tasks (data preparation, validation harness, and initial `2k` genomic Ridge/RR-BLUP baseline) require only existing installed packages and modest in-memory footprints, so halting all progress until `20 GB` is free is unnecessary provided strict automated resource guards protect Windows system stability.
- **Decision:**
  1. **Activate Config-Driven Resource-Constrained CPU Mode:** Govern execution through [configs/runtime_config.json](../configs/runtime_config.json) (`execution_mode = "resource_constrained_cpu"`) and [src/data/runtime_guard.py](../src/data/runtime_guard.py): measure live disk, RAM, and GPU memory before each computational task; estimate peak RAM and disk needs beforehand; and abort automatically if safety margins would be breached.
  2. **Zero New Dependencies, Zero Persistent Caches & Compact In-Memory Processing:** Use only existing installed dependencies (`numpy`, `scipy`, `pandas`, `scikit-learn`, `pytest`), read raw datasets directly without duplicating them, use compact dtypes (`int8`/`float32` where scientifically appropriate), process via in-memory/chunked transformations, disable persistent intermediate caches, and save only essential source code, tests, compact evaluation results, and documentation.
  3. **Preserve Hard Prohibitions & Non-Destructive Discipline:** Continue prohibiting `400k` VCF extraction, dense plot-level or `(Env, Hybrid)`-level covariance matrices, pretrained model downloads, new package installations, and deletion of any existing datasets, virtual environments, project files, or research artifacts. Keep all leakage-prevention (`LR-01`–`LR-15`) and Git safety (`DEC-007`) requirements unchanged.
  4. **Seamless External Storage Upgrade Path:** Route all optional cache paths exclusively through `resolve_cache_dir()` backed by `configs/runtime_config.json` so enabling persistent caching and external HDD storage later requires only a configuration edit with zero core pipeline rewrites.
- **Rationale:** Unblocks safe, disciplined progress on evaluation infrastructure, data preparation, and the initial genomic Ridge/RR-BLUP baseline while protecting system stability and keeping future storage scaling clean.
- **Alternatives Considered:** Blocking all implementation until external HDD arrival (unnecessary delay for lightweight CPU baselines); deleting existing artifacts or duplicating raw files into cached formats on a constrained drive (rejected as unsafe and wasteful).
- **Validation Evidence:** Unit tests in [tests/test_runtime_guard.py](../tests/test_runtime_guard.py) and live pre-flight resource audit recorded in [docs/PROJECT_JOURNAL.md](../docs/PROJECT_JOURNAL.md).

---

## DEC-018 — Phase 4.1 Executable Data Ingestion Contracts, Upgraded Safety Reserves & Non-Bypassable Real-Data Deferral

- **Date:** 2026-12-19
- **Status:** Accepted *(governs all Phase 4+ dataset loading, schema validation, genotype int8 encoding, and pre-flight resource gating)*
- **Context:** Phase 4.1 translated Phase 2 EDA findings into reusable, deterministic ingestion and integrity modules (`src/data/paths.py`, `src/data/schemas.py`, `src/data/loaders.py`, `src/data/integrity.py`, `src/data/smoke_validate.py`) under upgraded temporary safety reserves (`>= 1.5 GiB` internal system-drive free disk and `>= 1.0 GiB` available RAM). Live pre-flight measurement showed internal system-drive free space slightly below `1.5 GiB`, triggering the resource guard before real-data smoke validation.
- **Decision:**
  1. **Enforce Upgraded Reserves Without Bypass:** Maintain `1.5 GiB` (`1,536 MiB`) internal system-drive disk reserve (checked even when external storage is configured later), `1.0 GiB` (`1,024 MiB`) available RAM reserve, and conservative numerical thread limits (`max_num_threads = 4`) in [configs/runtime_config.json](../configs/runtime_config.json) and [src/data/runtime_guard.py](../src/data/runtime_guard.py). Never bypass resource guards; defer real-data execution whenever live reserves are breached.
  2. **Declarative Schema & Lossless Raw Preservation Contracts:** Enforce explicit column contracts, strict malformed-numeric errors, preservation of meaningful literal categorical strings (`"None"`/`"none"`), preservation of censored below-detection-limit soil strings (`"< 0.01"`), compact streaming `int8` TASSEL 2k SNP encoding (`{0, 1, 2}` with `-1` explicit missing sentinel and round-trip verification), and zero silent imputation/filtering/aggregation during ingestion.
  3. **Externalized Local Real-Data Expectations (`DEC-007`):** Keep competition-derived `v2` template counts and excluded environment identifiers strictly in local Gitignored `docs/local/v2_template_expectations.json`, keeping tracked source code, tests, and documentation free of competition records and personal paths.
  4. **Adopt Phase 3 Scientific Review Clarifications:** Record and enforce all seven human-reviewed scientific caveats in the local implementation roadmap (comparative evaluation of BLUE/BLUP/means, leakage vigilance in within-env adjustments, APSIM temporal eligibility prior to CV ablation, distinction between model publication dates and the February 1, 2026 external-data cutoff, location + scale restoration for z-scored yields, provisional resource estimates until measured, and empirical proof for ensembles).
- **Rationale:** Establishes reproducible, leak-free ingestion contracts validated by synthetic unit tests while protecting Windows system stability and maintaining strict data-sharing compliance.
- **Alternatives Considered:** Lowering the `1.5 GiB` internal disk reserve to force real-data smoke execution immediately — rejected because Phase 4.1 explicitly prohibits bypassing resource guards; hardcoding competition counts/environment IDs inside tracked Python validators — rejected under `DEC-007`.
- **Validation Evidence:** `13` passing synthetic unit tests (`pytest -v`) across [tests/test_data_ingestion_and_integrity.py](../tests/test_data_ingestion_and_integrity.py), [tests/test_runtime_guard.py](../tests/test_runtime_guard.py), and [tests/test_testing_config.py](../tests/test_testing_config.py); live guard deferral logged in local `docs/local/PHASE_04_01_DATA_INGESTION.md`.

---

## DEC-019 — Phase 4.2 Phenotype Preparation Architecture, Identifiable Schur-Complement BLUE Candidate & Stage-1 BLUP Deferral

- **Date:** 2026-12-21
- **Status:** Accepted *(governs fold-isolated phenotype preparation; final modeling target and weighting strategy remain deferred to Phase 4 CV)*
- **Context:** Phase 4.2 requires reusable, leakage-safe phenotype preparation functions across candidate representations (simple `(Env, Hybrid)` means, within-environment centered/standardized targets, fixed-effect adjusted BLUEs, and candidate replication/precision weights) using existing NumPy/SciPy/Pandas dependencies only while Phase 4.1 real-data smoke validation remains gated by live resource reserves (`DEC-018`).
- **Decision:**
  1. **Multi-Candidate, Zero-Mutation, Fold-Isolated Phenotype Layer ([src/data/phenotypes.py](../src/data/phenotypes.py)):** Implement stateless preparation primitives that never mutate input DataFrames, never impute missing yields, never discard biological outliers automatically, separate all-missing `(Env, Hybrid)` groups from supervised labels, preserve `NaN` (never `0.0`) for single-replicate variance/SE and invalid zero-variance/single-hybrid standardizations, and strictly isolate training preparation (`prepare_training_phenotypes`) from held-out evaluation target construction (`prepare_evaluation_targets`).
  2. **Pair-Level Default Environment Scaling With Explicit Weighting Alternatives:** Default within-environment centering and standardization to aggregated `(Env, Hybrid)` pair-level statistics (`granularity_basis = "pair"`) so heavily replicated checks do not dominate environment location/scale, while supporting `plot`-level and reliability-weighted unbiased variance alternatives for later CV ablation.
  3. **Identifiable Within-Environment Fixed-Effect BLUE Candidate Without Arbitrary Pseudoinverses:** Implement per-environment fixed-effect BLUE estimation (`estimate_within_environment_blues`) using nested agricultural blocking detection (`Experiment:Replicate:Block` $\to$ `Experiment:Replicate` $\to$ `Experiment`), exact bipartite graph connectedness checking ($C = 1$), exact residual df verification, and a compact $(K-1)\times(K-1)$ Schur-complement Cholesky solver under $\sum \beta_k = 0$ with exact block-inverse BLUE standard errors. Refuse arbitrary pseudoinverse estimates on disconnected, rank-deficient, ill-conditioned, or zero-residual-df designs; instead record full diagnostics, attempt coarser complete strata when enabled, and fall back transparently to simple means (`blue_status = "fallback_simple_mean"`, `blue_se = NaN`).
  4. **Strictly Finite Candidate Weights & Deferred Stage-1 BLUP:** Expose equal, replicate-count, $\sqrt{n}$, raw inverse-$\text{SE}^2$, environment-pooled precision, and BLUE inverse-$\text{SE}^2$ weight candidates with a hard zero-infinity invariant (`NaN` for zero-variance or $n=1$ groups), deferring final weight selection to CV. Defer full Stage-1 REML mixed-effects BLUP preparation (`BLUP_DEFERRED_NOTES`) as a separate optional experiment to avoid Stage-1/Stage-2 double shrinkage.
  5. **Harden Phase 4.1 Smoke Validation & Gate Real-Data Execution:** Apply numerical thread limits strictly before importing `numpy`/`pandas`/`scipy`, verify raw files via byte-level SHA-256 distinct from file existence, verify genotype `int8` encoding directly against original raw source tokens, and require Phase 4.1 real-data smoke validation to pass under unchanged `DEC-018` reserves before executing Phase 4.2 transformations on real competition data.
- **Rationale:** Ensures every phenotype transformation and experimental-design adjustment is mathematically identifiable, leakage-free, numerically stable on existing lightweight CPU dependencies, and cleanly verifiable via hand-calculable synthetic tests prior to real-data acceptance.
- **Alternatives Considered:** Installing `statsmodels` or `lme4`/R bindings for mixed-effects REML (rejected under `DEC-017` zero-new-dependencies rule and Stage-1 BLUP double-shrinkage risk); using `np.linalg.pinv` on rank-deficient/disconnected designs (rejected because arbitrary minimum-norm coefficients across disconnected components are non-estimable and scientifically misleading); using infinite inverse-variance weights on zero-variance replicates (rejected as numerically invalid).
- **Validation Evidence:** `22` passing synthetic unit tests (`pytest -v`, `8.62s`) including independent dense OLS cross-checks in [tests/test_phenotypes.py](../tests/test_phenotypes.py) and source-token/SHA-256 checks in [tests/test_data_ingestion_and_integrity.py](../tests/test_data_ingestion_and_integrity.py); pre-import thread-limit subprocess check; local report `docs/local/PHASE_04_02_PHENOTYPE_PREPARATION.md`.

---

## DEC-020 — External Storage Architecture, Copy-Only Verified Migration & Phase 4.1/4.2 Real-Data Acceptance

- **Date:** 2026-12-21
- **Status:** Accepted *(closes Phase 4.1 and Phase 4.2 real-data acceptance; keeps original internal raw data intact pending separate approval)*
- **Context:** Following arrival of a user-confirmed external USB HDD, Phase 4.2A required safely integrating external storage without committing personal paths, performing non-destructive SHA-256-verified raw dataset migration, and completing deferred Phase 4.1 real-data smoke validation and Phase 4.2 real-data phenotype/BLUE feasibility audits.
- **Decision:**
  1. **Machine-Specific External Storage Config & Strict Failure Semantics ([src/data/external_storage.py](../src/data/external_storage.py), [configs/local_storage.example.json](../configs/local_storage.example.json)):** Keep the Git repository, virtual environment, source code, and tests on the internal drive while resolving external storage (`raw`, `processed`, `cache`, `kernels`, `models`, `experiments`, `submissions`, `backups`) solely through Gitignored `configs/local_storage.json` or `G2F_EXTERNAL_STORAGE_ROOT`. Prohibit silent fallback when configured external storage is unavailable (`ExternalStorageUnavailableError`), prohibit writes outside the designated storage root (`StorageBoundaryError`), keep persistent caching disabled unless explicitly enabled within `max_cache_size_mb` (`CacheBudgetExceededError`), and enforce a separate external-drive safety reserve alongside unchanged `1.5 GiB` internal disk and `1.0 GiB` RAM reserves.
  2. **Copy-Only Verified Migration & Non-Deletion Policy:** Preserve all original internal-drive raw files unchanged until explicit separate user approval for deletion; retain `400k` VCF compressed and unextracted; record both previously verified digests and newly established baseline SHA-256 digests strictly locally under `docs/local/`.
  3. **Real-Data Schema Corrections Preserving Raw Fidelity:** Reclassify mixed-type metadata columns (`Pounds_Needed_Grain_Moisture`, `Cardinal_Heading_Pass_1`) as verbatim `string_columns` rather than numeric columns so collaborator text notes and compass strings are never coerced or discarded, and fix explicit `v1`/`v2` side-by-side SHA-256 parsing in [src/data/smoke_validate.py](../src/data/smoke_validate.py).
  4. **Close Phase 4.1 & 4.2 Real-Data Acceptance Without Locking Modeling Target:** Record Phase 4.1 and Phase 4.2 real-data acceptance as PASSED based on verified sequential smoke validation and exact historical EDA reconciliation. Keep simple means, fixed-effect BLUEs, centered/standardized targets, and candidate weights open for Phase 4 CV comparison, documenting explicitly that connectedness establishes contrast estimability (distinct from positive residual df for variance/SE estimation) and that diagonal BLUE inverse-variance weights remain an approximation.
- **Rationale:** Decouples heavy datasets/future artifacts from constrained internal storage without risking silent path fallbacks, data loss, or personal-path leaks in Git, and proves ingestion contracts and phenotype/BLUE code behave accurately on real competition data before genotype preprocessing begins.
- **Alternatives Considered:** Moving the entire Git repository and `.venv` to the slower USB HDD (rejected — degrades I/O and tool responsiveness); automatically deleting internal raw files immediately after copy (rejected — requires explicit separate user approval); silently falling back to internal data or `v1` testing files when external storage is disconnected (rejected — risks silent evaluation-universe drift).
- **Validation Evidence:** `27` passing unit tests (`pytest -v`, `3.09s`) including [tests/test_external_storage.py](../tests/test_external_storage.py); full real-data acceptance runs and manifests stored locally under `docs/local/PHASE_04_02A_STORAGE_AND_REAL_DATA_ACCEPTANCE.md`, `docs/local/external_migration_manifest.json`, `docs/local/phase_04_01_smoke_result.json`, and `docs/local/phase_04_02_phenotype_audit_result.json`.

---

## DEC-021 — Phase 4.3 Inductive Genomic Preprocessing, VanRaden Additive GRM & Vitezica Dominance Kernels

- **Date:** 2026-12-21
- **Status:** Accepted *(governs genomic preprocessing and kernel construction for Phase 4 modeling; final QC thresholds and variance-component weighting remain deferred to CV)*
- **Context:** Phase 4.3 implements reusable, memory-efficient, leakage-safe genomic preprocessing and relationship-kernel utilities for the `2k` SNP panel (`int8` dosages) prior to formal validation split construction and Ridge/RR-BLUP/GBLUP/$G \times E$ modeling.
- **Decision:**
  1. **Exact Identity & Non-HWE QC Policy ([src/data/genotypes.py](../src/data/genotypes.py)):** Match hybrid identifiers strictly case-sensitively without silent normalization or merging reciprocal crosses; identify case-only mismatches and genotype-missing historical phenotypes for explicit future fallback handling; apply NO Hardy–Weinberg equilibrium filtering (inappropriate for structured F1 hybrid breeding panels) and do NOT automatically drop high-missingness hybrids; strictly separate conventional biallelic MAF from collapsed non-major-allele frequency using streaming fixed-field `2kSites.vcf` metadata.
  2. **Strict Inductive Fit/Transform With Training Hybrid Deduplication:** Deduplicate training hybrid IDs prior to allele-frequency estimation; freeze retained marker indices/order, training $p_j$, fractional float imputation dosages $2p_j$ (preserving observed dosages, never zero-imputing or rounding to `int8`), additive centering/scaling parameters, and GRM denominators ($c_A$, $c_D$) inside read-only state applied unchanged to validation/testing hybrids. Leave candidate QC thresholds open for fold-local CV tuning rather than full-dataset selection.
  3. **Additive & Independent Dominance Kernels (No Variance Components Yet):** Compute VanRaden (2008) Method 1 additive GRMs and cross-kernels via memory-budgeted block matrix multiplication without independently recentering prediction hybrids or allocating plot/pair-level covariance matrices. Compute Vitezica, Varona & Legarra (2013) orthogonal frequency-adjusted dominance encoding (excluding confirmed multiallelic markers by default) independently of additive kernels, using explicit HWE expected dominance (`0.0` for Vitezica, `2pq` for `simple_het`) for missing SNPs rather than inferring heterozygosity from mean-imputed additive dosages.
  4. **Parent-Aware Diagnostics & Unmodified Extreme BLUE Phenotypes:** Treat parent-aware GCA/SCA modeling as an optional future candidate without assuming maternal/paternal roles or fitting target-derived parent effects outside training folds. Preserve all raw phenotypes untouched following extreme BLUE-adjustment investigation (including multi-experiment offset diagnostics archived locally).
- **Rationale:** Prevents transductive allele-frequency and recentering leakage, respects hybrid maize quantitative-genetics assumptions (Vitezica orthogonality, non-HWE F1 structure, multiallelic encoding limits), avoids unnecessary dense memory allocations, and ensures mathematical correctness via hand-calculable unit tests prior to modeling.
- **Alternatives Considered:** Applying HWE filters or dropping high-missingness hybrids (rejected as biologically unjustified); zero-imputing missing SNPs or rounding fractional $2p$ back to `int8` (rejected as biased/lossy); inferring missing dominance from mean-imputed additive dosages (rejected because `2p` falsely creates artificial heterozygosity); independently recentering validation/test GRMs (rejected as incompatible with joint BLUP cross-covariance theory).
- **Validation Evidence:** `34` passing synthetic unit tests (`pytest -v`, `3.92s`) including [tests/test_genotypes.py](../tests/test_genotypes.py); pre-import thread-limit subprocess check; real-data diagnostics and progressive GRM benchmarks archived locally in `docs/local/PHASE_04_03_GENOTYPE_PREPARATION.md` and `docs/local/phase_04_03_genotype_audit_result.json`.

---

## DEC-022 — Phase 5 Evaluation Metric Policy, Pre-Registered Rolling Validation & Leakage-Prevention Architecture

- **Date:** 2026-12-21
- **Status:** Accepted *(governs evaluation metrics, validation splits, and leakage isolation prior to Phase 6 genomic-only baseline modeling)*
- **Context:** Before training yield prediction models (and while temporarily deferring environmental feature engineering in Phases 4.4–4.5), Phase 5 required a trustworthy, leak-free evaluation metric engine, deterministic historical rolling validation folds mirroring unseen-hybrid cohort rotation, nested training-only tuning splits, and strict automated isolation checks.
- **Decision:**
  1. **Strict Competition Metric & `strict_flag` Undefined Policy ([src/evaluation/metrics.py](../src/evaluation/metrics.py)):** Evaluate primary performance strictly as equal-weight mean within-environment Pearson correlation (`Mean_r`) over unique `(Env, Hybrid)` keys using finite observed `(Env, Hybrid)` mean yield as a provisional internal evaluation reference (never swapping targets per model). Default to `strict_flag` so any undefined environment invalidates `primary_mean_r` (`None`), while exposing `defined_only`, `undefined_as_zero`, global Pearson $r$, RMSE, MAE, mean bias, Spearman $r$, and seen/unseen summaries purely as clearly labeled diagnostics. Explicitly mark undocumented EvalAI backend edge-case behaviors and hidden phenotype aggregation as unresolved.
  2. **Pooled vs. Fold-Level Reporting:** Always report `equal_env_pooled_mean_r` alongside fold-level averages and explicitly flag unequal environment counts across folds so fold averages are never silently substituted for equal-environment weighting.
  3. **Deterministic Rolling Validation & Pre-Registered Confirmation Fold ([src/evaluation/validation.py](../src/evaluation/validation.py)):** Use expanding-window even-year rolling outer folds (`2020`, `2022`, `2024`) with valid `(Env, Hybrid)` pairs as primary denominator, preserving genotype-missing validation pairs for fallback prediction and preserving exact case-sensitive identifiers without merging reciprocal crosses. Pre-register `2024` as a **late-stage confirmation holdout** *before inspecting any model scores*, reserving `2020` and `2022` for iterative development while documenting the coverage trade-off and requiring nested training-only inner splits (`build_inner_rolling_splits`) for hyperparameter selection.
  4. **Structural Leakage Isolation & Deferred Phase 4.3 Ablations:** Separate model-facing `val_features_df` (target-free, harvest-free, post-season-free) from evaluator-only `val_eval_targets_df`, enforce standardized prediction tables (`format_model_predictions`), require fold-local genomic preprocessor refits inside every fold, and keep Phase 4.3 genomic design choices tracked in `Phase43AblationGuardrails` pending controlled CV ablation.
- **Rationale:** Prevents misleading primary scores from constant/degenerate environments or Simpson-like global correlation artifacts, guards against iterative hyperparameter overfitting on outer evaluation folds, and ensures every future model operates through an identical, structurally leak-proof evaluation interface.
- **Alternatives Considered:** Treating `defined_only` or `undefined_as_zero` as verified official EvalAI behavior (rejected — undocumented backend rule); tuning hyperparameters on outer `2020`/`2022`/`2024` folds and reporting those scores as independent generalization estimates (rejected — selection bias); evaluating each model on its own preferred training target (rejected — invalidates cross-model comparisons).
- **Validation Evidence:** `38` passing synthetic unit tests (`pytest -v`, `11.78s`) including [tests/test_evaluation.py](../tests/test_evaluation.py); clean pre-import thread-limit subprocess check; real-data fold audit archived locally in `docs/local/phase_05_fold_manifest.json` and `docs/local/PHASE_05_01_EVALUATION_METRICS.md`, `PHASE_05_02_HISTORICAL_VALIDATION.md`, `PHASE_05_03_LEAKAGE_AND_REPRODUCIBILITY.md`.

---

## DEC-023 — Phase 6.1–6.2A Historical Reference Baselines, Hybrid-Aggregated Genomic Ridge & Cached-SVD Nested Tuning

- **Date:** 2026-12-30
- **Status:** Accepted *(establishes initial development baselines on `2020`/`2022`; `2024` confirmation holdout remains strictly untouched)*
- **Context:** Phase 6.1–6.2A begins supervised modeling using the Phase 5 rolling validation framework, establishing training-only historical baselines (`M0A`, `M0B`) and initial additive genomic Ridge Regression (`M1`) without touching the pre-registered `2024` confirmation holdout or tuning hyperparameters on outer development folds.
- **Decision:**
  1. **Common Evaluation Reference & Strict Confirmation-Fold Guard ([src/models/phase6_runner.py](../src/models/phase6_runner.py)):** Evaluate all models identically against `yield_mean` under `strict_flag` with explicit subgroup undefined-correlation counts, report both full-cohort (primary) and genotype-available-only metrics, and block evaluation/fitting of the `2024` `confirmation_holdout` by default (`allow_confirmation_fold=False`).
  2. **Exact Hybrid-Level Aggregation for Genomic-Only Ridge ([src/models/genomic_ridge.py](../src/models/genomic_ridge.py)):** Exploit mathematically exact aggregation of training `(Env, Hybrid)` observations to weighted hybrid means `(y_bar_h, W_h)` — comparing `equal_pair` vs. `equal_hybrid` weighting — while documenting explicitly that equivalence breaks once environmental or row-specific features vary per observation.
  3. **Initial Biallelic-Only Additive Candidate & Cached Single-SVD Nested Tuning:** Add optional `biallelic_only_additive=True` (requiring confirmed VCF metadata) in [src/data/genotypes.py](../src/data/genotypes.py) as an initial experimental choice (not final marker selection), impute/center strictly using deduplicated training hybrids, fit unpenalized intercepts (`sklearn.linear_model.Ridge(solver='svd')`), and tune `alpha` strictly inside training-only nested rolling folds using an exact cached weighted economy SVD (with boundary-triggered inner-only grid expansion).
  4. **Explicit Missing-Genotype Fallback Policy:** Preserve all evaluation keys by falling back to training historical hybrid means (or training population mean) on the model's target scale while flagging fallback scale-mismatch risks when genomic predictions are heavily shrunk.
- **Rationale:** Establishes reproducible, leak-free genomic and non-genomic benchmarks at low CPU/RAM cost, confirms mathematical equivalence against expanded regression and explicit `sklearn` SVD, and surfaces weighting/regularization lessons to guide variance-component GBLUP next.
- **Alternatives Considered:** Repeating full `sklearn` SVDs across every `alpha` inside nested tuning (rejected — redundant compute); tuning `alpha` on outer `2020`/`2022` folds (rejected — selection bias); dropping missing-genotype validation rows (rejected — biases full-cohort comparison); silently falling back to internal raw data when external storage was disconnected (rejected under `DEC-020`).
- **Validation Evidence:** Synthetic unit tests in [tests/test_models_phase6.py](../tests/test_models_phase6.py) (including exact weighted aggregation equivalence, unpenalized intercept shift invariance, and `1e-11` cached-SVD vs. `sklearn` SVD equivalence); pre-import thread-limit check; local development reports `docs/local/PHASE_06_01_REFERENCE_BASELINES.md`, `docs/local/PHASE_06_02A_GENOMIC_RIDGE.md`, and `docs/local/EXPERIMENT_REGISTER.md`.












