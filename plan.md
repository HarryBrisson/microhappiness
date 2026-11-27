# Plan: fix GSS weighting and point-estimate inconsistencies before uncertainty work

## Why this comes first

The PLACES/ACS uncertainty work (report §9.2–9.3) propagates margin error through the cell
predictions `p` and the sensitivity vector `b = M⁻¹AᵀWp`. Both depend on the fitted coefficients,
and the joint-vs-coefficient-only comparison depends on the coefficient covariance. Today the fit is
unweighted and uses model-based (iid) standard errors, while the seed and calibration target are
design-weighted. Fixing this changes the point estimates (e.g. unemployed −.32 → −.44,
lives_alone −.02 → −.08, intercept −1.38 → −1.26) and widens coefficient SEs by about 1.18–1.28×.
Any uncertainty numbers computed before the fix would have to be redone.

## Starting point

Work is on branch `fix_gss_weighting`, from `upstream/main` at a8c68ee (2026-10-19). This plan
builds on what upstream already has:
- `_design.seed_design` (383372c): rebuilds the seed-cell design matrix in `estimate.py`,
  `outcomes.py` and `atus_outcomes.py` and checks it against the fit-time design.
- `--checkpoint-dir` on `run.py`: dumps each stage, including the pre-calibration estimates
  (`05_estimates_before_calibration`) and the target and offsets (`06_published_values`).
- `diagnostics/compare_outputs.py`: per-column differences between two runs' CSVs.
- The happiness metrics in the spec list only the `happiness_*` layers (a8c68ee).
- A pinned stack: Python 3.12.7 and `poetry.lock` (statsmodels 0.14.6, pandas 3.0.3). All
  runs and tests below use it. The numbers in this plan were computed in the local `.venv`
  (Python 3.10, statsmodels 0.15.0), which does not match. GSS sample counts and weighted
  shares don't depend on the stack; fitted values still need re-checking in it. The test counts
  were re-checked (see "Tests for the acceptance criteria").

## Where runs write

`run.py`, `outcomes.py` and `atus_outcomes.py` all default `--out-dir` to `data/national`, including
for `--states` runs. Every Illinois or other non-national run in this plan passes its own
`--out-dir` (e.g. `data/baseline/il`, `data/il_debug/<step>`), otherwise it replaces the national
CSV with Illinois rows and writes Illinois offsets into the national `aggregation_spec.json`. §2.5
changes the default so this can't happen by accident.

## Phase 0 — Baseline snapshot

Record the current state so every later change can be compared against it.

- [x] Produce the baseline by running the unmodified `upstream/main` code in the pinned stack:
      national tract and ZCTA runs with `--out-dir data/baseline --checkpoint-dir
      data/baseline/ckpt_<geo>` (not committed). The local `data/national/*.csv` files are from
      the 2026-10-18 code, before upstream's converged-rake rebuild, so they are not the baseline.
      The rebuilt values live on Penlight; compare the new baseline to them if a copy is
      available (`diagnostics.compare_outputs`).
- [x] Record (in `data/baseline/`): national offsets for both metrics and both geographies, from
      the checkpoints' `06_published_values`. Known so far: `pct_very_happy` tract δ = 4.335
      (report line 295); ZCTA 4.375, `happiness_index` ZCTA 3.138 (committed spec, a8c68ee). The
      spec holds only the last geography run's offsets (§2.3). Also record target T = 31.026,
      coefficients and SEs (report Table 2, in §2 "Step 1: Fit"), median 90% CI width (1.74),
      and the output-check script's results (see the next item).
- [x] Write an output-check script (`diagnostics/check_outputs.py`), since `validate.py` has no
      entry point and nothing calls `convergent_validity_depression`. For a given `--out-dir` it
      writes a JSON with convergent validity against PLACES depression (tract only) and the
      `national_trend` correlation. The pre-calibration gap (δ) is already in the checkpoints,
      and after calibration `national_level` is zero by construction, so it is not a test. Run it
      on the baseline now and again in Phase 3.
- [x] Run the IL debug path with `--states 17 --out-dir data/baseline/il --checkpoint-dir
      data/baseline/il/ckpt` and keep its outputs as the fast-comparison baseline.

**Done 2026-11-26.** All four items are complete; the results are in `data/baseline/BASELINE.md`.
- The pinned stack reproduces the known values: tract δ 4.335, ZCTA δ 4.375 / 3.138, T 31.026,
  median CI width 1.74, and the plan's "before" coefficients. New: tract `happiness_index`
  δ = 3.119; IL δ = 4.060 / 2.807.
- Convergent validity: r(happiness_index, depression) = −0.273 nationally, −0.220 in IL.
  National trend r = 0.364 (0.109 without 2021/2024). Production-fit pseudo-R² 0.0573 (logit),
  R² 0.1066 (OLS).
- Not done: no copy of the Penlight values was available, so the baseline was not compared with them.
- Found: the rake does not converge for 5 tracts and 2 ZCTAs (max margin error 0.21; about 8,000
  adults, e.g. Folsom State Prison's tract). Pre-existing and negligible for δ; not addressed here.
- `check_outputs.py` caches PLACES DEPRESSION in `data/places_cache/DEPRESSION_tract_us.json`.
  Keep that file when the cache is refetched for §2.2, so Phase 3 uses the same depression data.

## Phase 1 — Survey weights and design-based variance

### 1.1 Load the design variables
- [ ] Add `vstrat` and `vpsu` to `GSS_COLUMNS` (`gss.py:20`).
- [ ] Build a cluster id `year × vstrat × vpsu`. Stratum codes are year-specific: no `vstrat` code
      appears in more than one year. Most years have 2 PSUs per stratum (2018: 78 strata,
      156 clusters; 2022: 66/132; 2024: 67/134). 2021 is different: 9 strata with 177–705
      distinct `vpsu` codes each, i.e. 3,563 clusters for its 4,032 respondents, so 2021 is close
      to unclustered and contributes almost iid variance. The fit sample is 1985–2024, so the
      1972–74 years with no design codes do not enter the fit; still fail loudly if any fit row
      lacks a cluster id.
- Clustering on PSU alone ignores the strata. GSS's own design-based estimates use both
  (MR137: "All analyses adjusted for strata and clustering"; its example code is
  `svyset [pweight=wtssps], strata(vstrat) psu(vpsu) singleunit(scaled)`). MR137 also confirms
  that strata and clustering are not used for 1972–74, which were quota samples. So the
  cluster-only SEs planned here are somewhat conservative compared with GSS's method. That is
  acceptable for this pass; a stratified (Taylor-linearised) variance would need a survey
  package such as `samplics`, since statsmodels has none.
  Source: https://gss.norc.org/Documents/reports/methodological-reports/GSS%20MR137%20Poststratification%20Weights.pdf

### 1.2 How weights are pooled across years
- Use `wtssps` (already used by the seed `estimate.py:40–41` and target `calibrate.py:18`).
- Year normalisation. Raw `wtssps` pooled across years makes each year's influence
      proportional to its weight total; 2021 alone is 2,266 of 20,140 fit rows (11%), the
      largest single year. Options:
      (a) raw `wtssps`, (b) rescale so each year's weights sum to its n, (c) equal total per year.
      Whatever is chosen must be used identically in the fit, the seed and the target T.
      **Decision: (a).** It matches current GSS practice: the GSS FAQ and MR137 recommend WTSSPS
      with no per-year adjustment, and SDA's all-years composite weight pools it raw. MR52 (1988)
      prefers giving each year equal weight, (c), but concludes the correction is usually not
      needed (see below).
- Sources (read 2026-11-15):
  - GSS FAQ: "The GSS recommends using the weight WTSSPS for most analyses as it spans 1972
    through 2024" and "The GSS team does not recommend analyzing unweighted GSS data."
  - MR137 (2024): for analyses spanning 1972–2022, "WTSSPS should be the default weight";
    WTSSNRPS is recommended only for analyses limited to 2004 onward. The fit spans 1985–2024,
    so WTSSPS is the right weight.
  - The current documents (FAQ, MR137, Codebook Appendix A) do not address per-year rescaling
    when pooling years; only MR52 does (below). Indirect evidence is consistent with (a):
    Appendix A says the weights are rescaled "so that the sum is the total number of completed
    interviews", and SDA's all-years composite weight (COMPWT) pools WTSSPS (before 2004) and
    WTSSNRPS (2004 on) raw, with one global factor (75,699/75,700.601 ≈ 0.99998).
  - Local check: per-year sums of `wtssps` match each year's n to within about 1, so (a) and
    (b) give effectively the same weights. Only (c) would change results.
  - Appendix A ("Time") warns that the merged GSS does not sample time evenly (sample sizes vary,
    years are missing) and points to Methodological Report 52 for possible adjustments.
  - MR52 (Smith 1988), Appendix 1, treats each survey year as an equal unit of time and proposes
    weighting years equally, i.e. (c). It concludes that the distortion from unequal year sizes
    is usually small enough not to correct; it is largest when both the sample size and the
    outcome vary across years. Both do here (2021 is the largest year and the least happy).
    Local check: T is 31.03 under (a) and 31.91 under (c).
  - Links: https://gss.norc.org/faq.html ·
    https://gss.norc.org/Documents/reports/methodological-reports/GSS%20MR137%20Poststratification%20Weights.pdf ·
    https://gss.norc.org/content/dam/gss/get-documentation/pdf/codebook/A.pdf ·
    https://sda.berkeley.edu/sdaweb/docs/gss24rel1/DOC/GSSWeights-2024_forSDAcodebook.pdf

### 1.3 Weighted fits with cluster-robust covariance (`estimate.py`)
- [ ] `fit_models` (`estimate.py:22–31`): replace `smf.logit(...)` with
      `smf.glm(..., family=Binomial(), var_weights=w)` and
      `.fit(cov_type="cluster", cov_kwds={"groups": cluster_id})`; replace the OLS with
      `smf.wls(..., weights=w)` fit with the same cluster covariance.
- [ ] Normalise weights to mean 1 within the fit sample so likelihood-based diagnostics stay
      interpretable.
- Note (checked 2026-11-15, statsmodels 0.15.0): statsmodels warns "cov_type not fully supported
  with var_weights". The warning is a blanket one; the cluster covariance it returns equals the
  hand-computed weighted CRV1 sandwich. `tests/test_design_variance.py` keeps checking this, and
  pyproject silences the warning in tests. Confirm it on the pinned statsmodels 0.14.6.
- [ ] Check every consumer of the fitted objects still works with GLM/WLS results:
      `_design.seed_design` (its `check_design` rebuilds the fit-time design from the model's
      frame, so confirm it still matches for weighted GLM/WLS fits), `predict_cells`, and
      `_draw_predictions` (`estimate.py:134–135` draw from `cov_params()`, which will now be
      cluster-robust; no change needed beyond confirming that).
- [ ] Confirm the reported `n_fit` still computes. Record the production fit's McFadden
      pseudo-R² before (unweighted) and after (weighted) in the before/after table. The 0.02
      variance-ceiling gate is not affected: `step0_variance_ceiling` fits its own M0 ceiling
      model and already weights it (`freq_weights=wtssps`).

### 1.4 Graft fits (`fit_models_m5`, `estimate.py:102–119`)
- [ ] Apply the same weighting and cluster covariance to the mental-health and smoker grafts, so
      `bse` used for the graft draws is design-based.
- [ ] Fix the missing-outcome bug: `very_happy = (happy == 3).astype(int)` turns missing HAPPY into
      0, and the later `dropna(subset=["very_happy", ...])` cannot catch it (5 respondents in the
      mental fit, 28 in the smoker fit). Drop on `happy` instead.
- [ ] Weight the conditional shares `cond[extra]` (`estimate.py:117–118`), currently unweighted
      means, so the M5 seed extension matches the weighted base seed.

### 1.5 Calibration target consistency
- [ ] Make `calibrate.gss_national` use the same weights and year normalisation as the fit.
- [ ] Replace `fillna(1.0)` with an explicit check in both `calibrate.py:18` (target) and
      `estimate.py:41` (`build_seed`); `wtssps` has no missing values in the fit sample, so a
      missing weight should be an error, not weight 1. `tests/test_weights.py` expects both to
      raise. The same pattern is in `validate.py:40,131`, `temporal.py:28,77`, `density.py:86` and
      `outcomes.py:130,294`; leave those for the outcomes change (Phase 3, last item) but list
      them there.
- The fit, seed and target use different samples, and this is not fixed here:
  - T: every respondent with HAPPY, 1972–2024 (70,869 rows): 31.03%.
  - Fit: complete cases, 1985–2024 (20,140 rows): weighted 29.81%.
  - Seed: complete predictors, 1985–2024 (20,235 rows, including 95 with no HAPPY; the seed
    describes predictors only, so that is fine).

  The T-vs-fit difference is about 1.2 points of δ: about 0.9 from including 1972–84 (T on
  1985+ is 30.12%) and about 0.3 from dropping respondents with missing predictors. Whether T
  should use the fit years is part of the §2.4 decision.

### 1.6 Expected result
- Weighted average prediction should close the current 0.46-point gap to the weighted actual
  (29.35 vs 29.81). The tract offset δ (4.335) should fall by roughly that much, not to zero.
  About 1.2 points of δ is the T-vs-fit sample difference (1.5). The remaining ~2.7 points are
  unexplained so far; candidates are the Phase 2 issues and the M5 margins. Phase 3 measures
  each one.
- Coefficient-MC CI widths should grow by roughly 20%.

## Phase 2 — Other point-estimate fixes

### 2.1 Align "married" between GSS and ACS
- [ ] ACS B12001 "Now married" (`_004E`, `_013E`) includes separated, while the GSS recode puts
      separated (MARITAL = 4) in `prev_married`. Subtract the separated lines (male `_007E`, female
      `_016E`; verify against the Census API variable labels first) so both sides mean "married,
      not separated". The change goes in `acs.MARRIED` (`acs.py:22`, pulled via `_VARS`) and
      `_margins_from_frame` (`acs.py:109`); both the keyed API path and the summary-file path use
      them, so one edit covers both.
- [ ] Update the comment at `gss.py:101` to state the alignment explicitly.
- [ ] Fix `bin_gss` turning missing MARITAL into "not married": `(marital == "married")` is False
      for NaN. The file has 66 respondents with missing MARITAL; 13 of them are in the fit sample
      as unmarried. Keep them missing so `dropna` excludes them (found while writing the tests).
- [ ] Note in METHODOLOGY that B12001's universe is 15+ while GSS is 18+ (not fixed here).
- WTSSPS is itself raked to "Currently married / Not currently married" (MR137), using CPS ASEC
  and ACS controls (2021–22: the 2019 5-year ACS PUMS). MR137 does not say whether separated
  counts as currently married. Weighted GSS shares, from the local file: 2022 married 50.2%,
  separated 2.4%; 2024 married 51.1%, separated 2.4%.
- [ ] Confirm the control definition. PUMS `MAR` codes separated (4) apart from married (1), so
      the control most likely excludes separated, which matches the GSS recode. Check the ACS
      2019 5-year 18+ share with `MAR == 1` against the weighted GSS 2021–22 married share
      (about 50%). If they match, record that the GSS side already means "married, not
      separated" by construction.
- [ ] Add a national margin consistency check (`diagnostics/`): for each predictor (married,
      employment, home_owner, lives_alone, income4, health), compare the weighted GSS share for
      recent years with the population-weighted national ACS/PLACES margin. For married this
      measures the 15+ vs 18+ universe gap that is not fixed here. Large gaps on any predictor
      feed δ, so run it before and after 2.1 and include it in the Phase 3 δ breakdown.

### 2.2 Use adult population, not total population
- [ ] `places.py:55` stores PLACES `totalpopulation` (all ages) as `adult_pop`. The published tract
      CSV's `adult_pop` sums to 327.7M (report §10); the current PLACES cache sums to 331.0M for
      tracts and 313.9M for ZCTAs. The US 18+ population is about 260M. The `places.py` docstring
      (line 15) wrongly says `totalpopulation` is the adult population; fix it.
- [ ] Both 2025 releases (tract `cwsq-ngmh`, ZCTA `qnzd-25i4`) have a `totalpop18plus` field
      (checked 2026-11-15). Add it to the `$select` (`places.py:49`) and use it for `adult_pop`.
- [ ] The 2023 tract release (`em5e-5hvn`) used for the KY/PA backfill has no `totalpop18plus`.
      For those rows, take 18+ population from ACS B01001 (sum of the 18+ age lines) per tract.
- [ ] Delete the `data/places_cache/` files so the new field is fetched.
- [ ] This changes the population weights in the national calibration and any aggregation, so it
      shifts δ.

### 2.3 Fix how the spec records each run
- [ ] `publish.write_spec` overwrites `spec["calibration"]` on every run, so the tract offset
      (4.335) is replaced by the ZCTA run's (4.375). Store offsets keyed by geography:
      `{"tract": {...}, "zcta": {...}}`. Re-running one geography replaces only its own offsets.
- [ ] `publish.write_outcomes_spec` (`spec["outcomes"]["calibration"]`) and
      `publish.write_atus_spec` (`spec["atus_outcomes"]["calibration"]`) have the same overwrite.
      Record them; fix them with the outcomes work (Phase 3, last item).
- The happiness metrics listing every layer in the spec is fixed upstream (a8c68ee, with
  `tests/test_publish.py`).
- [ ] `write_atus_spec` reuses the GSS `CI_NOTE` (`publish.py:225`), which says the interval comes
      from "the fitted GSS coefficients"; the ATUS model is fit on ATUS. Give ATUS its own note.

### 2.4 Open decision (not implemented here)
- The target T pools all GSS years 1972–2024 (`calibrate.gss_national`, called at `run.py:89`), while the ACS margins are 2022 and the
  fit uses 1985–2024. Consider a recent-years target. Flag for discussion; do not change in this
  pass. Inputs for the decision:
  - Levels (weighted % very happy): 1972–2024 31.03; 1985–2024 30.12; 2018–2024 23.98; 2018–2024
    without 2021 and 2024 27.45. By year: 2018 31.50, 2021 19.37, 2022 24.75, 2024 23.40. A
    2018–2024 target would lower T by about 7 points.
  - Mode break: 2021 (push-to-web) and 2024 were the GSS web-mode waves. Their drop mixes a mode
    effect and real change, which `temporal.py` says can't be separated. 2022 is not a web-mode
    wave in the code and is also low.
  - Weight: under raw weighting (1.2), 2021 is the largest single year in the fit (2,266 of
    20,140 rows). METHODOLOGY §3 says to flag or down-weight 2021; neither the fit nor T does.
  - Precedent: the GSS outcome metrics already calibrate to 2018–2024
    (`outcomes.CALIBRATION_YEARS`, METHODOLOGY §5a), so happiness and the other GSS outcomes are
    currently calibrated to different periods.
  - Pooling: equal weight per year (MR52, option (c)) gives T = 31.91 instead of 31.03.

### 2.5 Keep debug runs out of `data/national`
- [ ] In `run.py` and `outcomes.py`, default `--out-dir` to `data/national` only when `--states`
      is `all`; otherwise default to `data/states_<fips>` (e.g. `data/states_17`). An explicit
      `--out-dir` still wins. Update the module docstrings and the CLAUDE.md command list.
      (`atus_outcomes.py` has no `--states`.)

## Tests for the acceptance criteria

The tests are in `tests/` and were written before the fixes. Install with `poetry install --with dev`
and run `pytest`. On the 2026-10-18 code in the local Python 3.10 environment, 29 of 35 failed,
each for the bug it targets. They were checked against a throwaway prototype of the Phase 1–2
fixes, where 33 passed and the two `places_cache` tests skipped; those two have not been seen to
pass yet and need a refetch first (Phase 3). Upstream's own tests (`test_estimate.py`,
`test_publish.py`) must keep passing.

Re-checked 2026-11-26 on `upstream/main` (a8c68ee) in the pinned stack (Python 3.12.7, `poetry
install --with viz,dev`): 41 tests, 29 failed and 12 passed, none skipped. The 12 passes are
upstream's 6 plus 6 of the 35 new tests. Those 6 guard behaviour the current code already gets
right, so they pass before the fixes and must keep passing after them:
`test_mc_draw_spread_matches_fitted_covariance`, `test_gss_separated_is_not_married`,
`test_m4_fit_sample_excludes_missing_happy`, `test_fit_sample_has_no_missing_weights`,
`test_seed_respects_weights` and `test_calibration_target_respects_weights`. The 29 failures are
the same ones seen in Python 3.10. The `gss` and `places_cache` tests run rather than skip,
because the GSS file and PLACES cache are present locally; the `places_cache` tests fail until
`places.py` requests `totalpop18plus` and the cache is refetched.

Most tests run on a small synthetic GSS frame (`tests/conftest.py`: 4 years × 3 strata × 2 PSUs,
varying weights, disjoint mental-health/smoking years). Tests marked `gss` need
`data/gss_cumulative.dta`; tests marked `places_cache` need `data/places_cache/`. Both skip when the
file is missing.

| Criterion | File | How it is checked |
|---|---|---|
| Same weights in fit, seed, conditional shares, target | `test_weights.py` | Doubling a respondent's weight gives the same result as listing them twice, for `fit_models`, the grafts, `build_seed`, `cond` and `gss_national`. A missing weight raises `ValueError` in each. |
| Cluster-robust covariance, used by the MC draws | `test_design_variance.py` | `cluster_id` separates year × stratum × PSU; a fit row without one raises. Fits report `cov_type == "cluster"` with the right number of clusters; the covariance matches a hand-computed sandwich; graft `bse` match a reference weighted cluster fit; the spread of the MC draws per cell equals x'Σx plus the graft variances. |
| No missing HAPPY in any fit | `test_missing_outcome.py` | Graft coefficients and SEs are identical with and without respondents whose HAPPY is missing. |
| Married aligned; `adult_pop` is 18+ | `test_margins.py` | ACS married share subtracts separated; GSS separated and missing MARITAL are not "married"; PLACES `adult_pop` uses `totalpop18plus`, KY/PA use ACS; the national total is 240–280M. |
| Offsets per geography | `test_spec.py` | Tract then ZCTA runs keep both offsets; re-running one replaces only its own. |
| Weighted prediction mean equals weighted actual (§1.6) | `test_real_gss.py` | On the real file, the weighted mean prediction equals the weighted outcome mean exactly. |

New interfaces the tests assume:
- `gss.cluster_id(df) -> pd.Series`: one id per (year, vstrat, vpsu); NaN if any part is missing.
- `places._acs_adult_pop(geoids) -> {geoid: float}`: 18+ population from ACS B01001, used for the
  KY/PA rows backfilled from the 2023 PLACES release.

Not covered by the unit tests: "convergent validity is no worse than baseline". That compares
pipeline output against `data/baseline/`, so it is checked by `diagnostics/check_outputs.py`
(Phase 0) in Phase 3. The §2.3 ATUS-note fix and §2.5 have no tests yet; add them with the
fixes.

## Phase 3 — Rerun, compare, document

- [ ] `pytest` passes, including upstream's tests, the `gss` tests and, after refetching PLACES,
      the `places_cache` tests.
- [ ] IL debug run (`--states 17 --out-dir data/il_debug/final --checkpoint-dir
      data/il_debug/final/ckpt`); compare against the Phase 0 IL baseline: coefficient table,
      offset, distribution of tract changes (`diagnostics.compare_outputs`, plus p5–p95 absolute
      shift), CI widths.
- [ ] Break down where δ comes from. Run the steps on the IL debug path for speed, each into its
      own `--out-dir` and `--checkpoint-dir` (`data/il_debug/<step>`), and label the table as
      Illinois: the IL offset is T minus Illinois's population-weighted mean, so it also contains
      how Illinois differs from the nation. Repeat the final cumulative row on a national run. Starting from the Phase 0
      baseline, apply one change at a time and record the offset after each step:
      0. T computed on the fit sample instead of all 1972–2024 respondents (1.5; diagnostic
         only); expected about 1.2 points;
      1. weighted fit (Phase 1); expected about 0.46 points;
      2. married aligned to "married, not separated" (2.1);
      3. 18+ population for `adult_pop` (2.2);
      4. M4 instead of M5 (isolates the PLACES health margins and the conditional-independence
         extension);
      5. a 2018–2024 target T instead of 1972–2024 (2.4; diagnostic only, not adopted);
      6. equal weight per year, option (c), in fit, seed and T (1.2, MR52; diagnostic only).
      Also run each change alone against the baseline, because the steps interact and the
      attribution depends on order. Next to the table, report the national margin consistency
      check (2.1) before and after 2.1: a predictor whose GSS share differs from its national
      ACS/PLACES margin moves δ, which points to the margins as the source of what the steps
      above leave unexplained. §1.6 leaves about 2.7 points of tract δ unexplained; this table
      attributes it. Report the table in the PR description.
- [ ] National tract and ZCTA runs (with `--checkpoint-dir`); compare offsets, the national
      median, and the CI-width distribution against Phase 0 (`diagnostics.compare_outputs`).
- [ ] Run `diagnostics/check_outputs.py` on the national outputs: convergent validity against
      PLACES depression must not get worse than baseline. Report the offsets (δ) from the
      checkpoints.
- [ ] Record the production fit's pseudo-R² before and after weighting (1.3). Re-running
      `diagnostics.step0_variance_ceiling` is not needed: it fits its own, already weighted, M0
      model, so its result can't change.
- [ ] Regenerate `docs/national_trend.png` and `docs/happiness_map.png` with
      `diagnostics.make_visuals`; both depend on the production fit or outputs. (PR #2 changes
      the trend chart's wording; rebase on it if it has merged.)
      `docs/temporal_overfit.png` (`diagnostics.temporal_check`) and
      `docs/panel_chicago_change.png` (`diagnostics.build_panel`) come from `temporal.py`, which
      has its own unweighted fits, so they don't change in this pass.
- [ ] Update METHODOLOGY:
      - §3 (temporal dimension) describes year random effects, `marital×era`/`income×era`
        interactions and a tract × year panel, none of which exists. Rewrite it to describe what
        is built: one pooled cross-sectional fit with no year terms, the `temporal.py` period
        overlay that overfits and so isn't used (METHODOLOGY_TODO items 10 and 12), and
        `build_panel` as a diagnostic only. State that 2021 is not flagged or down-weighted
        (§2.4).
      - §4 step 1: the fit is now weighted by `wtssps` (not `WTSSALL`) with cluster-robust
        covariance; step 5: CIs cover coefficient uncertainty only, margin uncertainty is
        Phase 4.
      - Penlight section: the published table is `geoid, happiness_index, happiness_index_lo,
        happiness_index_hi, pct_very_happy, pct_very_happy_lo, pct_very_happy_hi, adult_pop`;
        there are no `year` or `se` columns.
      - Note the B12001 15+ universe (2.1).
- [ ] Update the `CI_NOTE`/caveat text in `publish.py` (CIs now design-based) and report §10.
- [ ] Check whether `outcomes.py` and `atus_outcomes.py` fits have the same unweighted pattern;
      record findings, together with the `fillna(1.0)` copies (1.5), the outcomes/ATUS offset
      overwrite (2.3) and `temporal.py`'s unweighted fits, but fix them in a separate change.

## Phase 4 — Then: PLACES and ACS uncertainty (separate plan)

Only after Phases 1–3 are merged:
- Pull PLACES `low_confidence_limit` / `high_confidence_limit` (`places.py` `$select`).
- Pull ACS MOEs (the `M`-suffix variables) alongside the estimates.
- Implement the joint Monte Carlo (report Algorithm 2) or the first-order approximation
  (Proposition 1), using the new design-based coefficient covariance.

## Acceptance criteria

- The fit, seed, conditional shares and calibration target all use the same weights and year
  normalisation. (Their samples differ; see 1.5.)
- Coefficient covariance is cluster-robust by year × stratum × PSU, and the MC draws use it.
- No respondent with missing HAPPY enters any fit.
- ACS and GSS "married" mean the same thing; `adult_pop` is 18+.
- The spec records the offset for each geography.
- Debug runs with `--states` no longer write to `data/national` by default.
- Convergent validity against PLACES depression is no worse than baseline
  (`diagnostics/check_outputs.py`).
- A short before/after summary (offsets, δ breakdown, coefficient table, pseudo-R², CI widths,
  tract shifts) is added to the PR description.
