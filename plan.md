# Plan: fix GSS weighting and point-estimate inconsistencies before uncertainty work

## Why this comes first

The PLACES/ACS uncertainty work (report §9.2–9.3) propagates margin error through the cell
predictions `p` and the sensitivity vector `b = M⁻¹AᵀWp`. Both depend on the fitted coefficients,
and the joint-vs-coefficient-only comparison depends on the coefficient covariance. Today the fit is
unweighted and uses model-based (iid) standard errors, while the seed and calibration target are
design-weighted. Fixing this changes the point estimates (e.g. unemployed −.32 → −.44,
lives_alone −.02 → −.08, intercept −1.38 → −1.26) and widens coefficient SEs by about 1.18–1.28×.
Any uncertainty numbers computed before the fix would have to be redone.

## Status

Phases 0–3 are done and in PR #3 (HarryBrisson/microhappiness#3, opened 2026-12-08). The
remaining work, and the order it will be done in, is in "After PR #3" below, before Phase 4.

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
- [x] Add `vstrat` and `vpsu` to `GSS_COLUMNS` (`gss.py:20`).
- [x] Build a cluster id `year × vstrat × vpsu`. Stratum codes are year-specific: no `vstrat` code
  appears in more than one year. Most years have 2 PSUs per stratum (2018: 78 strata,
  156 clusters; 2022: 66/132; 2024: 67/134). 2021 is different: 9 strata with 177–705
  distinct `vpsu` codes each, i.e. 3,563 clusters for its 4,032 respondents, so 2021 is close
  to unclustered and contributes almost iid variance. The fit sample is 1985–2024, so the
  1972–74 years with no design codes do not enter the fit; still fail loudly if any fit row
  lacks a cluster id.
- Clustering on PSU alone ignores the strata. GSS's own design-based estimates use both
  (MR137: "All analyses adjusted for strata and clustering"; its example code is
  `svyset [pweight=wtssps], strata(vstrat) psu(vpsu) singleunit(scaled)`). MR137 also confirms
  that strata and clustering are not used for 1972–74, which were quota samples. This pass
  uses cluster-only SEs, since statsmodels has no stratified (Taylor-linearized) variance.
  Measured 2026-11-26 with R `survey` (`diagnostics/survey_reference.py`): the stratified SEs
  barely differ. Our SEs are 0.93–1.06× the stratified ones (median about 1.00) across the M4
  fit and both grafts, so ignoring the strata is roughly neutral here, not conservative as
  first assumed; a few coefficients come out up to 7% narrower.
  Source: https://gss.norc.org/Documents/reports/methodological-reports/GSS%20MR137%20Poststratification%20Weights.pdf

### 1.2 How weights are pooled across years
- Use `wtssps` (already used by the seed `estimate.py:40–41` and target `calibrate.py:18`).
- Year normalization. Raw `wtssps` pooled across years makes each year's influence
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
- [x] `fit_models` (`estimate.py:22–31`): replace `smf.logit(...)` with
  `smf.glm(..., family=Binomial(), var_weights=w)` and
  `.fit(cov_type="cluster", cov_kwds={"groups": cluster_id})`; replace the OLS with
  `smf.wls(..., weights=w)` fit with the same cluster covariance.
- [x] Normalize weights to mean 1 within the fit sample so likelihood-based diagnostics stay
  interpretable.
- Note (checked 2026-11-15, statsmodels 0.15.0): statsmodels warns "cov_type not fully supported
  with var_weights". The warning is a blanket one; the cluster covariance it returns equals the
  hand-computed weighted CRV1 sandwich. `tests/test_design_variance.py` keeps checking this, and
  pyproject silences the warning in tests. Confirmed on the pinned statsmodels 0.14.6 (2026-11-26):
  the warning appears and the test passes; `estimate._fit_weighted` silences it at the call.
- [x] Check every consumer of the fitted objects still works with GLM/WLS results:
  `_design.seed_design` (its `check_design` rebuilds the fit-time design from the model's
  frame, so confirm it still matches for weighted GLM/WLS fits), `predict_cells`, and
  `_draw_predictions` (`estimate.py:134–135` draw from `cov_params()`, which will now be
  cluster-robust; no change needed beyond confirming that).
- [x] Confirm the reported `n_fit` still computes. Record the production fit's McFadden
  pseudo-R² before (unweighted) and after (weighted) in the before/after table. The 0.02
  variance-ceiling gate is not affected: `step0_variance_ceiling` fits its own M0 ceiling
  model and already weights it (`freq_weights=wtssps`).

### 1.4 Graft fits (`fit_models_m5`, `estimate.py:102–119`)
- [x] Apply the same weighting and cluster covariance to the mental-health and smoker grafts, so
  `bse` used for the graft draws is design-based.
- [x] Fix the missing-outcome bug: `very_happy = (happy == 3).astype(int)` turns missing HAPPY into
  0, and the later `dropna(subset=["very_happy", ...])` cannot catch it (5 respondents in the
  mental fit, 28 in the smoker fit). Drop on `happy` instead.
- [x] Weight the conditional shares `cond[extra]` (`estimate.py:117–118`), currently unweighted
  means, so the M5 seed extension matches the weighted base seed.

### 1.5 Calibration target consistency
- [x] Make `calibrate.gss_national` use the same weights and year normalization as the fit.
- [x] Replace `fillna(1.0)` with an explicit check in both `calibrate.py:18` (target) and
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

**Phase 1 done 2026-11-26** (IL debug run in `data/il_debug/phase1/`, compared with
`data/baseline/il/`). `pytest`: 39 passed; the 10 failures are the §2.1–2.3 tests.
- Correctness checks added beyond the acceptance tests (the original tests show the fixes are
  wired in, not that the variance is right):
  - `tests/test_survey_reference.py` + `diagnostics/survey_reference.py`: R `survey` 4.4-2
    (svyglm, same clusters and weights) on the real file gives the same coefficients (within
    1e-7) and the same SEs after the CRV1 factor √((n−1)/(n−k)) (ratio 0.99997–1.000006), for
    M4 and both grafts. Skips without Rscript + `survey`.
  - `tests/test_coverage.py` (marked `slow`, ~36 s): 300 two-stage samples from a clustered
    synthetic population with informative selection. `fit_models`' 90% intervals cover the
    census coefficients 0.887 (logit) / 0.886 (OLS) of the time; weighted non-clustered
    robust SEs cover 0.841 / 0.831; the old unweighted iid fits 0.773 / 0.750.
  - `tests/test_real_gss.py::test_cluster_counts_match_the_gss_design`: `cluster_id` reproduces
    the per-year strata and cluster counts in §1.1.
- Implementation: `gss.cluster_id`; `estimate.survey_weights` (raises on a missing or
  non-positive weight) used by the fits, grafts, seed, conditional shares and target;
  `estimate._fit_weighted` (binomial GLM + WLS, weights normalized to mean 1, cluster covariance).
  `checkpoints.coefficients` reports the GLM's McFadden pseudo-R². Upstream's `test_estimate.py`
  fixture gained `year`/`vstrat`/`vpsu` columns, since the fits now require a cluster id.
- Coefficients match the expected values: intercept −1.381 → −1.256, unemployed −0.319 → −0.442,
  lives_alone −0.023 → −0.079. Logit SEs grew 1.18–1.29×; OLS SEs 1.20–1.40× (unemployed
  1.40×, intercept 1.32×).
- Pseudo-R² (McFadden) 0.0573 → 0.0525; OLS R² 0.1066 → 0.1011 (weighted R²).
- The weighted mean prediction equals the weighted actual on the real file
  (`test_real_gss.py`).
- IL offset δ: pct_very_happy 4.060 → 3.738 (−0.32), happiness_index 2.807 → 2.001 (−0.81).
  The national tract δ is measured in Phase 3.
- IL median 90% CI width, pct_very_happy: 1.70 → 2.11 (+24%); happiness_index 1.45 → 1.82.
- IL tract shifts are small: median absolute 0.15 points, p95 0.41, r = 0.9996 with baseline.
  The largest movers are student tracts (Champaign, Bloomington-Normal).
- IL convergent validity weakened slightly: r(happiness_index, depression) −0.220 → −0.212,
  r(pct_very_happy, depression) −0.225 → −0.222. Within the criterion's 0.03 tolerance;
  consistent with the smaller mental_health graft (below). Rechecked nationally in Phase 3.
- Graft changes: mental_health OLS −15.9 → −12.2; smoker OLS −4.5 → −4.9; graft SEs grew
  1.1–1.4×. P(extra | health) moved by less than 0.007.
- Found: the smoker graft is fit on 1987 alone (n = 1,632), while P(smoker | health) uses
  1977–1994. Not changed here.
- Found: the mental_health graft sample is entirely employed respondents (all 3,177). GSS asks
  `mntlhlth` in the Quality of Working Life module, which goes only to people who work, so the
  graft coefficient is estimated on workers and applied to every seed cell, and the graft model
  has no employment terms. Pre-existing; not changed here. Both findings are open decisions in
  §2.6 and a METHODOLOGY item in Phase 3.

## Phase 2 — Other point-estimate fixes

### 2.1 Align "married" between GSS and ACS
- [x] ACS B12001 "Now married" (`_004E`, `_013E`) includes separated, while the GSS recode puts
  separated (MARITAL = 4) in `prev_married`. Subtract the separated lines (male `_007E`, female
  `_016E`; verify against the Census API variable labels first) so both sides mean "married,
  not separated". The change goes in `acs.MARRIED` (`acs.py:22`, pulled via `_VARS`) and
  `_margins_from_frame` (`acs.py:109`); both the keyed API path and the summary-file path use
  them, so one edit covers both.
- [x] Update the comment at `gss.py:101` to state the alignment explicitly.
- [x] Fix `bin_gss` turning missing MARITAL into "not married": `(marital == "married")` is False
  for NaN. The file has 66 respondents with missing MARITAL; 13 of them are in the fit sample
  as unmarried. Keep them missing so `dropna` excludes them (found while writing the tests).
- [x] B12001's universe is 15+ while GSS is 18+. First planned as a METHODOLOGY note; fixed
  exactly instead (2026-12-01): `acs.MARRIED_15_17` (B12002_020/051/113/144E, married not
  separated, 15–17, each sex) comes off the numerator and `acs.POP_15_17` (B01001_006/030E)
  off the denominator. B01001's 15–17 counts equal the sum of B12002's 15–17 cells (US 2022:
  6,577,849 male, 6,259,635 female), and the codes are the same in the 2015–2023 metadata.
  Six variables added to `_VARS` (36, under the API's 50). Test in `test_margins.py`.
- [x] Employment (B23025) is 16+ and has no exact 18+ cut: B23001 and B23027 start with a 16–19
  band, and no ACS employment table splits at 18. Documented in METHODOLOGY §4a as a known
  limitation; an approximate cut was rejected (about a point, not clearly closer to GSS).
- WTSSPS is itself raked to "Currently married / Not currently married" (MR137), using CPS ASEC
  and ACS controls (2021–22: the 2019 5-year ACS PUMS). MR137 does not say whether separated
  counts as currently married. Weighted GSS shares, from the local file: 2022 married 50.2%,
  separated 2.4%; 2024 married 51.1%, separated 2.4%.
- [x] Confirm the control definition. PUMS `MAR` codes separated (4) apart from married (1), so
  the control most likely excludes separated, which matches the GSS recode. Check the ACS
  2019 5-year 18+ share with `MAR == 1` against the weighted GSS 2021–22 married share
  (about 50%). If they match, record that the GSS side already means "married, not
  separated" by construction.
- [x] Add a national margin consistency check (`diagnostics/`): for each predictor (married,
  employment, home_owner, lives_alone, income4, health), compare the weighted GSS share for
  recent years with the population-weighted national ACS/PLACES margin. For married this
  measured the 15+ vs 18+ universe gap (fixed above). Large gaps on any predictor
  feed δ, so run it before and after 2.1 and include it in the Phase 3 δ breakdown.

### 2.2 Use adult population, not total population
- [x] `places.py:55` stores PLACES `totalpopulation` (all ages) as `adult_pop`. The published tract
  CSV's `adult_pop` sums to 327.7M (report §10); the current PLACES cache sums to 331.0M for
  tracts and 313.9M for ZCTAs. The US 18+ population is about 260M. The `places.py` docstring
  (line 15) wrongly says `totalpopulation` is the adult population; fix it.
- [x] Both 2025 releases (tract `cwsq-ngmh`, ZCTA `qnzd-25i4`) have a `totalpop18plus` field
  (checked 2026-11-15). Add it to the `$select` (`places.py:49`) and use it for `adult_pop`.
- [x] The 2023 tract release (`em5e-5hvn`) used for the KY/PA backfill has no `totalpop18plus`.
  For those rows, take 18+ population from ACS B01001 (sum of the 18+ age lines) per tract.
- [x] Delete the `data/places_cache/` files so the new field is fetched.
- [x] This changes the population weights in the national calibration and any aggregation, so it
  shifts δ.

### 2.3 Fix how the spec records each run
- [x] `publish.write_spec` overwrites `spec["calibration"]` on every run, so the tract offset
  (4.335) is replaced by the ZCTA run's (4.375). Store offsets keyed by geography:
  `{"tract": {...}, "zcta": {...}}`. Re-running one geography replaces only its own offsets.
- [x] `publish.write_outcomes_spec` (`spec["outcomes"]["calibration"]`) and
  `publish.write_atus_spec` (`spec["atus_outcomes"]["calibration"]`) have the same overwrite.
  Record them; fix them with the outcomes work (Phase 3, last item).
- The happiness metrics listing every layer in the spec is fixed upstream (a8c68ee, with
  `tests/test_publish.py`).
- [x] `write_atus_spec` reuses the GSS `CI_NOTE` (`publish.py:225`), which says the interval comes
  from "the fitted GSS coefficients"; the ATUS model is fit on ATUS. Give ATUS its own note.
- [x] The per-geography offsets change the spec format: top-level `calibration.offsets` was
  `{metric: offset}` and is now `{geography: {metric: offset}}`. Document it where readers of
  the spec will look (METHODOLOGY, "Integration with Penlight"). The outcomes and ATUS
  `calibration.offsets` stay flat until their fix.

### 2.4 Open decision — deferred to a follow-up PR (decided 2026-12-01)
Not changed in this branch: the target stays the pooled 1972–2024 rate. METHODOLOGY §3 states
this and points here. The inputs below and the Phase 3 δ breakdown (D1, D3, D4) carry over to
the follow-up.
- The target T pools all GSS years 1972–2024 (`calibrate.gss_national`, called at `run.py:89`), while the ACS margins are 2022 and the
  fit uses 1985–2024. Consider a recent-years target. Flag for discussion; do not change in this
  pass. Inputs for the decision:
  - Levels (weighted % very happy): 1972–2024 31.03; 1985–2024 30.12; 2018–2024 23.98; 2018–2024
    without 2021 and 2024 27.45. By year: 2018 31.50, 2021 19.37, 2022 24.75, 2024 23.40. A
    2018–2024 target would lower T by about 7 points.
  - Mode break (corrected 2026-12-08; earlier text here called 2021 and 2024 the web-mode
    waves): only 2021 was mostly web. 2022 and 2024 used one randomized mixed-mode design
    (NORC MR140, Tables 1a–1b: 2022 46% web / 44% face-to-face / 6% phone; 2024 53% / 35% /
    8%). The code still treats 2024 like 2021: `temporal.WEB_WAVES = (2021, 2024)` and
    `diagnostics/make_visuals.MODE_BREAK` (whose chart annotation PR #2 rewrites). Fix with the
    follow-up.
  - Weight: under raw weighting (1.2), 2021 is the largest single year in the fit (2,266 of
    20,140 rows). METHODOLOGY §3 says to flag or down-weight 2021; neither the fit nor T does.
  - Precedent: the GSS outcome metrics already calibrate to 2018–2024
    (`outcomes.CALIBRATION_YEARS`, METHODOLOGY §5a), so happiness and the other GSS outcomes are
    currently calibrated to different periods.
  - Pooling: equal weight per year (MR52, option (c)) gives T = 31.91 instead of 31.03.
  - Phase 3 δ breakdown (IL): a 2018–2024 T makes δ −3.60 / −5.14 (pct / index) instead of
    3.45 / 1.77: published levels would drop about 7 points. T on the fit sample (1985–2024
    complete cases) instead of all 1972–2024 respondents lowers δ pct by 1.19 (index +0.14).
    (After centering, §2.6: D3 −7.17 / −8.18 against production −0.12 / −1.27.)
- **Evidence on the post-2018 drop** (literature review, 2026-12-08; sources below). Levels from
  the local file (weighted % very happy): 2018 31.50; 2021 19.37; 2022 24.75; 2024 23.40; 2022 +
  2024 pooled 24.10; 2018 + 2022 + 2024 26.0; 2018–2024 23.98; 1972–2024 31.03.
  - **No mode-adjusted HAPPY series exists.** NORC designed 2022/2024 to estimate mode effects
    and promised harmonized 1972–2024 trends and mode-specific weights; neither is released, and
    the 2024 codebook says the current weights "do not support single-mode analyses". NORC's
    guidance is a caveat (changes "may be due to actual change … and/or … methodological
    changes"), not an adjustment.
  - **NORC's 2022 Mode Sensitivity Note puts HAPPY in "less likely to be mode sensitive"** (with
    HEALTH, LIFE, SATFIN, SOCFREND, FEAR). A weak test: one year, demographics-only adjustment,
    Bonferroni threshold. Religion items (ATTEND, PRAY) were flagged for further investigation,
    which matters for the outcomes' 2018–2024 window.
  - **2022 and 2024 are comparable with each other**: MR140's randomized FTF-first vs web-first
    sequences gave equivalent estimates once nonresponse follow-up was included (fewer than 5% of
    differences significant). Nothing bridges them to the face-to-face years before 2020.
  - **2021 is an outlier on design**: about 88% web, AAPOR RR3 17.4% (about 60% in 2018; about 50%
    in 2022, 44.6% in 2024), fielded December 2020 – May 2021.
  - **Bias could go either way.** Web usually lowers reported well-being (Piccitto, Liefbroer and
    Emery 2022; Dolan and Kavetsos 2016), though Pew found no web-vs-phone gap on its general
    happiness item (Keeter 2015). But push-to-web nonresponders in the 2016–2020 GSS panel were
    less happy (Schnabel, Bock and Hout 2024), which biases web waves up. Net sign in 2021 unknown.
  - **Surveys without the GSS mode change show a smaller decline and no 2021 trough**: Gallup
    "thriving" about 56% (2016) → 48–49% (2024–25), with a 2021 record high; the World Happiness
    Report US ladder 6.94 (2017–19) → 6.72 (2022–24), about 0.1 SD; Gallup "very satisfied with
    personal life" 65% (2020 record) → 44% (2025).
  - **Within-year mode gap (local file, rough)**: face-to-face respondents report about 26% very
    happy in 2022 and 2024, web 24% and 22%. People chose their mode and the weights don't support
    single-mode estimates, so read this only as a sign of 2–4 points of mode sensitivity. (Mode
    codes inferred from the mode shares: 1 face-to-face, 4 web.)
  - **Unknown**: the face-to-face-equivalent level in 2022/2024, and how much of the gap to 2018
    is real.
- **Options in light of the evidence** (for the follow-up; not decided):
  - Keep 1972–2024 (31.0): assumes no post-2020 decline, which outside surveys contradict;
    defensible only if labeled as a long-run average.
  - 2018–2024 (24.0): mixes three designs including the 2021 outlier; its value is close to 2022 +
    2024 by coincidence.
  - 2022 + 2024 pooled (24.1): one design, comparable response rates, the two years agree, the
    decline matches outside evidence in direction. The review's recommendation, with 2018 (31.5)
    as an upper sensitivity bound and NORC's caveat in the spec. Lowers published levels about 7
    points; rankings unchanged.
  - Whichever is chosen, revisit the outcomes' 2018–2024 window (which includes 2021) and
    `temporal.WEB_WAVES` / `MODE_BREAK`.
- Sources:
  - NORC, 2021 GSS Cross-section Methodological Primer (2021).
    https://gss.norc.org/content/dam/gss/get-documentation/pdf/other/2021%20XSEC%20Methodological%20Primer.pdf
  - NORC, 2022 GSS Mode Sensitivity Note, Release 1 (2023).
    https://gss.norc.org/content/dam/gss/get-documentation/pdf/other/2022%20GSS%20Mode%20Sensitivity%20Note%20v1.pdf
  - NORC, GSS 2022 "What's New" FAQ.
    https://gss.norc.org/content/dam/gss/get-documentation/pdf/other/GSS%202022%20-%20What's%20New.pdf
  - Davern et al., GSS 2024 Codebook, Release 3 (2026).
    https://gss.norc.org/content/dam/gss/get-documentation/pdf/codebook/GSS%202024%20Codebook%20R3.pdf
  - Wells, Christian, Bautista, Lafia and Davern, GSS Methodological Report 140 (2024, updated
    2026).
    https://gss.norc.org/content/dam/gss/get-documentation/pdf/reports/methodological-reports/GSS%20MR140%20Sequential%20Data%20Collection%20Designs.pdf
  - Tanenbaum, Geistwhite and Wells, A Nonresponse Bias Analysis of the 2021 GSS, JSM 2023.
    https://www.norc.org/content/dam/norc-org/pdf2023/jsm-2023-gss-nonresponse-bias-analysis-final-clean.pdf
  - Schnabel, Bock and Hout, Sociology of Religion (2024), doi:10.1093/socrel/srad061.
  - Keeter, Pew Research Center, "From Telephone to the Web" (2015).
    https://www.pewresearch.org/methods/2015/05/13/from-telephone-to-the-web-the-challenge-of-mode-of-interview-effects-in-public-opinion-polls/
  - Piccitto, Liefbroer and Emery, Journal of Happiness Studies (2022),
    doi:10.1007/s10902-022-00553-y.
  - Dolan and Kavetsos, Journal of Happiness Studies 17(3) (2016).
    https://researchonline.lse.ac.uk/id/eprint/66915
  - Gallup: https://news.gallup.com/poll/655493/new-low-satisfied-personal-life.aspx and
    https://news.gallup.com/poll/658778/americans-life-ratings-slump-five-year-low.aspx
  - World Happiness Report 2026, Figure 2.1 data.
    https://files.worldhappiness.report/WHR26_Data_Figure_2.1.xlsx

### 2.5 Keep debug runs out of `data/national`
- [x] In `run.py` and `outcomes.py`, default `--out-dir` to `data/national` only when `--states`
  is `all`; otherwise default to `data/states_<fips>` (e.g. `data/states_17`). An explicit
  `--out-dir` still wins. Update the module docstrings and the CLAUDE.md command list.
  (`atus_outcomes.py` has no `--states`.)

### 2.6 The M5 graft samples — decided 2026-12-01: center the grafts (option (e))
Found in Phase 1 (2026-11-26); both predate this branch. Phase 3 step 4 (M4 instead of M5)
measured how much M5 moves the estimates, which sets how much either issue can matter.

**Decision and what was done (2026-12-01).** Option (e), centering, in this branch; the two sample
problems below are kept and documented (option (a) for both).
- [x] `estimate.build_seed_m5` and `_draw_predictions` use coef × (extra − P(extra | health))
  (`estimate._graft_deviation`); `_draw_predictions` takes `cond`. Tests:
  `tests/test_m5_centring.py` (M5 sub-cells average back to M4; draws centered like the point
  estimate; seed weights carry the same P(extra | health)) and the draw-spread test in
  `test_design_variance.py` (graft variance × the squared centered regressor).
- [x] `diagnostics/delta_breakdown.py`: production is centered; "raw" re-implements the old grafts.
- [x] IL run (`data/il_debug/centered/`), compared with `data/il_debug/phase2_final/`: δ 3.454 /
  1.765 → −0.117 / −1.273, as the breakdown predicted; published values move p5–p95 −0.44 to
  +0.30 (pct), −0.21 to +0.36 (index), max 1.0 (Spearman 0.9997); rake converges everywhere;
  r(index, depression) −0.207.
- [x] CI widths: median pct_very_happy 2.13 → 3.09, index 1.80 → 1.88 (p95 2.65 → 2.34). Cause: the
  intervals are mostly uncertainty in the common level, because calibration shifts the bounds
  but is not redone per draw; centering multiplies the uncertain 1987 smoking coefficient by
  the gap between its 34–39% smoking share and today's PLACES 12%. With per-draw calibration
  (IL check, 400 draws) widths are 0.89 / 0.58 centered and 0.78 / 0.60 raw. Decided (option 1):
  keep centering, document the wider intervals, fix the CI method in Phase 4.
- [x] Documented: METHODOLOGY §1a (the mental-health item is asked of employed respondents only),
  §2 "How M5 is built" (grafts, conditional independence, centering, both sample limitations,
  how much M5 matters), §4 step 5 (what the intervals cover). Spec: `publish.CAVEAT` names
  the M5 graft samples; the happiness spec uses its own `HAPPINESS_CI_NOTE` (design-based fit;
  most width is level uncertainty; neither a lower nor an upper bound). Test in `test_spec.py`.

**Mental health is learned from workers only.**
- GSS asks `mntlhlth` in the Quality of Working Life module, which goes only to people who work.
  The graft sample is all employed (3,177 of 3,177; 2002–2022), so the graft model has no
  employment terms. The sample behind P(mental_health | health) is 97% employed (8,810 of 9,096).
- The graft is applied to every seed cell, and 34% of seed weight is non-employed (nilf 30.4%,
  unemployed 3.9%). So the model assumes mental distress lowers happiness by the same amount for
  retirees and the unemployed as for workers, and that their mental-distress share given health
  matches workers'.
- What raking does fix: each area's mental-distress share is raked to PLACES MHLTH, which covers
  all adults. What stays from workers: the effect size, and how distress is spread across seed
  cells within a health level.
- Options: (a) keep, and state the assumption in METHODOLOGY; (b) apply the graft only to
  employed cells (non-employed cells then get no mental-health effect, which understates it if
  the effect is real for them); (c) look for a GSS mental-health item asked of all respondents and
  refit on it (not yet checked whether one exists); (d) drop the mental-health margin (M4 plus
  smoking, or M4).

**Smoking is learned from 1987 alone.**
- GSS asked `smoke` in 1977–1994, but the graft needs every M4 predictor: 1977–84 have no
  home ownership, 1978/1983/1986 have no health, and in 1988–94 home ownership and health were
  each asked of about half the sample on split ballots, with no respondent getting both. Only
  1987 has complete cases (n = 1,632).
- P(smoker | health) uses every 1977–1994 respondent with health and smoke (8,975), so the
  graft coefficient and the conditional share come from different samples.
- The weighted graft: logit −0.247 (SE 0.171, not significant at 10%), OLS −4.95 (SE 2.17). The
  coefficient from 1987 is applied with 2022 PLACES smoking margins.
- Options: (a) keep, and state it in METHODOLOGY; (b) fit P(smoker | health) on 1987 too, so both
  parts use one sample; (c) refit the graft without home ownership to use 1977–1994 (a different
  conditioning set from M4); (d) drop the smoking margin (the comment above `M5_EXTRA` in
  `estimate.py` says "smoking ~+0.004 (a level marker)", without naming the measure).

**Evidence from the Phase 3 δ breakdown (IL, 2026-12-01; details there).**
- After calibration, M5 and M4 give nearly the same tract values: Pearson 0.996 (pct_very_happy)
  and 0.997 (index); 80% of tracts stay in the same decile and none moves two or more. The
  M5 − M4 shift has p5–p95 −0.6 to +0.55 (pct) and −1.1 to +0.75 (index), max 1.7 / 3.2 points,
  and tracks PLACES MHLTH (r −0.98) and CSMOKING (r −0.95). So the graft-sample problems above
  affect the map only through that small, mental-distress-driven shift.
- M5 also lowers the level by about 3 points before calibration, and that is most of δ: the graft
  terms are added on top of the M4 linear predictor, whose intercept already averages over
  mental distress and smoking, so their effect is counted twice. Unraked seed mean: M4 29.82 /
  59.00, M5 26.65 / 55.86 (pct / index); centering each graft term on P(extra | health) gives
  30.31 / 59.00. Calibration removes the level shift, so published levels are unaffected, but δ
  mostly measures this, not a data problem. Option (e): center the grafts.
- Option (e) measured on IL (`delta_breakdown` row D6, per-area values in
  `data/il_debug/delta_breakdown_areas/`; point estimates, before calibration, compared after
  removing each run's weighted mean):
  - Map: almost unchanged. Against production M5, Pearson and Spearman 0.9997–0.9998; 95% of
    tracts stay in the same decile, none moves two or more; shift p5–p95 −0.44 to +0.30 (pct)
    and −0.21 to +0.36 (index), max about 1 point. The index shift is exactly linear in the
    tract's fair/poor health share (r 1.00): centering removes the extra health penalty the
    double count added (−5.0 vs −2.6 index points for fair/poor vs good-health cells), so the
    index spread narrows (sd 4.19 → 4.03). The pct shift is smaller and mixed (logit scale).
  - δ: 3.45 / 1.77 → −0.12 / −1.27. Not zero because the PLACES margins differ from the GSS
    shares the grafts are centered on: given IL's health mix, the grafts expect 10.9% mental
    distress and 34.6% smokers, but IL PLACES is 15.9% and 12.4%. Index: −12.2 × 0.050
    + 4.95 × 0.222 = +0.49, exactly the centered-minus-M4 gap (60.14 vs 59.65). Most of it is
    smoking, i.e. the 1987 smoking share against today's.
  - Convergent validity unchanged: r(index, depression) −0.207 (production −0.204, M4 −0.150).
- Convergent validity is higher with M5 (r(index, depression) −0.204 vs −0.150 for M4), but that
  is partly by construction: M5 rakes to PLACES MHLTH, which is close to depression.

### 2.7 Living alone: a share of adults, not of households
Found by the §2.1 margin consistency check (2026-12-01).
- GSS `lives_alone` is HOMPOP == 1: the respondent is the only person in the household, so it is
  a share of adults. The ACS margin was B11001_008 / B11001_001, one-person households over all
  households: the same event, but a share of households. Each one-person household holds one
  adult and other households about 2.3, so the household share is about twice the adult share
  (national 28.3% vs 14.2%; IL tracts: median ratio 1.94, 10th–90th percentile 1.63–2.31). The
  fit is unaffected; the rake was aiming at the wrong target, and by a factor that varies by area.
- Options considered: (a) B11001_008 over the B01001 18+ population: the denominator includes
  group quarters (prisons, dorms, nursing homes), whose residents cannot live alone and are not
  in the GSS frame, so prison and college tracts would get shares near zero; it would need the
  group-quarters population (B26001) subtracted. (b) ACS B09021 (living arrangements of adults),
  universe "population 18 years and over in households", which matches the GSS household frame;
  its "lives alone" count equals B11001_008 in 99.5% of IL tracts (US 35.55M both). Chosen: (b).
- [x] `acs.LIVES_ALONE` = B09021_002E / B09021_001E replaces B11001 in `_VARS` and
  `_margins_from_frame`, so both ACS paths use it; the ACS cache key changed and all states
  were refetched.
- [x] B09021 starts with the 2015 5-year ACS (2010–2014 return 404). `acs.check_margin_year`
  raises for earlier years in `fetch_acs_margins` and `fetch_acs_margins_sf`, and `run.py`,
  `outcomes.py` and `atus_outcomes.py` call it right after parsing `--acs-year`, before the fit.
  Production runs use 2022, so only `diagnostics/build_panel.py` was affected: its default
  start year moves from 2013 to 2015 (2015 5-year still uses 2010 tracts, so the crosswalk
  applies).
- [x] Tests (`test_margins.py`): the ACS share is B09021 adults, with no B11001 left in `_VARS`;
  the GSS recode is HOMPOP == 1 with missing HOMPOP missing; years before 2015 fail before any
  fetch on both paths; 2015 is accepted.
- Known limitations, not fixed here: in tracts with a tiny household population the share can be
  0 or 1 (the Folsom prison tract 06067988300 has 24 household adults, all living alone). Such
  tracts also mix universes: lives_alone, tenure and income describe household residents, while
  ACS married and employment include group quarters. Both predate this change (B11001 gave the
  same 24/24); record them in METHODOLOGY in Phase 3.

**Phase 2 done 2026-12-01** (§2.1–2.3, §2.5, §2.7; §2.4 stays open; §2.6 was decided and done afterwards). `pytest`:
58 passed. Final IL debug run (all of Phase 2): `data/il_debug/phase2_final/`. IL debug run in `data/il_debug/phase2/` (Phases 1+2), compared with `data/il_debug/phase1/`.
- §2.1: `acs.SEPARATED` (B12001_007E/_016E, labels checked against the Census API: "Now married:
  Married, spouse absent: Separated") is subtracted from married in `_margins_from_frame`, so both
  ACS paths use it; the ACS cache key changed and all states were refetched. `bin_gss` keeps
  missing MARITAL missing (fit n 20,140 → 20,127).
- §2.1 control definition: inconclusive but not needed. ACS 2019 5-year 18+ (B12002) married,
  not separated, is 50.4% (52.5% with separated); GSS 2021–22 weighted MARITAL=1 is 50.1% (52.7%
  with separated). Separated is ~2% on both sides, so both definitions match; what matters is
  that GSS MARITAL=1 matches ACS "married, not separated".
- §2.1 margin consistency (`diagnostics/margin_consistency.py`; before:
  `data/baseline/margin_consistency_before_2_1.csv`, after: `data/il_debug/margin_consistency_after_2_1.csv`).
  National margin minus GSS recent (2018–24) share:
  - married: −0.6 points before, −2.5 after excluding separated: B12001's 15+ universe
    (15–17-year-olds are nearly all unmarried) lowered the ACS share, and including separated had
    happened to offset that. With the 15–17 cells removed: −0.2 (US 2022 18+ share 50.2%; 15+
    was 47.8%; `data/il_debug/margin_consistency_after_2_1_18plus.csv`).
  - lives_alone: +11.3 points (ACS 28.3% vs GSS 17.0%; fit sample 14.7%). B11001 is the share of
    households that are one person; GSS is the share of adults living alone. Fixed in §2.7: with
    B09021 the national margin is 14.2% (fit sample 14.7%, recent 17.0%; after:
    `data/il_debug/margin_consistency_after_2_7.csv`).
  - income4 top bracket +8.9, health (PLACES fair/poor) −6.3, unemployed −2.6; home_owner +0.3.
- §2.2: `places._pull` requests `totalpop18plus`; KY/PA backfill rows use `places._acs_adult_pop`
  (`acs.adult_population`: keyed API per state, or the keyless B01001 summary file). Backfill
  tracts ACS 2022 lacks (2010 tracts) are dropped: 469 of 4,302. The old cache is kept in
  `data/places_cache_baseline/`; the refetched prevalences are identical to it (CDC made no
  revisions), so only `adult_pop` and those 469 rows changed. National adult_pop: tract 331.0M →
  256.0M, ZCTA 313.9M → 244.5M.
- §2.3: offsets stored per geography (an old flat offsets dict is dropped); ATUS has its own CI
  note (`publish.ATUS_CI_NOTE`). Tests added in `test_spec.py`.
- §2.5: `publish.default_out_dir`; `--states` tract runs default to `data/states_<fips>`. Test in
  `test_spec.py`; CLAUDE.md updated.
- IL results (Phase 1 → Phases 1+2): δ pct_very_happy 3.738 → 3.928, happiness_index 2.001 →
  2.136; tract shifts small (median 0.13, p95 0.41 points; r = 0.999); IL adult_pop 12.8M →
  10.0M; median CI width unchanged (2.11). Convergent validity r(index, depression) −0.212 →
  −0.204; cumulative from baseline −0.220 → −0.204 (0.016, within the 0.03 tolerance).
- §2.7 IL run (`data/il_debug/phase2_7/`, compared with `data/il_debug/phase2/`): δ pct_very_happy
  3.928 → 3.769, happiness_index 2.136 → 1.988; tract shifts very small (median 0.03, p99 0.13,
  max 0.24 points; Spearman 0.9999); the rake converges in every IL tract (max margin error
  8e-9); median CI width 2.11 → 2.13; r(index, depression) −0.204 → −0.205. Smaller than
  expected: the lives_alone coefficient is small (logit −0.08), and the δ change is most of the
  effect.
- 18+ married IL run (`data/il_debug/phase2_final/`, compared with `phase2_7/`): δ pct_very_happy
  3.769 → 3.454, happiness_index 1.988 → 1.765; tract shifts median 0.10, p95 0.26, max 0.64
  points (Spearman 0.9995); rake converges everywhere (max margin error 7e-9); median CI width
  2.13; r(index, depression) −0.205 → −0.204. Cumulative from baseline: −0.220 → −0.204.
- METHODOLOGY §4a (new) lists each margin's universe: married and lives_alone now exact 18+,
  employment 16+ (no exact cut), tenure/income per household, and the group-quarters caveat.
- Not done here: national tract/ZCTA runs and the δ breakdown (Phase 3).

## Tests for the acceptance criteria

The tests are in `tests/` and were written before the fixes. Install with `poetry install --with dev`
and run `pytest`. On the 2026-10-18 code in the local Python 3.10 environment, 29 of 35 failed,
each for the bug it targets. They were checked against a throwaway prototype of the Phase 1–2
fixes, where 33 passed and the two `places_cache` tests skipped; those two have not been seen to
pass yet and need a refetch first (Phase 3). Upstream's own tests (`test_estimate.py`,
`test_publish.py`) must keep passing.

Re-checked 2026-11-26 on `upstream/main` (a8c68ee) in the pinned stack (Python 3.12.7, `poetry
install --with viz,dev`): 41 tests, 29 failed and 12 passed, none skipped. The 12 passes are
upstream's 6 plus 6 of the 35 new tests. Those 6 guard behavior the current code already gets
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
| Married aligned; `adult_pop` is 18+ | `test_margins.py` | ACS married share subtracts separated and is a share of adults 18+ (15–17 cells removed); GSS separated and missing MARITAL are not "married"; PLACES `adult_pop` uses `totalpop18plus`, KY/PA use ACS; the national total is 240–280M. |
| Living alone is a share of adults; margin years | `test_margins.py` | The ACS lives_alone margin is B09021 (adults 18+ in households) with no B11001 left; GSS lives_alone is HOMPOP == 1; ACS years before 2015 fail before any fetch. |
| M5 grafts centered (§2.6) | `test_m5_centring.py` | Each M4 cell's M5 sub-cells average back to its M4 prediction (index exactly, pct on the log-odds scale); the CI draws are centered like the point estimate. |
| Offsets per geography | `test_spec.py` | Tract then ZCTA runs keep both offsets; re-running one replaces only its own. |
| Weighted prediction mean equals weighted actual (§1.6) | `test_real_gss.py` | On the real file, the weighted mean prediction equals the weighted outcome mean exactly. |
| Cluster id matches the GSS design (§1.1) | `test_real_gss.py` | Per-year strata and cluster counts on the real file match §1.1; no design codes in 1972–74; no cluster spans years. |
| Variance matches an independent implementation (§1.3) | `test_survey_reference.py` | R `survey` svyglm with the same clusters and weights gives the same coefficients and, after the CRV1 factor, the same SEs, for M4 and both grafts. Skips without Rscript + `survey`. |
| Intervals reach nominal coverage (§1.3) | `test_coverage.py` | In repeated clustered, informatively weighted samples, `fit_models`' 90% intervals cover the true coefficients 85–95% of the time, and clearly more often than non-clustered or unweighted fits. Marked `slow`. |

New interfaces the tests assume:
- `gss.cluster_id(df) -> pd.Series`: one id per (year, vstrat, vpsu); NaN if any part is missing.
- `places._acs_adult_pop(geoids) -> {geoid: float}`: 18+ population from ACS B01001, used for the
  KY/PA rows backfilled from the 2023 PLACES release.

Not covered by the unit tests: the convergent-validity check (see the acceptance criteria). That compares
pipeline output against `data/baseline/`, so it is checked by `diagnostics/check_outputs.py`
(Phase 0) in Phase 3. The §2.3 ATUS-note fix and §2.5 have no tests yet; add them with the
fixes.

## Phase 3 — Rerun, compare, document

- [x] `pytest` passes, including upstream's tests, the `gss` tests and, after refetching PLACES,
  the `places_cache` tests. 62 passed (2026-12-01), none skipped.
- [x] IL debug run (`--states 17 --out-dir data/il_debug/final --checkpoint-dir
  data/il_debug/final/ckpt`); compare against the Phase 0 IL baseline: coefficient table,
  offset, distribution of tract changes (`diagnostics.compare_outputs`, plus p5–p95 absolute
  shift), CI widths.
  Done 2026-12-01 as `data/il_debug/centered/` (the final model; later commits changed only
  spec text). Against `data/baseline/il/`, all 3,256 tracts:
  - Offsets 4.060 / 2.807 → −0.117 / −1.273 (breakdown above).
  - Published values: |shift| p5 / median / p95 0.02 / 0.22 / 0.74 (pct), 0.02 / 0.18 / 0.59
    (index); max 2.48 / 1.61. Pearson 0.998 / 0.999, Spearman 0.998 / 0.999; 88% / 89% of
    tracts in the same decile, none moved two or more. Spread (sd) 4.23 → 4.45 (pct),
    4.23 → 4.03 (index).
  - CI width p5 / median / p95: pct 1.48 / 1.70 / 2.00 → 2.11 / 3.09 / 4.26; index 1.21 / 1.45
    / 2.04 → 1.52 / 1.88 / 2.34 (weighted cluster-robust SEs, then centering; §2.6).
  - Coefficients (`ckpt/02_coefficients.csv`), n 20,140 → 20,127: unemployed −0.319 → −0.443
    (logit), −8.60 → −10.26 (index); lives_alone −0.023 → −0.080; home_owner 0.133 → 0.093;
    married 0.701 → 0.671; health −0.873 → −0.896; intercept −1.381 → −1.254. SEs 1.18–1.40×.
  - r(index, depression) −0.220 → −0.207 (0.013, within the 0.03 tolerance).
- [x] Break down where δ comes from. Run the steps on the IL debug path for speed, each into its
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
  IL done 2026-12-01 with `diagnostics/delta_breakdown.py` instead of one CLI run per step:
  the committed code only has the fixed behavior, so the script switches each fix on or off
  in one process (the pre-fix behavior re-implemented from 6069b99 / e5ca41d). Its baseline
  row reproduces the Phase 0 IL offsets (4.060 / 2.807) and its production row the current
  pipeline's (3.454 / 1.765); the M4 row matches a real `--model m4` run
  (`data/il_debug/m4/`). Table: `data/il_debug/delta_breakdown.csv`. δ (pct / index):

  | Cumulative step (IL) | δ pct | change | δ index | change |
  |---|---|---|---|---|
  | 0 baseline (Phase 0 code) | 4.060 | | 2.807 | |
  | 1 + weighted fits (Phase 1) | 3.738 | −0.322 | 2.001 | −0.805 |
  | 2 + married excludes separated (§2.1) | 3.913 | +0.175 | 2.135 | +0.134 |
  | 3 + married 18+ (§2.1) | 3.592 | −0.321 | 1.908 | −0.227 |
  | 4 + lives_alone per adult (§2.7) | 3.434 | −0.157 | 1.761 | −0.147 |
  | 5 + adult_pop 18+ (§2.2) | 3.454 | +0.020 | 1.765 | +0.004 |
  | 6 + centered grafts (§2.6) = production | −0.117 | −3.571 | −1.273 | −3.038 |

  Each change alone against the baseline (pct / index): weighted fits −0.322 / −0.805;
  married excludes separated +0.189 / +0.143; married 18+ −0.142 / −0.097; lives_alone per
  adult −0.039 / −0.056; adult_pop 18+ +0.017 / +0.002; centered grafts −3.711 / −3.328. T is
  31.026 / 58.865 in every row, so every change works through the modeled mean.

  Diagnostics as first run (production then = row 5, uncentered grafts):

  | Diagnostic, on top of row 5 (IL) | δ pct | vs row 5 | δ index | vs row 5 |
  |---|---|---|---|---|
  | D1 T on the fit sample | 2.261 | −1.193 | 1.902 | +0.136 |
  | D2 M4 instead of M5 | 0.575 | −2.879 | −0.787 | −2.552 |
  | D3 T = 2018–2024 | −3.595 | −7.049 | −5.136 | −6.901 |
  | D4 equal weight per year | 3.979 | +0.525 | 2.173 | +0.407 |
  | D5 M4 and T on the fit sample | −0.618 | −4.072 | −0.650 | −2.416 |

  Rerun on top of production after centering (row 6): D1 T on the fit sample −1.310 / −1.137;
  D2 M4 0.575 / −0.787; D3 T = 2018–2024 −7.166 / −8.175; D4 equal weight per year 0.350 /
  −0.866; D5 −0.618 / −0.650.

  Reading: the Phase 1–2 fixes moved δ from 4.06 to 3.45 (pct). Of what is left, about 2.9
  points is the M5 graft construction (D2; §2.6, "Evidence"): the uncentered graft terms
  lower the modeled level. About 1.2 is T's wider sample (D1: 1972–84 respondents were
  happier and are not in the fit). With both removed (D5) δ is −0.6 / −0.65, which is about
  what is left for how Illinois differs from the nation and for margin gaps. Margin
  consistency (national margin minus GSS recent, after Phase 2): married −0.2, lives_alone
  −2.7, employed +0.9, unemployed −2.6, income top bracket +8.9, health −6.4
  (`data/il_debug/margin_consistency_after_2_1_18plus.csv`).
  National final row (2026-12-01, production runs below): tract 4.335 / 3.119 → 0.130 /
  −1.027; ZCTA 4.375 / 3.138 → 0.167 / −1.008. As in IL, the fixes plus centering leave a
  small offset.
- [x] National tract and ZCTA runs (with `--checkpoint-dir`); compare offsets, the national
  median, and the CI-width distribution against Phase 0 (`diagnostics.compare_outputs`).
- [x] Run `diagnostics/check_outputs.py` on the national outputs and apply the
  convergent-validity criterion (see the acceptance criteria) against baseline. Report the
  offsets (δ) from the checkpoints.
  Done 2026-12-01. Outputs in `data/national/` (the old ones, from 2025-10-18, are kept in
  `data/national_previous/`); checkpoints in `data/checkpoints/national_tract/` and
  `national_zcta/`; `check_outputs.json` in `data/checkpoints/check_tract/` (a copy of the
  tract CSV next to the checkpoints, the layout `check_outputs` expects). Against
  `data/baseline/`:

  | | Tract | ZCTA |
  |---|---|---|
  | Areas (same set) | 82,426 | 29,579 |
  | Offset δ, pct / index | 4.335 / 3.119 → 0.130 / −1.027 | 4.375 / 3.138 → 0.167 / −1.008 |
  | Median value, pct / index | 30.85 → 30.85 / 58.90 → 58.85 | median index 59.2 |
  | \|shift\| p5 / median / p95, pct | 0.02 / 0.21 / 0.72 (max 9.1) | 0.02 / 0.19 / 0.80 (max 13.3) |
  | \|shift\| p5 / median / p95, index | 0.02 / 0.21 / 0.65 (max 7.0) | 0.02 / 0.18 / 0.62 (max 9.5) |
  | Spearman, pct / index | 0.997 / 0.998 | 0.991 / 0.994 |
  | Same decile / moved ≥ 2, pct | 85.2% / 0.05% | 79.6% / 0.88% |
  | CI width p5 / median / p95, pct | 1.52 / 1.74 / 2.08 → 2.00 / 3.01 / 4.23 | 1.54 / 1.78 / 2.26 → 2.11 / 2.89 / 3.99 |
  | CI width p5 / median / p95, index | 1.23 / 1.51 / 2.11 → 1.44 / 1.86 / 2.35 | 1.27 / 1.57 / 2.08 → 1.46 / 1.75 / 2.26 |
  | Sum of adult_pop | 327.7M → 255.5M | 313.4M → 244.0M |
  | Rake margin error > 1e-4 | 5 → 2 (06067988300, 36065026600) | 2 → 2 |
  | r(index, PLACES depression) | −0.273 → −0.260 | — |

  - Convergent validity passes: −0.273 → −0.260 (0.013 weaker; criterion: clearly negative,
    within about 0.03).
  - The largest movers are tiny areas. Tracts: 7 of 82,426 moved more than 3 points (pct),
    47 more than 2; the top ones have 5–37 adults in households, or a lives-alone share that
    changed most under §2.7. ZCTAs: 62 moved more than 3 points, 85% of them with under 200
    adults in households (10% of all ZCTAs); p95 |shift| is 2.05 under 100 household
    adults, 1.3 for 100–500, 0.79 for 500–2,000 and 0.50 above. Small-count noise in the
    margins, not a systematic shift.
  - `aggregation_spec.json` now holds both geographies' offsets (§2.3 working in a real run).
- [x] Record the production fit's pseudo-R² before and after weighting (1.3). Re-running
  `diagnostics.step0_variance_ceiling` is not needed: it fits its own, already weighted, M0
  model, so its result can't change.
  McFadden pseudo-R² 0.0573 (unweighted) → 0.0524 (weighted); OLS R² 0.1066 → 0.1010. Both
  clear the 0.02 gate. The fit doesn't depend on geography, so the IL checkpoints give the
  national values.
- [x] Regenerate `docs/national_trend.png` and `docs/happiness_map.png` with
  `diagnostics.make_visuals`; both depend on the production fit or outputs. (PR #2 changes
  the trend chart's wording; rebase on it if it has merged.)
  `docs/temporal_overfit.png` (`diagnostics.temporal_check`) and
  `docs/panel_chicago_change.png` (`diagnostics.build_panel`) come from `temporal.py`, which
  has its own unweighted fits, so they don't change in this pass. (`build_panel` now starts
  in 2015, §2.7, so a regenerated panel map would show 2015→2022, not the 2013→2022 in the
  committed PNG; leave it unless the panel is regenerated for another reason.)
  Done 2026-12-01 with the current wording (PR #2 is still open). Trend r 0.364 → 0.355 all
  years, 0.109 → 0.10 excluding 2021/2024. The map's geography is unchanged; its color range
  narrows (index about 55–61 vs 54–62), as expected from centering. Connecticut and one South
  Dakota county are grey in both (a county-boundary mismatch with the GeoJSON, pre-existing).
- [x] Update METHODOLOGY (2026-12-01):
  - §3 (temporal dimension) describes year random effects, `marital×era`/`income×era`
    interactions and a tract × year panel, none of which exists. Rewrite it to describe what
    is built: one pooled cross-sectional fit with no year terms, the `temporal.py` period
    overlay that overfits and so isn't used (METHODOLOGY_TODO items 10 and 12), and
    `build_panel` as a diagnostic only. State that 2021 is not flagged or down-weighted
    (§2.4).
  - §4 step 1: the fit is now weighted by `wtssps` (not `WTSSALL`) with cluster-robust
    covariance. (Step 5, what the intervals cover, was written with §2.6.)
  - Penlight section: the published table is `geoid, happiness_index, happiness_index_lo,
    happiness_index_hi, pct_very_happy, pct_very_happy_lo, pct_very_happy_hi, adult_pop`;
    there are no `year` or `se` columns.
  - (The M5 graft samples were documented with §2.6, in §2 "How M5 is built".)
- [ ] Update report §10. Moved to step 4 of "After PR #3", once Phase 4 is done. (The happiness
  spec's CI note and caveat were updated with §2.6: `publish.HAPPINESS_CI_NOTE`. The shared
  `CI_NOTE` still serves the outcomes spec, whose fits are not yet weighted; revisit it with the
  outcomes item below.)
- [x] Check whether `outcomes.py` and `atus_outcomes.py` fits have the same unweighted pattern;
  record findings, together with the `fillna(1.0)` copies (1.5), the outcomes/ATUS offset
  overwrite (2.3) and `temporal.py`'s unweighted fits, but fix them in a separate change.
  Findings (2026-12-01; none fixed here):
  - `outcomes.py`: the same pre-Phase-1 pattern. `_fit` uses unweighted `smf.logit` /
    `smf.ols` with iid SEs (`outcomes.py:166–168`), while the seed (`:131`) and the
    calibration targets (`:295`) use `wtssps.fillna(1.0)`.
  - `atus_outcomes.py`: weighted (TUFNWGTP, mean-1) but with model-based SEs: WLS default
    covariance, and a binomial GLM with `freq_weights` (`:113–117`), which treats the weights
    as counts. No robust or replicate-weight variance (ATUS publishes 160 replicate weights).
  - `temporal.py` fits unweighted (`:40`, `:75–76`, `:107`) and uses `fillna(1.0)` (`:28`,
    `:77`); `validate.py` uses `fillna(1.0)` (`:40`, `:131`).
  - The outcomes and ATUS specs still overwrite `calibration.offsets` per run (2.3), and share
    `publish.CI_NOTE`, which still calls the interval a lower bound.
  - Not checked: whether their CIs carry the same common-level uncertainty as happiness
    (§2.6), which depends on how each calibrates its bounds.

## After PR #3 — order of the remaining work

Decided 2026-12-09. Each step is its own PR unless noted.

1. **Target period and mode flag, together** (§2.4).
   - Choose the calibration target period for happiness. §2.4 has the evidence and options; the
     literature review recommends 2022 + 2024 pooled (24.1%), with 2018 (31.5%) as an upper
     bound. Decide at the same time whether the other GSS outcomes keep 2018–2024
     (`outcomes.CALIBRATION_YEARS`) or follow the happiness choice.
   - Fix the mode flag: `temporal.WEB_WAVES` and `make_visuals.MODE_BREAK` treat 2024 like 2021,
     but only 2021 was mostly web (§2.4, "Mode break").
   - These go together because the mode facts drive the target choice, and both touch the trend
     chart. If PR #2 (trend chart wording) has merged by then, build on it; otherwise coordinate
     with it.
   - Rerun happiness nationally and regenerate `docs/national_trend.png` and
     `docs/happiness_map.png`. A new target moves every published value by the change in T.
2. **Outcomes and ATUS**, after step 1, because the target period decides their calibration too.
   The findings are in Phase 3 (last item):
   - `outcomes.py`: weight the fits by `wtssps` with cluster-robust covariance, as in Phase 1,
     and use `estimate.survey_weights` instead of `fillna(1.0)` in the seed and targets.
   - `atus_outcomes.py`: replace the model-based SEs (the GLM's `freq_weights` treats weights as
     counts) with design-based ones, e.g. the 160 ATUS replicate weights.
   - Key the outcomes and ATUS `calibration.offsets` by geography (§2.3), and give the outcomes
     spec a CI note that says what its intervals cover (the shared `CI_NOTE` still calls them a
     lower bound).
   - `temporal.py` and `validate.py`: same weighting fix (diagnostic only; lowest priority).
   - Rerun both families on the Phase 2 margins and recheck their two-blade publication gate.
3. **Phase 4** (below): PLACES and ACS uncertainty, and per-draw calibration.
4. **Report**: update `report.tex` (report §10, Phase 3's last open item) for steps 1–3.

**Penlight changes to track.** Penlight reads `aggregation_spec.json` and the CSVs; none of these
changes are in this repo, so each needs a matching change on the Penlight side:
- [ ] PR #3: `calibration.offsets` is keyed by geography (`{geography: {metric: offset}}`); it
  was `{metric: offset}`. METHODOLOGY, "Integration with Penlight", has an example.
- [ ] Step 1: a new target period shifts every published happiness value (about −7 points for
  pct under the recommended option). Penlight's text or legend may need to say which period the
  level refers to.
- [ ] Step 2: the outcomes and ATUS `calibration.offsets` will change format the same way.

**Documented limitations, not scheduled.** The mental-health graft is learned from employed
respondents only and the smoking graft from 1987 only (§2.6, METHODOLOGY §2); employment is 16+
(§2.1, METHODOLOGY §4a); two tracts, one of them the Folsom prison tract (group quarters), don't fully converge in
raking (Phase 3). Revisit
only if a later step makes one of them matter.

## Phase 4 — Then: PLACES and ACS uncertainty (separate plan)

Only after Phases 1–3 are merged:
- Pull PLACES `low_confidence_limit` / `high_confidence_limit` (`places.py` `$select`).
- Pull ACS MOEs (the `M`-suffix variables) alongside the estimates.
- Implement the joint Monte Carlo (report Algorithm 2) or the first-order approximation
  (Proposition 1), using the new design-based coefficient covariance.
- Redo the calibration in every draw, so the intervals stop carrying the common-level uncertainty
  the published values don't have (§2.6: IL median pct_very_happy width 3.09 → about 0.9), and
  add the target T's own sampling error. This needs every area's draws kept until the national
  per-draw level is known (82k tracts × 200 draws). Update `HAPPINESS_CI_NOTE` and METHODOLOGY §4
  step 5 to match.

## Acceptance criteria

- The fit, seed, conditional shares and calibration target all use the same weights and year
  normalization. (Their samples differ; see 1.5.)
- Coefficient covariance is cluster-robust by year × stratum × PSU, and the MC draws use it.
- No respondent with missing HAPPY enters any fit.
- ACS and GSS "married" mean the same thing; `adult_pop` is 18+.
- The spec records the offset for each geography.
- Debug runs with `--states` no longer write to `data/national` by default.
- Convergent validity against PLACES depression (`diagnostics/check_outputs.py`) stays clearly
  negative and changes little from baseline (for example, within 0.03 of it). A larger change,
  or a change of sign, must be traced to a specific fix before the change is accepted.
  Rationale: this is a tripwire for bugs the unit tests can't see (margins joined to the wrong
  areas, a predictor recoded backwards, a weight applied twice), not a measure of correctness.
  Depression is held out of the model but shares its BRFSS-based source with the MHLTH input, so
  the correlation moves with the weight on the mental-health graft; a correct fix can weaken it
  slightly.
- A short before/after summary (offsets, δ breakdown, coefficient table, pseudo-R², CI widths,
  tract shifts) is added to the PR description.
