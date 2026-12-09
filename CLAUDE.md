# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

microhappiness produces **modeled (synthetic) small-area estimates** of GSS happiness, plus other GSS and ATUS outcomes, for every US census tract and ZCTA. It works like CDC PLACES: fit a model on survey microdata, then poststratify onto ACS + CDC PLACES margins. The output feeds the "Modeled happiness" metric in Ward Wise Penlight. METHODOLOGY.md (§5a GSS outcomes, §5b ATUS) and METHODOLOGY_TODO.md hold the reasoning behind the design. Read them before changing modeling choices.

## Commands

All entry points are run as modules from the repo root (prefix with `poetry run` under Poetry). There is no linter config or build step beyond the install. The numeric stack is pinned to the published run (Python 3.12.7, `poetry.lock`); other versions can shift tract values slightly.

```bash
poetry env use 3.12.7 && poetry install --with viz,dev    # viz = matplotlib/geopandas for diagnostics/, dev = pytest
# no Poetry: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -e .
pytest                                # incl. the plan.md acceptance tests; `gss`/`places_cache` tests skip without local data

# Main happiness pipeline (needs CENSUS_API_KEY, read from env or .env)
python -m microhappiness.run --geography tract --model m5 --out-dir data/national
python -m microhappiness.run --geography zcta  --model m5 --out-dir data/national
python -m microhappiness.run --geography tract --states 17    # single state (IL), the fast debug path; writes data/states_17/ unless --out-dir is given
# add --checkpoint-dir DIR to dump each stage (fit, rake errors, pre-calibration estimates, offsets) for diffs

# Other outcome families (keyless ACS summary files, no API key needed)
python -m microhappiness.outcomes --geography tract                 # GSS: religion, fear, finances, trust, socializing
python -m microhappiness.atus_outcomes --geography tract            # ATUS: leisure minutes, time poverty

# Honesty gates / diagnostics
python -m diagnostics.step0_variance_ceiling --gss data/gss_cumulative.dta
python -m diagnostics.step0_outcomes_ceiling --gss data/gss_cumulative.dta
python -m diagnostics.step0_atus_ceiling
python -m diagnostics.make_visuals                                  # regenerates docs/national_trend.png, happiness_map.png
python -m diagnostics.compare_outputs A.csv B.csv [--states 17]     # per-column diffs between two runs' CSVs
```

Required local data: the GSS cumulative datafile at `data/gss_cumulative.dta`, which is not committed. ACS, PLACES, ATUS and CBP raw responses are cached on disk in `data/acs_cache/`, `data/places_cache/` and `data/atus_cache/`. Reruns read from these caches, so delete a cache file to force a refetch. The cache locations can be overridden with `MICROHAPPINESS_ACS_CACHE` and `MICROHAPPINESS_PLACES_CACHE`.

## Architecture

The pipeline has these steps:
1. **Fit** on survey microdata.
2. **Build a seed**: the national weighted joint distribution over binned predictors.
3. **Predict per seed cell.**
4. **Rake** the seed onto each area's marginals using IPF.
5. **Dot-product** the raked weights with the cell predictions.
6. **Calibrate** the national level.
7. **Publish** the CSV and `aggregation_spec.json` (with a provenance block: environment, GSS file, PLACES releases).

- **Survey adapters.** `gss.py` loads GSS and recodes its variables to ACS categories. `atus.py` does the same for ATUS diary days, which are TUFNWGTP-weighted; every ATUS statistic must use that weight.
- **`binning.py` is the contract.** It defines the bins shared by the GSS fit, the seed, and the ACS/PLACES margins (`PREDICTORS`, `IDENTITY_PREDICTORS`, the income percentile cuts). Any predictor change has to be mirrored in three places so the join stays valid: the survey recode (`gss.py`), the bins (`binning.py`), and the margin construction (`acs.py`/`places.py`).
- **Margin sources.**
  - `acs.py` has two paths. The keyed Census API path (`fetch_acs_margins`, per state) is used by `run.py` and `diagnostics/build_panel.py`. The keyless national summary-file path (`fetch_acs_margins_sf`) is used by `outcomes.py` and `atus_outcomes.py`.
  - `places.py` supplies the health margins (GHLTH, MHLTH, CSMOKING).
  - `cbp.py` supplies congregation counts (keyed). `density.py` supplies log-density area covariates.
  - `crosswalk.py` converts 2010 tracts to 2020 tracts for the temporal panel.
- **`poststratify.py`.** `rake` handles one area. `rake_many` is vectorized across areas and is needed for large seeds, such as the identity-aware outcome seeds with about 6k cells. Masks are precomputed once and reused for every area.
- **`estimate.py` (happiness).**
  - M4 is a logit (`pct_very_happy`) plus an OLS on the 0/50/100 score (`happiness_index`).
  - M5, the production model, grafts mental-health and smoking coefficients that were fit on their own GSS year-modules. It extends the seed by assuming conditional independence given health.
  - 90% CIs come from Monte-Carlo draws of the coefficients, applied to the seed-cell design matrix from `_design.seed_design`, which checks the rebuilt matrix matches the one the model was fit on (statsmodels has moved `design_info` between releases).
- **`models.py`** documents the candidate specs (M0–M5). It is descriptive: the production formula is `_FORMULA_RHS` in `estimate.py`.
- **`outcomes.py` / `atus_outcomes.py`** run the same machinery for other outcomes, driven by spec tuples (`OUTCOMES`, `REJECTED`). Each outcome sets its identity mode (none, composition, or national-standardized) and its area covariates.
- **`calibrate.py`** applies additive national offsets, shifting `_lo`/`_hi` along with the point estimates. `validate.py` checks the national level and runs convergent validity against PLACES depression, which is deliberately held out of the model. `publish.py` writes the byop/v1 specs; the happiness `calibration.offsets` are keyed by geography (format change documented in METHODOLOGY.md, "Integration with Penlight").
- **`temporal.py`** is a period overlay. It overfits (see `diagnostics/temporal_check.py`), so there is intentionally no temporal forecast.

## Policies that constrain changes

- **Equity policy.** Happiness and other *wellbeing* metrics are identity-free: age, sex, race, nativity and veteran status (`models.IMMUTABLE_IDENTITY`) are never predictors. Only *descriptive* outcomes may use identity: the religion family uses composition mode, and fear uses standardized mode.
- **Two-blade publication gate.** A new outcome is published only if it passes both blades:
  - Variance ceiling: pseudo-R² / R² ≥ 0.02.
  - Holdout geographic ordering: a positive correlation on region and region×era cells, or state and region×metro cells for ATUS.

  Failures go in `REJECTED` with their reasons, and the step0 diagnostics' docstrings record the verdicts.
- Outputs are synthetic estimates. Keep the caveats in the published specs.

## Writing conventions (docs, comments, PR descriptions)

- Use US spelling (center, modeled, normalize, behavior, color, labeled) in docs, comments, identifiers, commit messages and PR text, to match the existing code and METHODOLOGY.md.
- Describe each change as old vs new: say briefly what the code did before and what it "now does", so a reviewer can see the contrast without reading the diff. For example: "The married margin counted separated people and ages 15+; it now covers married, not separated, adults 18+." A bare description of the new state ("uses B09021") isn't enough.
