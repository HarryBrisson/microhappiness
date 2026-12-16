# microhappiness 🙂

**A modeled happiness number for every neighborhood in America.** microhappiness estimates subjective
happiness for every US census tract and ZIP — and, by aggregation, any ward, neighborhood, or county —
by fitting the **GSS happiness question** on circumstantial demographics and poststratifying onto
**ACS** + **CDC PLACES** data. It's the [CDC PLACES](https://www.cdc.gov/places/methodology/index.html)
method (multilevel regression + poststratification) pointed at wellbeing instead of health.

![Modeled happiness by county](docs/happiness_map.png)

> ⚠️ **Synthetic estimates, not measurements.** Each value is the happiness *expected* given an area's
> **circumstantial ACS and PLACES variables** — income, marital/household status, employment, home
> ownership, and health — with immutable identity variables (age, sex, race) deliberately excluded. Most
> of what drives happiness (personality, faith, social ties) isn't in the data, so these estimates are
> smooth and composition-driven. We measure that ceiling honestly before trusting any output. Read
> [METHODOLOGY.md](METHODOLOGY.md) and [METHODOLOGY_TODO.md](METHODOLOGY_TODO.md).

## What it produces

A nationwide table — **78,600 census tracts + 29,579 ZCTAs** — with, per area:

| column | meaning |
|---|---|
| `happiness_index` | modeled happiness, 0–100 |
| `pct_very_happy` | modeled share "very happy" |
| `*_lo` / `*_hi` | 90% confidence interval (coefficient uncertainty; a lower bound) |
| `adult_pop` | adult population (the aggregation weight) |

…plus a `byop/v1` `aggregation_spec.json` so any consumer can roll the per-area values up to its own
polygons. This drives the **Modeled happiness** metric live in [Ward Wise Penlight](https://penlight.wardwise.org).

The same pipeline also publishes further **modeled GSS outcomes** (`outcomes_<geo>.csv`, via
`python -m microhappiness.outcomes --geography tract`): a **religion family** (attendance index +
weekly share, % no affiliation) that — unlike the wellbeing metrics — deliberately includes
age/sex/race (descriptive metrics; identity doubles their ceiling); a **wellbeing family**
(% satisfied with finances, social trust) that stays identity-free; **fear of walking at night**
(identity fitted but standardized to the national mix, plus a population-**density** term learned
from GSS place-type belts and projected on each tract's actual density — so it varies within
cities); and a **socializing family** (friends/neighbors/bar weekly) published with explicit
partial-validity caveats — it orders place types, not regions. Every outcome passes a two-blade
gate (variance ceiling AND holdout geographic ordering; PRAY failed and is not published). Caveats
and gate results in METHODOLOGY.md §5a.

A second survey feeds the same machinery: **modeled ATUS time-use outcomes** (`atus_<geo>.csv`, via
`python -m microhappiness.atus_outcomes --geography tract`) — **daily leisure minutes** (BLS
leisure-and-sports convention) and **time poverty** (% under 2h leisure/day), fit on ten pooled
years of American Time Use Survey diaries (weighted diary days, CPS-linked demographics,
identity-free, with a `fulltime` work margin from ACS B23022). ATUS's state-level geography makes
the holdout gate sharper (leisure state r +0.82), and a **commute anchor** — modeled vs
ACS-*measured* tract commutes, r ≈ 0.21 — is quoted in every caveat as the honest ceiling on how
much non-compositional place variation any of these estimates can see. METHODOLOGY.md §5b.

## How it works

```
GSS happiness  ──fit──►  model (circumstance + health, identity-free)
                                    │ poststratify (rake the GSS seed
ACS margins  ───────────────────────┤  onto each area's published margins)
CDC PLACES health margin  ──────────┘
                                    ▼
              tract / ZCTA happiness  ──population-weighted──►  any polygons
```

1. **Fit** a small, transparent model of GSS `HAPPY` on **circumstantial** predictors only — income,
   marital/household status, employment, home ownership, living-alone — plus a **health** margin from
   CDC PLACES (the strongest predictor the ACS can't supply). Identity (age/sex/race) is excluded so the
   estimate rewards changeable conditions, not who lives there. Candidate specs in
   [`models.py`](microhappiness/models.py); the predictor screen is in `diagnostics/`.
2. **Poststratify** by raking the national GSS joint onto each area's ACS + PLACES marginals.
3. **Predict + aggregate** to the nationwide tract/ZCTA table, then population-weight up to any polygons.
4. **Calibrate** the national level to the GSS rate, attach **confidence intervals**, and **validate**.

## Validation

- **National level — exact.** After calibration the population-weighted national rate matches the
  design-weighted GSS rate (31.0% very-happy / index 58.9, gap 0.0).
- **Geography — sensible.** Highest counties cluster in the Upper Midwest/Plains, lowest in the
  South/Appalachia (the map above); within Chicago, affluent wards rank highest, the most disadvantaged
  lowest.
- **Convergent validity — r ≈ −0.28** against CDC PLACES diagnosed depression (deliberately *reserved*
  from the model) across 78.6k tracts.
- **National trend — and why there's no temporal forecast.** A *cross-sectional* model tracks geography,
  not time: modeled vs. actual yearly rates give **r ≈ −0.23** over 1985–2018. The 0.36 over all years
  comes from the lower 2021–2024 waves, where a survey-mode change (2021 mostly web, 2022 and 2024
  mixed-mode) and real change coincide. We tried a period model — it fits in-sample (r ≈ 0.81) but **overfits**: leave-one-year-out
  collapses to r ≈ 0.20. National happiness *mood* is idiosyncratic period shock, not a forecastable
  trend, so the honest product is the **spatial** estimate. (Details + chart in
  [METHODOLOGY_TODO.md](METHODOLOGY_TODO.md).)

![Modeled vs. actual GSS happiness over time](docs/national_trend.png)

## Use it

**Build the estimates** (needs a free [Census API key](https://api.census.gov/data/key_signup.html)
and the [GSS cumulative datafile](https://gss.norc.org/get-the-data) at `data/gss_cumulative.dta`):

**Set up the environment** — the published run used Python 3.12.7 and the exact package versions in
`poetry.lock`. Other versions can shift tract values slightly, so replicate with the lock:

```bash
pyenv install -s 3.12.7          # .python-version pins it; any 3.12.x works, 3.12.7 matches exactly
poetry env use 3.12.7
poetry install --with viz,dev    # viz = maps/charts in diagnostics/, dev = pytest
poetry run pytest
```

(No Poetry? `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -e .` pins the
core stack, but not the transitive dependencies.)

```bash
export CENSUS_API_KEY=...
poetry run python -m diagnostics.step0_variance_ceiling      # the honesty gate (measure the ceiling)
poetry run python -m microhappiness.run --geography tract --out-dir data/national   # nationwide tracts
poetry run python -m microhappiness.run --geography zcta  --out-dir data/national   # nationwide ZCTAs
poetry run python -m diagnostics.make_visuals                # regenerate the README visuals
```

**Check a replication.** Add `--checkpoint-dir data/checkpoints` to any `run` command to write each
stage (GSS sample, coefficients, design columns, rake convergence, seed predictions, output summary) as
small CSV/JSON files you can diff. `aggregation_spec.json` records the Python and package versions and
the data vintages used. To compare two runs:

```bash
poetry run python -m diagnostics.compare_outputs theirs/happiness_tract.csv data/national/happiness_tract.csv
```

**Consume the published artifact** (no need to run the model). Read `data/national/happiness_<geo>.csv`
+ `aggregation_spec.json` and population-weight the values onto your polygons. A reference consumer
(`polygon_values` / `weighted_mean`) lives in ward-wise-civic-tech's `pipelines/civic_data/byop.py`.

## For collaborators (e.g. Columbus)

Nothing here is Chicago-specific — the table is nationwide. Point it at your city's tract geometries and
aggregate. Consume the **published artifact**, so you never import this repo's modeling stack.

## Layout

```
microhappiness/   gss · acs · places · binning · poststratify · estimate · calibrate · validate · publish · run
diagnostics/      step0_variance_ceiling · step1_screen · full_screen · make_visuals · compare_outputs
tests/            smoke test of the fit → design-matrix → prediction path
```

## License / data

Public. GSS data © NORC (cumulative datafile, public use); ACS via the Census API; CDC PLACES public.
Estimates are modeled — cite [METHODOLOGY.md](METHODOLOGY.md) and the synthetic-estimate caveat in any
downstream use.
