# microhappiness — methodology

Modeled small-area estimates of subjective happiness for the United States, built by fitting the
**GSS general-happiness question** on individual predictors and **poststratifying onto ACS
demographics** for every census tract / ZCTA. This is the same method CDC PLACES uses for health
indicators, with `GSS HAPPY` in place of `BRFSS`.

> **These are synthetic estimates.** Each value is the happiness we'd *expect* given an area's
> demographic composition — **not** an observed local measurement. (CDC PLACES uses this exact
> framing for its tract estimates: "akin to synthetic estimates … they do not represent the actual
> observed or direct prevalence in a census tract.")

## The outcome

GSS `HAPPY` (NORC GSS Data Explorer variable 434): *"Taken all together, how would you say things
are these days — would you say that you are very happy, pretty happy, or not too happy?"* Asked on
(nearly) every GSS wave since 1972 — tens of thousands of pooled responses.

We model it two ways and publish both:
- **`pct_very_happy`** — P(very happy), a binary logit (the simplest, most legible target).
- **`happiness_index`** — E[score] on a 0/50/100 coding (not too / pretty / very), i.e. an ordinal
  (proportional-odds) model collapsed to a 0–100 index.

## 1. Predictors — and the honest ceiling

Robust GSS / wellbeing-literature predictors, split by whether ACS can supply them per area:

| Predictor | Direction / effect | In ACS? | ACS table |
|---|---|---|---|
| **Marital status** | strongest demographic; married OR≈2.54, ~31pt raw gap, stable since 1970s | ✅ | B12001 |
| **Household income** | strong cross-sectional gradient, on par with marital | ✅ | B19001 / B19013 |
| **Employment (full-time)** | OR≈1.58 | ✅ | B23025 |
| **Education** | modest, OR≈1.03/yr | ✅ | B15003 |
| Age | U-shaped (dip in midlife) | ✅ but ⊘ **excluded (identity)** | B01001 |
| Race / ethnicity | next-tier unconditional gap | ✅ but ⊘ **excluded (identity)** | B03002 |
| Sex | small | ✅ but ⊘ **excluded (identity)** | B01001 |
| Nativity / veteran | small | ✅ but ⊘ **excluded (identity)** | B05002 / B21001 |
| Disability | negative | ✅ (proxy) | C18120 / B18101 |
| **Self-rated health** | strong | ✅ **via PLACES** | CDC PLACES `GHLTH`, tract/ZCTA (see §1a) |
| Religious attendance | positive | ❌ | — |
| Social trust | ~18pt gap | ❌ | — |
| Political ideology | conservatives ~9pt happier | ❌ | — |
| Personality (neuroticism…) | **dominant** between-person predictor | ❌ | — |

**The ceiling.** The single most powerful happiness predictors are *not* ACS-derivable. An
ACS-only model therefore captures demographic variance only — it will produce smooth,
composition-driven estimates, not dramatic neighborhood contrast. The exact share of variance the
ACS predictors reach for `HAPPY` **was not reliably established in the literature** (multiple
attempts to pin a number were contradicted). So we **measure it ourselves first** — see
`diagnostics/step0_variance_ceiling.py`. If McFadden's pseudo-R² is near-zero, we reframe the
product (or stop) rather than ship false precision.

### 1·equity. Circumstantial predictors only — no immutable identity

**Policy:** we model happiness from **mutable, circumstantial** factors (income, marital/household
status, employment, education, home ownership, health, mental health) and **never** from **immutable
identity** characteristics (age, sex, race/ethnicity, nativity, veteran status — `IMMUTABLE_IDENTITY`
in `models.py`). Two reasons: (1) a neighborhood can't change its identity composition, so an
identity-driven estimate is unactionable and would "reward"/"penalize" areas for who lives there; (2)
the estimate should track **conditions you could improve**, not demographics.

This is nearly free, and we measured it: dropping every identity predictor costs only **+0.0041**
pseudo-R² (the identity variables are weak — race 0.006, age 0.001, sex 0.000), while the real levers
(marital, income, health) are all circumstantial. If an area's identity composition correlates with
happiness, that signal flows through its **circumstances** (income, health) — so a $50k household is
estimated the same wherever it is, and the map reflects material conditions, not skin color or age.
Identity variables remain in the transparency catalog, clearly marked `⊘ excluded by policy`, so the
exclusion is visible rather than hidden. (Marital status and education are classified as
circumstantial/socioeconomic, not identity — flag if you'd draw either line differently.)

### 1a. PLACES raises the ceiling — by supplying the health *marginal*

The most valuable non-ACS predictor we can recover is **self-rated health**. CDC PLACES publishes
modeled health prevalence at **tract and ZCTA** (our exact geography), including `GHLTH` =
% fair-or-poor self-rated health. The clean way to use it is *not* as a generic feature but as a
**poststratification marginal**:

- GSS carries individual self-rated health (`HEALTH`), so we **fit** `HAPPY ~ … + health`.
- PLACES gives each area's % fair-or-poor health, which we **rake into the per-area joint table** as
  the health margin (ACS supplies the demographic margins). The national **seed** is GSS/PUMS
  microdata, which already carries the demographics×health correlation — so no observed joint is
  needed. **GSS is thus both the fitted model and the joint seed; ACS + PLACES are the margins.**

This lets us both fit on and locally distribute the strongest predictor ACS lacks — something a
pure-ACS model cannot do. Caveats: PLACES is itself modeled (BRFSS→ACS), so this is
**synthetic-on-synthetic** — compound and label the uncertainty; collapse GSS `HEALTH` to PLACES's
"fair-or-poor" so the control total matches.

**Mental health is a distinct axis, not circular.** Wellbeing science separates *life-evaluation*
(what GSS `HAPPY` measures) from *affect*, *eudaimonia*, and *illbeing* — one can carry a depression
diagnosis and still evaluate life as "pretty happy." So PLACES `MHLTH` (poor-mental-health days) is a
**legitimate predictor** (candidate **M5**), fit on GSS's individual `MNTLHLTH` item and raked from
the PLACES margin. `MNTLHLTH` is in the GSS Quality of Working Life module, asked only of employed
respondents in some years, so its effect is learned from workers (see "How M5 is built", §2). We deliberately keep **M1–M4
as variants that *exclude* mental health** — both as a cautious baseline and so `MHLTH` can serve as
an *independent* validation target for them (§5). Depression has no clean GSS individual analog to fit
on, so it stays validation-only.

## 2. Candidate models (compare, don't guess)

Defined in [`microhappiness/models.py`](microhappiness/models.py). All are deliberately small —
comprehensive ACS *data*, lean *model*.

All specs are **identity-free** (§1·equity). Measured ceilings (pooled 5-fold pseudo-R²) in brackets.

- **M0 — circumstantial ceiling probe** [0.035]. Fullest circumstantial set (marital + income +
  employment + education + home_owner + lives_alone). Purpose: the step-0 honesty gate.
- **M1 — minimal / transparent** [0.038]. `HAPPY ~ marital + income`. The two strongest circumstantial
  signals; nearly as good as M0 with 2 variables.
- **M2 — area-covariate.** A few individual circumstantial cells (marital + income + employment) **plus
  area-level circumstantial covariates** (tract median income, % owner-occupied, % fair-poor health) +
  region random effect — PLACES-style, sidesteps full joint synthesis. Covariates are all actionable,
  never identity composition.
- **M3 — circumstantial-rich** [0.041]. marital + income + employment + education + home_owner +
  lives_alone, with **raked** per-area joint tables + region random effects.
- **M4 — + self-rated health (PLACES-unlocked)** [0.057]. M3 **+ health**, fit on GSS `HEALTH` and
  raked from the PLACES `GHLTH` marginal (§1a). The single biggest lever (+0.016).
- **M5 — + mental-health + smoking.** M4 **+ mental-health-days** (GSS `MNTLHLTH` ↔ PLACES `MHLTH`,
  +0.013) **+ smoking** (GSS `SMOKE` ↔ PLACES `CSMOKING`, +0.004 — a distinct level marker). M1–M4
  exclude mental health so PLACES `MHLTH` can independently validate them. **M5 is the production
  model.**

**How M5 is built (`estimate.py`).** No GSS respondent answers the mental-health item, the smoking
item and every M4 predictor, so M5 cannot be fit as one model. It is M4 plus two *grafts*:

1. **Fit each graft on its own sample**: HAPPY on the M4 predictors plus the one extra item, weighted
   and clustered like M4, among respondents who answered it. Only the extra item's coefficient is
   kept.
2. **Extend the seed** by splitting each M4 cell into mental distress yes/no × smoker yes/no,
   weighted by P(extra | health), which assumes the extras are independent of the other predictors
   given health.
3. **Center the graft terms**: a sub-cell's prediction is M4 + coef × (extra − P(extra | health)).
   M4 is fit without the extras, so its prediction for a cell already averages over the cell's
   mental distress and smoking. Adding coef × extra on top (as before 2026-12) counted that effect
   twice: about −3 points on the national level, more in fair/poor-health cells, which also
   overstated the health gap between areas. Centered, each M4 cell averages back to its M4
   prediction (exactly for the index, on the log-odds scale for % very happy), and an area moves
   only where its raked PLACES shares depart from what its health mix implies.
4. **Rake** to the PLACES `MHLTH` and `CSMOKING` margins along with the rest.

Known limitations of the graft samples (not fixed):
- **Mental distress is learned from workers.** The graft sample is all employed (3,177
  respondents, 2002–2022), so it has no employment terms, and the sample behind
  P(mental distress | health) is 97% employed. The effect is applied to every seed cell, and about a
  third of the seed is not employed (retirees, students, the unemployed), so M5 assumes distress
  lowers their happiness by the same amount and is spread like workers' given health. Raking to
  PLACES `MHLTH` (all adults) does fix each area's share.
- **Smoking is learned from 1987 alone.** GSS asked `SMOKE` in 1977–1994, but only 1987 has every M4
  predictor (1977–84 lack home ownership; 1988–94 asked home ownership and health on different
  split ballots). The graft uses 1987 (n = 1,632; logit −0.25, SE 0.17, not significant at 10%;
  index −4.95, SE 2.17), while P(smoker | health) uses 1977–1994. That share (34% given good health,
  39% given fair/poor) is far above today's PLACES smoking (12% in Illinois), so after centering the
  smoking term raises most areas' modeled level, and the calibration offset absorbs it.

How much this matters (Illinois, 2026-12): compared with M4, M5 moves tract values by under a point
for 90% of tracts and at most 2.3 points; no tract moves two deciles. Convergent validity is higher
with M5 (r(index, PLACES depression) −0.21 vs −0.15 for M4), partly by construction, since M5 rakes to
PLACES `MHLTH`. Centering itself moved tract values by at most about a point and took the Illinois
calibration offset from 3.45 to −0.12 (% very happy).

**Nonlinearities:** income as decile/log (diminishing returns).
**Honesty:** report McFadden R², calibration, and bootstrap/Monte-Carlo CIs per area; never publish a
point estimate without its interval.

### 2a. Variable selection — broad screen, then a theory gate

We don't trust the literature's predictor shortlist blindly. A **broad empirical screen**
(`diagnostics/step1_screen.py`) runs over GSS's own wide variable set — the only place individual
happiness and a candidate predictor sit together (ACS/PLACES have no fine geography to attach to a
GSS respondent). It ranks candidates by **cross-validated incremental** signal (held-out split, era
stability) so the breadth doesn't chase noise. A variable enters the **final** model only if it is
simultaneously (a) empirically useful, (b) reproducible at tract/ZCTA via ACS or PLACES, and (c)
backed by a **clear, logical mechanism** — a human call that keeps the model parsimonious and guards
against spurious correlations. This re-ranks predictors against the data while still refusing the
kitchen sink.

We use the **GNH-USA domains** (psychological wellbeing, social connectedness, material wellbeing,
health, time balance, religion/spirituality, lifelong learning, good governance, community vitality,
physical environment, culture) as the *breadth checklist* — for each domain, is there a GSS item to
fit on AND a local (ACS/PLACES) source to reproduce? Most fail one side (religion, governance,
environment, culture have no tract-level reproducible source, or no GSS analog), but the screen
confirmed two **material/social** additions that clear both bars and the data: **home ownership**
(GNH material; ACS B25003) and **living alone** (GNH social; screened on ACS B11001; the raking
margin is B09021, the share of adults 18+ in households who live alone, from the 2015 ACS on). `num_children` and
`hours_worked` were screened and disconfirmed (~0), so dropped. The non-reproducible-but-strong
domains (religion, governance, environment) are candidates for coarse *area-level covariates* later.

## 3. Temporal dimension (decades of GSS × ACS vintages)

**What is built (2026-12).** One pooled cross-sectional model and one ACS vintage, not a panel:

- **The fit pools every GSS year with complete cases (1985–2024) and has no year terms**: no year
  random effects, no era interactions. Respondents are weighted by `wtssps` pooled raw across years
  (GSS's recommendation), so each year counts in proportion to its weighted sample, and 2021, the
  largest single year, is not flagged or down-weighted.
- **The published table is one snapshot** from the ACS 2022 5-year margins, calibrated to the
  pooled 1972–2024 GSS national rate. Which period that target should cover, given the drop in
  the post-2020 waves and their change of survey mode, is an open decision (plan.md §2.4, deferred
  to a follow-up).
- **A period model was tried and is not used.** `temporal.py` adds a smooth year spline and a
  web-mode flag. It fits the national trend in-sample but overfits: leave-one-year-out r ≈ 0.20
  (METHODOLOGY_TODO items 10 and 12, `docs/temporal_overfit.png`). National mood moves by period
  shocks the composition can't predict, so there is no temporal forecast.
- **`diagnostics/build_panel.py` is a diagnostic only**: compositional change in Illinois between two
  ACS vintages (now 2015→2022; the lives_alone margin needs ACS 2015 on) on 2020 tracts via the
  2010↔2020 crosswalk. It carries no national mood. `temporal.py` and `build_panel` still use
  their own unweighted fits.

**Cautions for any future time series:** GSS changed mode after 2018. 2021 was mostly web
(push-to-web, about 88% of weighted cases; response rate 17%, fielded in the pandemic winter); 2022
and 2024 used one randomized mixed-mode design, roughly half web and half face-to-face (NORC GSS
Methodological Report 140). The post-2018 drop in % very happy (2018 31.5; 2021 19.4; 2022 24.8; 2024
23.4) mixes mode and nonresponse effects with real change, and NORC has not published a
mode-adjusted series or mode-specific weights. `temporal.py`'s web-mode flag still marks 2021 and
2024, which is inaccurate for 2024 (plan.md §2.4); age–period–cohort effects
are under-identified; tract boundaries change across vintages (a crosswalk is needed); ACS 5-year
"years" are overlapping windows.

## 4. Small-area estimation pipeline

1. **Fit** the chosen model on GSS microdata: weighted by `wtssps` (pooled raw across years), with
   cluster-robust covariance by year × stratum (`vstrat`) × PSU (`vpsu`). The same weights build the
   seed, the M5 conditional shares and the calibration target. The variance was checked against R's
   `survey` package (`tests/test_survey_reference.py`) and by a coverage simulation
   (`tests/test_coverage.py`); ignoring the strata makes the SEs roughly neutral (0.93–1.06× the
   stratified ones).
2. **Poststratification table per area.** PUMS microdata is only identified to PUMA, so the joint
   distribution per tract is **synthesized by iterative proportional fitting (raking)**: a national
   **seed** (GSS, or PUMS) carrying the predictor correlations, raked to each area's published
   marginals — ACS for demographics + **PLACES for the health margin** (§1a). Using GSS as the seed
   keeps `health` in the joint even though ACS/PUMS lack it. (PopulationSim / RTI SynthPop are
   production prior art.) For M2 we skip full synthesis — use the census joint cells
   age×sex×race×education directly + area covariates, PLACES-style.
3. **Predict** each cell's happiness, multiply by the cell's ACS population, sum → area estimate.
4. **Aggregate / allocate** tract estimates up to any geography (ward, community area, χGRID, county).
5. **Uncertainty:** Monte-Carlo simulation over the fitted model (PLACES draws ~1,000 datasets);
   propagate to per-area CIs. GSS's smaller sample → wider intervals than PLACES; set a minimum
   credible reporting geography from the CI widths.

   **What the published happiness intervals cover (2026-12).** 200 draws of the fitted coefficients
   (survey-weighted, cluster-robust covariance; the grafts' coefficients drawn independently) are
   pushed through each area's raked weights, and the 5th–95th percentiles give `_lo`/`_hi`.
   Calibration adds the same offset to the point estimate and both bounds; it is not redone per
   draw. So most of the width is uncertainty in the overall level, which every area shares and the
   calibration then fixes to the GSS national rate. In Illinois the median width is about 3.1 points
   for % very happy (1.9 for the index); redoing the calibration in each draw gives about 0.9 (0.6).
   Centering the grafts (§2) widened the % very happy interval from about 2.1: the uncertain 1987
   smoking coefficient now multiplies the gap between the 1987 smoking share and today's. The
   intervals exclude PLACES and ACS margin uncertainty and structural uncertainty. A corrected
   interval (per-draw calibration plus the target's own sampling error) belongs with the margin
   uncertainty work.

### 4a. Margin universes

The seed is GSS adults (18+, household population), and raking treats every margin as a share of an
area's adults. The ACS tables do not all count that population (`acs.py`, `binning.py` UNIT NOTE):

| Margin | Source | What it counts |
|---|---|---|
| married | B12001 minus the 15–17 cells (B12002, B01001) | adults 18+; married, not separated. Exact. |
| lives_alone | B09021 | adults 18+ in households who live alone. Exact; ACS 2015 on. |
| employment | B23025 | **people 16+**: see below. |
| home_owner, income4 | B25003, B19001 | households, not adults (household size correlates with both). |
| health, mental_health, smoker | PLACES | adults 18+. |

**Employment is 16+, not 18+, and cannot be cut at 18.** No ACS detailed table splits 16–17 from
18–19 by employment status: B23001 (sex × age × employment) and B23027 start with a 16–19 band, and
B23025 and C23002 have no finer age split. 16–17-year-olds are about 3% of the 16+ population and
mostly not in the labor force, so the margin puts roughly one point too much on nilf and one too little on
employed nationally (a rough estimate), more in areas with many teenagers. Approximating the cut
(an assumed 16–17 labor-force mix) was rejected: it adds assumptions for a correction of about a
point that does not clearly move the margin closer to GSS (2022 margin minus GSS 2018–24: employed
+0.9, nilf +1.8).

**Group quarters.** Married and employment include people in group quarters (prisons, dorms,
nursing homes); lives_alone, tenure and income cover household residents only. In most tracts the
difference is small, but where group quarters dominate, the margins describe different people, and a
household-only share can be 0 or 1 (e.g. the Folsom prison tract 06067988300: 24 household adults,
all living alone).

## 5. Validation

- **County cross-section:** correlate county aggregates against the **Sharecare Community Well-Being
  Index** (county/community) and Gallup wellbeing. Expect strong county r, weaker sub-city.
- **Tract proxy:** correlate against **CDC PLACES** poor-mental-health / poor-physical-health days
  (tract/ZCTA) — adjacent, not identical.
- **Longitudinal:** synthetic national trend vs actual GSS national `HAPPY` trend by year.
- Report all three honestly; treat sub-city agreement as the weak point it is.

## 5a. Modeled GSS outcomes beyond happiness (`outcomes.py`)

The same MRP machinery pointed at further GSS outcomes, published per area in `outcomes_<geo>.csv`
(merged into the same `aggregation_spec.json`) in two bundles:

- **Religion family — IDENTITY-AWARE.** `attendance_index` (0–100 = E[ATTEND]/8×100),
  `weekly_attendance_pct` (ATTEND ≥ 6), `no_religion_pct` (RELIG = none). The identity-free equity
  policy protects the *wellbeing* models — a wellbeing map must not reward/penalize composition.
  These are **descriptive** metrics, and attendance/affiliation are strongly age- and race-patterned
  (identity roughly **doubles** their ceiling: attendance 0.029→0.055, no-religion 0.025→0.081), so
  they fit age4/sex/race_ethnicity too and rake ACS **B01001** (adult age×sex) + **B03002** (race,
  an all-ages margin — a documented approximation) alongside the circumstantial margins. Their
  caveat states plainly: the estimate reflects who lives in the area, not congregational life. The
  identity seed (192×4×2×4 = 6,144 cells) is Laplace-smoothed (0.5% of mass) so IPF has no
  structural zeros; `poststratify.rake_many` vectorizes the raking across areas.
- **Wellbeing family — circumstantial-only**, same policy as happiness:
  `financial_satisfaction_pct` (SATFIN, ceiling **0.099** — the highest of any outcome; caveat: cost
  of living is not modeled, so within-metro contrasts are the supported use) and `social_trust_pct`
  (TRUST, 0.052).
- **Fear — identity-STANDARDIZED + density.** `fear_walking_pct` (FEAR: afraid to walk alone at
  night nearby). Identity is in the FIT (fear is heavily sex/age patterned; pseudo-R² ~0.11 with
  identity + urbanicity, our best-modeled outcome) but predictions hold the identity mix at the
  NATIONAL average — direct standardization, as in age-adjusted disease rates — so the map reflects
  conditions and density, never "women live here." A perception measure; local crime is not an input.
- **Socializing family — circumstantial + density**, published WITH caveats (Harry, 2026-07):
  `weekly_friends_pct`, `weekly_neighbors_pct`, `weekly_bar_pct` (SOCFREND/SOCOMMUN/SOCBAR ≤ 2).

**The density bridge** (`density.py`) — the within-city urbanicity signal. Public GSS reveals only a
respondent's PLACE TYPE (SRCBELT, through 2022), so density outcomes fit a linear `logdens` term on
belt-anchored respondent density (anchors share-matched onto the national pop-weighted tract density
distribution; linear log-density recovers ~90–99% of the categorical belt fit) and project it on each
tract's ACTUAL density (Census Gazetteer land area × B01001 population, winsorized to the pop-weighted
1st–99th percentiles). This is what lets an estimate vary within a city, where every tract shares one
belt. Fear's gradient: odds ×~1.8 per 10× density.

**The gate grew a second blade** (`diagnostics/step0_outcomes_ceiling.py`): pseudo-R² alone is
individual-level signal and can INVERT when projected onto places. Every outcome must also order GSS
geography in holdout (region / region × era / region × belt cells). Attendance (region r +0.93),
no_religion (+0.90), financial satisfaction (+0.90 recent-window), trust (+0.98), and fear (region ×
belt +0.96) pass. The socializing trio FAILS region ordering (weekly_friends region r **−0.62**,
weekly_neighbors −0.30 recent — regional socializing differences are cultural, not compositional) but
orders PLACE TYPES well once density is in (region × belt +0.37..+0.85, belt +1.00); published with
explicit partial-validity caveats, weekly_bar carrying the strongest (its geographic signal is almost
entirely the density gradient). **PRAY stays rejected** (ceiling 0.024 at the kill line, holdout
~0.60; `outcomes.REJECTED`).

**Second screen (2026-07):** `god_certain` (R² .065, region +.96) and `strong_affiliation` (.044,
+.96) join the identity-aware religion family; `life_exciting` (.039, weak-positive on every axis,
no inversion) joins the caveated circumstantial set. **Rejected:** HAPMAR very-happy-marriage among
married adults (.015 — below the kill line; marriage quality isn't circumstantially structured) and
SATJOB among workers (.015 AND region −0.98 — both blades fail).

**Congregation supply (2026-07):** the attendance model adds a second ecological covariate,
`logcong` — CBP religious organizations (NAICS 8131) per 1,000 adults (`cbp.py`; ZIP counts →
ZCTAs, tracts via the Census relationship file's dominant ZCTA). Fit-side attachment is region ×
belt cell means (24 cells). This is the supply side of the modeled behavior and the route by which
denominational geography enters, which composition alone cannot see. Gate: pseudo-R² 0.056 → 0.060,
holdout region × belt **+0.59 → +0.80**, region × era **+0.70 → +0.87**; β ≈ +1.8 per log10 unit.

*Zero-inflation trap (caught in the first national build):* CBP counts **employer** establishments
only, so 52% of (mostly rural, low-population) ZCTAs report ZERO congregations — volunteer-run
congregations are invisible, which is measurement, not absence. Unclipped, those areas sat ~0.6
log10 below the fitted support and the ZCTA attendance median collapsed to ~12%. Projected supply
is therefore **clipped to the fitted cell-mean range** (no extrapolation beyond the values the
coefficient was identified on), and areas with no CBP-linkable ZIP get the national mean supply
(a neutral offset).

*Built-layer result and the Utah blind spot:* the covariate transforms regional fidelity — modeled
region magnitudes go from a ~1pt band to 21.6–26.7 vs actual 18.9–30.0 (the West lands exactly),
tract p10–p90 widens to 14pts vs a 2.3pt CI, and the state top/bottom tiers now match Pew
(MS/SC/AL/NC highest; CA/MA/NV lowest). **The known failure: Utah models LOWEST (17%) when it is
actually near the top.** Congregations-per-capita conflates supply with congregation SIZE
structure — LDS meetinghouses are few and large, so high-attendance Utah reads as low-supply. The
proxy works where congregations are many-and-small (storefront churches, the South, Chicago); it
inverts for denominations organized around large consolidated congregations. Caveated in the spec;
a congregation-size-aware supply measure (e.g. NaNDA/ARDA adherence rates) is the known fix.

**External validation vs the Social Capital Atlas (2026-07):** modeled `social_trust_pct` correlates
**r = +0.76** (pop-weighted +0.79) with Chetty's ZIP-level *economic connectedness* across ~17.6k
ZIPs — a fully independent, Facebook-network-derived measure never used anywhere in the pipeline.
Trust vs volunteering rate +0.26/+0.38. (Trust vs *support ratio* is mildly negative — consistent
with Chetty's own bonding-vs-bridging distinction, not a contradiction.)

**Built-layer validation** (2026-07 national run, 82,426 tracts; `validate.outcome_region_check`
vs 2018–2024 GSS region rates, tract p10–p90 spread vs median coefficient CI):

| outcome | region r | tract spread vs CI | reading |
|---|---|---|---|
| weekly_attendance | **+0.90** | 8.4 vs 1.7 | South highest ✓; denominational culture (e.g. Utah) still unseen |
| social_trust | **+0.89** | 13.6 vs 3.0 | South-lowest ordering ✓, compressed magnitudes |
| no_religion | +0.17 | 9.5 vs 1.6 | weak-positive: Western cultural secularism (actual 34% vs modeled 27%) is not compositional — regional claim is weak, within-metro spread is the product |
| financial_satisfaction | −0.18 (n.s.) | 17.8 vs 1.2 | regions are ~flat in BOTH model and survey (~2pt band) — the region check is uninformative here; the within-metro income gradient is the claim |

**Calibration** is benchmarked to the **recent-window** (2018–2024) design-weighted GSS rates, not
pooled — attendance and trust decline secularly, so pooled benchmarks would overstate today's
levels. A deliberate divergence from the happiness calibration.

## 5b. Modeled ATUS time-use outcomes (`atus_outcomes.py`)

The same MRP machinery pointed at a second survey: the **American Time Use Survey** (BLS), ten
pooled diary years (2015–2025; 2020 is excluded because the multi-year files carry no usable pooled
weight for its pandemic-truncated collection — 87,686 adult diary days). Two structural differences
from GSS, handled in `atus.py`: each respondent is **one diary day**, so the final weight `TUFNWGTP`
(which corrects the deliberate ~50% weekend oversampling) is applied to *everything* — fits (WLS /
weighted logit), the poststrat seed, and calibration targets; and demographics come from the
**linked CPS record**, whose family-income brackets map directly onto the ACS B19001 bins (no GSS
percentile bridge needed). The predictor frame is the circumstantial v1 set minus health (no linked
health item) plus **`fulltime`** (usually works 35+ hours; ACS margin from B23022) — the
load-bearing time-budget predictor. Identity stays excluded (wellbeing-family policy).

Published outcomes (`atus_tract.csv`, category *time_balance*):
- **`leisure_minutes`** — average daily leisure, the BLS "leisure and sports" convention (major
  categories 12 + 13, sports/exercise **included** so levels match BLS news-release tables).
  Weighted zero-share is ~5%, so a single weighted OLS is used (no hurdle).
- **`time_poverty_pct`** — share of adults under **120 leisure minutes/day**. The 2-hour absolute
  line sits within ~6% of the 50%-of-median relative threshold used in the time-poverty literature
  (Kalenkoski–Hamrick style; weighted median is ~255 min), and an absolute line is stabler across
  reruns.

**Gate results** (`diagnostics/step0_atus_ceiling.py`; both blades, plus a third blade GSS never
allowed). ATUS public use carries *state + metro status*, so holdout ordering is tested on real
sub-regional geography: leisure ceiling R² **0.159** (the strongest individual-level ceiling in the
repo), holdout state r **+0.82** (39 states), region×metro **+0.87**; time_poverty 0.056, state
+0.47, region×metro +0.54. Both pass. Tract maps are not flat (weighted p10–p90: 274–327 min;
17.8–22.7%), and within-metro spread matches the national spread (Cook County p10–p90: 270–331).

**The commute anchor — an external ceiling measurement.** Commute is the one time-use quantity the
census *measures* per tract (B08013/B08303), so a validation-only two-part commute model (P(any) ×
minutes|any; 67% zero days) rides along, and its tract predictions are correlated against ACS
measured means: **r ≈ 0.21** (Spearman 0.23, 84k tracts). That number is the honest bound: for a
place-driven quantity, composition raking recovers only a small share of true cross-tract variation.
Leisure's variation is largely *compositional* (its state-level holdout r of +0.82 is the relevant
evidence), but the anchor is quoted in every caveat so no one reads tract contrasts as local
measurement. Calibration is additive to the pooled TUFNWGTP-weighted national rates.

## 6. Data access

- **GSS:** the cumulative datafile 1972–present (NORC `gss.norc.org`, Stata/SPSS), or the `gssr` R
  package, or the GSS Data Explorer. Pull `HAPPY` + `MARITAL`, `REALINC`/`INCOME`, `WRKSTAT`, `EDUC`,
  `AGE`, `RACE`/`HISPANIC`, `SEX`, `YEAR`, weights.
- **ACS:** Census API (`api.census.gov/data/<year>/acs/acs5`). Poststrat marginals & covariates:
  B12001 (marital), B19001/B19013 (income), B23025 (employment), B01001 (age×sex), B15003
  (education), B03002 (race/ethnicity), C18120/B18101 (disability). Tract and ZCTA both available.
  Census joint cells for M2 come from the decennial / detailed ACS tables. Needs a Census API key.
- **CDC PLACES:** the PLACES API (`data.cdc.gov`), measure `GHLTH` (fair-or-poor self-rated health) at
  tract & ZCTA — the health poststrat margin (§1a). `MHLTH`/`DEPRESSION` pulled for validation only.

## Integration with Penlight (ward-wise)

Consumed as a **published artifact**, not a code dependency (keeps statsmodels + the ACS pulls out of
the Lambda). microhappiness publishes a versioned **nationwide tract table**, and a ZCTA table, with
the columns `geoid, happiness_index, happiness_index_lo, happiness_index_hi, pct_very_happy,
pct_very_happy_lo, pct_very_happy_hi, adult_pop` (no `year` or `se` columns: one snapshot, 90%
interval bounds; `adult_pop` is the 18+ population) + a `byop/v1`-style `aggregation_spec.json`.
ward-wise ingests it on the same tract→ward/CA/χGRID path it already uses for ACS/PLACES metrics,
auto-labeled "modeled estimate." Because the model is national, **Rob's Columbus is free** — same
table, Columbus tracts.

**Spec format change (2026-12, `fix_gss_weighting`): calibration offsets are per geography.** The
top-level `calibration.offsets` in `aggregation_spec.json` was one `{metric: offset}` dict, which
each run overwrote, so after a tract run and then a ZCTA run it held only the ZCTA offsets. It is
now keyed by geography, and each run replaces only its own:

```json
"calibration": {
  "method": "national additive benchmark to design-weighted GSS rate",
  "offsets": {
    "tract": {"pct_very_happy": 3.77, "happiness_index": 1.99},
    "zcta":  {"pct_very_happy": 3.81, "happiness_index": 2.02}
  }
}
```

(Values illustrative.) A reader of `calibration.offsets[metric]` must read
`calibration.offsets[geography][metric]`. A spec written before the change is rewritten on the next
run: its flat dict, whose geography is unknown, is dropped rather than guessed. The outcomes and ATUS
blocks (`outcomes.calibration.offsets`, `atus_outcomes.calibration.offsets`) are still flat
`{metric: offset}` dicts for now.

## Sources

- CDC PLACES methodology — https://www.cdc.gov/places/methodology/index.html
- 500 Cities / PLACES SAE (synthetic-estimate caveat; validity weaker sub-city) — https://pmc.ncbi.nlm.nih.gov/articles/PMC7204458/
- Zhang et al., MRP validation, county r≈0.85 — https://academic.oup.com/aje/article/182/2/127/93984
- Peltzman, *The Socio-Political Demography of Happiness* (GSS HAPPY tabulations) — https://www.chicagobooth.edu/-/media/research/stigler/pdfs/workingpapers/331peltzmansociopoliticalofhappiness.pdf
- Maharlouei et al., GSS 1972–2018 happiness logit (marital/employment/education ORs) — https://pmc.ncbi.nlm.nih.gov/articles/PMC7304555/
- PopulationSim (IPF/raking population synthesis) — https://activitysim.github.io/populationsim/
- RTI SynthPop (PUMA→tract synthetic population) — https://github.com/RTIInternational/rti_synth_pop
- Sharecare Community Well-Being Index methods — https://wellbeingindex.sharecare.com/research/community-well-being-index-methods/
- ONS local-authority wellbeing — https://www.ons.gov.uk/datasets/wellbeing-local-authority

*Full research brief (verified claims + refutations + caveats) archived in `data/research_brief.md`.*
