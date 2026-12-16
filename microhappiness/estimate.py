"""Fit the v1 happiness model on GSS, build the poststrat seed, and estimate per-tract happiness.

v1 model = M4 (circumstantial + general health), binned (binning.py). Two simple, robust fits on the
GSS cells: a binary logit for `pct_very_happy` and an OLS on the 0/50/100 score for `happiness_index`.
Both predicted per seed cell, then poststratified (raked) onto each tract's ACS+PLACES margins.

The PLACES module-pooling problem (M5's mental/smoking live in disjoint GSS years) does NOT bite here:
health is asked in most years, so M4 fits on a large complete-case sample. M5 + uncertainty are v2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microhappiness.binning import PREDICTORS
from microhappiness.poststratify import precompute_masks, rake

_FORMULA_RHS = "married + C(employment) + home_owner + lives_alone + income4 + I(income4**2) + health"


def survey_weights(d, what: str) -> np.ndarray:
    """`wtssps` for the rows of `d`, required complete and positive: a missing weight is an error,
    never weight 1. Every GSS statistic here (fit, seed, conditional shares, target) uses these
    weights pooled raw across years, as GSS recommends (plan.md §1.2)."""
    if "wtssps" not in d:
        raise ValueError(f"{what}: no wtssps column")
    w = d["wtssps"]
    bad = int((w.isna() | ~(w > 0)).sum())
    if bad:
        raise ValueError(f"{what}: {bad} of {len(d)} rows lack a positive wtssps")
    return w.to_numpy(dtype=float)


def _fit_weighted(d, lhs_logit: str, lhs_ols: str, rhs: str, what: str):
    """Survey-weighted logit (binomial GLM) + WLS, both with cluster-robust covariance by
    year x stratum x PSU (gss.cluster_id). Weights are normalized to mean 1 within `d`, which leaves
    the estimates and the cluster covariance unchanged and keeps the likelihood on the n scale.

    statsmodels warns that cov_type is "not fully supported with var_weights"; the cluster
    covariance it returns equals the weighted CRV1 sandwich (tests/test_design_variance.py)."""
    import warnings

    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    from microhappiness.gss import cluster_id

    w = survey_weights(d, what)
    w = w / w.mean()
    groups = cluster_id(d)
    if groups.isna().any():
        raise ValueError(f"{what}: {int(groups.isna().sum())} rows have no year x vstrat x vpsu cluster")
    cov = {"cov_type": "cluster", "cov_kwds": {"groups": groups.to_numpy()}}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="cov_type not fully supported with var_weights")
        logit = smf.glm(f"{lhs_logit} ~ {rhs}", data=d, family=sm.families.Binomial(),
                        var_weights=w).fit(**cov)
    ols = smf.wls(f"{lhs_ols} ~ {rhs}", data=d, weights=w).fit(**cov)
    return logit, ols


def _outcomes(d):
    d = d.copy()
    d["very_happy"] = (d["happy"] == 3).astype(int)
    d["score"] = d["happy"].map({3: 100.0, 2: 50.0, 1: 0.0})
    return d


def fit_models(gss_binned):
    """Fit the very-happy logit + the 0-100 index OLS on complete GSS cells. Returns (logit, ols, n).

    Both are weighted by wtssps with year x stratum x PSU cluster-robust covariance (plan.md §1.3);
    the logit is a binomial GLM, so its pseudo-R² is `pseudo_rsquared("mcf")`, not `prsquared`."""
    d = _outcomes(gss_binned.dropna(subset=["happy", *PREDICTORS]))
    logit, ols = _fit_weighted(d, "very_happy", "score", _FORMULA_RHS, "M4 fit")
    return logit, ols, len(d)


def build_seed(gss_binned):
    """GSS joint over the binned predictors -> (cells DataFrame, weight vector, per-cell predictions src).

    Returns a DataFrame with one row per observed cell (the predictor columns) and a normalized weight.
    """
    d = gss_binned.dropna(subset=PREDICTORS).copy()
    d["_w"] = survey_weights(d, "seed")
    seed = d.groupby(list(PREDICTORS), as_index=False)["_w"].sum()
    seed["_w"] /= seed["_w"].sum()
    return seed


def predict_cells(seed, logit, ols):
    """Attach pct_very_happy + happiness_index predictions to each seed cell."""
    seed = seed.copy()
    seed["pct_very"] = logit.predict(seed) * 100.0
    seed["index"] = ols.predict(seed)
    return seed


def estimate_state(gss_binned, acs_margins, places_health, *, fitted=None, rake_log=None):
    """Estimate every area that has both ACS margins and a PLACES health value. -> DataFrame.

    `fitted` = (seed, masks, w0, idx, pv, n_fit) to reuse the GSS fit across states (built if None).
    `rake_log`, if a list, collects each area's worst raked-margin miss (see margin_error).
    """
    if fitted is None:
        logit, ols, n_fit = fit_models(gss_binned)
        seed = predict_cells(build_seed(gss_binned), logit, ols)
        masks = precompute_masks({p: seed[p].to_numpy() for p in PREDICTORS})
        fitted = (seed, masks, seed["_w"].to_numpy(),
                  seed["index"].to_numpy(), seed["pct_very"].to_numpy(), n_fit)
    seed, masks, w0, idx, pv, n_fit = fitted
    rows = []
    for geoid, margin in acs_margins.items():
        h = places_health.get(geoid)
        if not h:
            continue
        m = dict(margin)
        m["health"] = {1.0: h["fraction"], 0.0: 1.0 - h["fraction"]}
        w = rake(masks, w0, m)
        if rake_log is not None:
            rake_log.append({"geoid": geoid, "max_margin_err": margin_error(masks, w, m)})
        rows.append({"geoid": geoid, "happiness_index": float(np.dot(w, idx)),
                     "pct_very_happy": float(np.dot(w, pv)), "adult_pop": h["adult_pop"]})
    return pd.DataFrame(rows), {"n_fit": n_fit, "n_cells": len(seed)}


def margin_error(masks, w, margins) -> float:
    """Largest |raked share - target| over every controlled margin level (0 = raking converged)."""
    worst = 0.0
    for pred, targets in margins.items():
        for level, target in targets.items():
            mask = masks[pred].get(level)
            if mask is not None:
                worst = max(worst, abs(float(w[mask].sum()) - target))
    return worst


# ----- M5: add the mental-health + smoking PLACES margins -----------------------------------------
# The two extra predictors live in disjoint GSS year-modules (no complete cases with the M4 set), so
# we GRAFT: estimate each one's coefficient on its OWN co-observed sample, add it to the M4 linear
# predictor, and extend the seed by conditional independence given health (P(extra | health) from the
# observed sub-sample). Honest about its limits: mental adds ~+0.013, smoking ~+0.004 (a level marker).
#
# The graft terms are CENTERED: M4 + coef * (extra - P(extra=1 | health)). M4 is fit without the
# extras, so its prediction for a cell already averages over the cell's mental distress and smoking;
# adding coef * extra on top counted their effect twice (about -3 points on the seed mean, more in
# fair/poor-health cells). Centered, each M4 cell averages back to its M4 prediction over its seed
# sub-cells (exactly for the index; on the logit scale for pct), and an area moves only where its
# raked share departs from the GSS share given health (plan.md §2.6, METHODOLOGY §2).
M5_EXTRA = ("mental_health", "smoker")


def _graft_deviation(seed, extra: str, cond) -> np.ndarray:
    """extra - P(extra=1 | health) per seed cell: the centered graft regressor."""
    return (seed[extra].to_numpy(dtype=float)
            - seed["health"].map(cond[extra]).to_numpy(dtype=float))


def fit_models_m5(gss_binned):
    """Return the M4 fits + grafted {extra: (logit_coef, ols_coef)} + their SEs + P(extra=1 | health).

    The grafts are fit like M4 (weighted, cluster-robust) on respondents with HAPPY, every M4
    predictor and the extra. P(extra=1 | health) is weighted like the seed it extends and uses every
    respondent with health and the extra, HAPPY or not (it describes predictors only)."""
    logit, ols, n_fit = fit_models(gss_binned)
    coef, bse, cond = {}, {}, {}
    for extra in M5_EXTRA:
        sub = _outcomes(gss_binned.dropna(subset=["happy", *PREDICTORS, extra]))
        lg, ol = _fit_weighted(sub, "very_happy", "score", f"{_FORMULA_RHS} + {extra}",
                               f"M5 {extra} graft")
        coef[extra] = (float(lg.params[extra]), float(ol.params[extra]))
        bse[extra] = (float(lg.bse[extra]), float(ol.bse[extra]))
        cobs = gss_binned.dropna(subset=["health", extra])
        w = survey_weights(cobs, f"P({extra} | health)")
        x, h = cobs[extra].to_numpy(dtype=float), cobs["health"].to_numpy(dtype=float)
        cond[extra] = {lvl: float(np.average(x[h == lvl], weights=w[h == lvl])) for lvl in (0.0, 1.0)}
    return logit, ols, coef, cond, bse, n_fit


def _draw_predictions(seed, logit, ols, coef, bse, cond, n_draws, rng_seed):
    """Monte-Carlo per-cell predictions over the fitted coefficient uncertainty (fixed seed cells).

    Returns (preds_pct, preds_idx) each (n_cells × n_draws): the M4 design × drawn coefficients +
    drawn graft coefficients × the centered graft regressors (_graft_deviation). Raking weights don't depend on coefficients, so a tract's CI is just
    w · preds-percentiles — cheap to evaluate per area."""
    import numpy as np
    from microhappiness._design import seed_design

    rng = np.random.default_rng(rng_seed)
    X = seed_design(logit, seed)
    assert list(ols.params.index) == list(logit.params.index), "OLS draws reuse the logit design"
    bL = rng.multivariate_normal(logit.params.to_numpy(), logit.cov_params().to_numpy(), n_draws)
    bO = rng.multivariate_normal(ols.params.to_numpy(), ols.cov_params().to_numpy(), n_draws)
    mh, sm = _graft_deviation(seed, "mental_health", cond), _graft_deviation(seed, "smoker", cond)
    gmL = rng.normal(coef["mental_health"][0], bse["mental_health"][0], n_draws)
    gsL = rng.normal(coef["smoker"][0], bse["smoker"][0], n_draws)
    gmO = rng.normal(coef["mental_health"][1], bse["mental_health"][1], n_draws)
    gsO = rng.normal(coef["smoker"][1], bse["smoker"][1], n_draws)
    lin = X @ bL.T + np.outer(mh, gmL) + np.outer(sm, gsL)
    preds_pct = 100.0 / (1.0 + np.exp(-lin))
    preds_idx = X @ bO.T + np.outer(mh, gmO) + np.outer(sm, gsO)
    return preds_pct, preds_idx


def build_seed_m5(gss_binned, logit, ols, coef, cond):
    """Extend the M4 seed with mental/smoking dimensions (cond. independent given health) + predictions.

    Graft terms are centered on P(extra=1 | health) (see the M5 comment above)."""
    base = build_seed(gss_binned)
    base["_lin"] = logit.predict(base, which="linear")   # M4 logit linear predictor
    base["_idx"] = ols.predict(base)                  # M4 index
    out = []
    for _, c in base.iterrows():
        h = c["health"]
        for mh in (0.0, 1.0):
            for sm in (0.0, 1.0):
                pm = cond["mental_health"][h] if mh == 1 else 1 - cond["mental_health"][h]
                ps = cond["smoker"][h] if sm == 1 else 1 - cond["smoker"][h]
                dm = mh - cond["mental_health"][h]          # centered graft regressors
                ds = sm - cond["smoker"][h]
                lin = c["_lin"] + coef["mental_health"][0] * dm + coef["smoker"][0] * ds
                idx = c["_idx"] + coef["mental_health"][1] * dm + coef["smoker"][1] * ds
                row = {p: c[p] for p in PREDICTORS}
                row.update(mental_health=mh, smoker=sm, _w=c["_w"] * pm * ps,
                           pct_very=100.0 / (1.0 + np.exp(-lin)), index=idx)
                out.append(row)
    return pd.DataFrame(out)


def fit_m5(gss_binned, *, n_draws=200, rng_seed=0):
    """Build the reusable M5 fit (seed masks + per-cell predictions + CI draw matrices) once, to share."""
    logit, ols, coef, cond, bse, n_fit = fit_models_m5(gss_binned)
    seed = build_seed_m5(gss_binned, logit, ols, coef, cond)
    masks = precompute_masks({p: seed[p].to_numpy() for p in (*PREDICTORS, *M5_EXTRA)})
    preds_pct, preds_idx = _draw_predictions(seed, logit, ols, coef, bse, cond, n_draws, rng_seed)
    return (masks, seed["_w"].to_numpy(), seed["index"].to_numpy(), seed["pct_very"].to_numpy(),
            n_fit, len(seed), coef, preds_pct, preds_idx)


def estimate_state_m5(gss_binned, acs_margins, places, *, fitted=None, rake_log=None):
    """M5 estimates + 90% CIs. `places` = {'GHLTH','MHLTH','CSMOKING'} of {geoid:{fraction,adult_pop}}."""
    masks, w0, ix, pv, n_fit, n_cells, coef, preds_pct, preds_idx = fitted or fit_m5(gss_binned)
    rows = []
    for geoid, margin in acs_margins.items():
        gh, mh, sm = (places["GHLTH"].get(geoid), places["MHLTH"].get(geoid), places["CSMOKING"].get(geoid))
        if not (gh and mh and sm):
            continue
        m = dict(margin)
        m["health"] = {1.0: gh["fraction"], 0.0: 1 - gh["fraction"]}
        m["mental_health"] = {1.0: mh["fraction"], 0.0: 1 - mh["fraction"]}
        m["smoker"] = {1.0: sm["fraction"], 0.0: 1 - sm["fraction"]}
        w = rake(masks, w0, m)
        if rake_log is not None:
            rake_log.append({"geoid": geoid, "max_margin_err": margin_error(masks, w, m)})
        ilo, ihi = np.percentile(w @ preds_idx, [5, 95])   # 90% CI over coefficient uncertainty
        plo, phi = np.percentile(w @ preds_pct, [5, 95])
        rows.append({"geoid": geoid,
                     "happiness_index": float(np.dot(w, ix)),
                     "happiness_index_lo": round(float(ilo), 2), "happiness_index_hi": round(float(ihi), 2),
                     "pct_very_happy": float(np.dot(w, pv)),
                     "pct_very_happy_lo": round(float(plo), 2), "pct_very_happy_hi": round(float(phi), 2),
                     "adult_pop": gh["adult_pop"]})
    return pd.DataFrame(rows), {"n_fit": n_fit, "n_cells": n_cells, "graft": coef}
