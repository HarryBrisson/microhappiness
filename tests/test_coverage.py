"""Coverage: the production fit's 90% intervals contain the true coefficients about 90% of the time
under a clustered, unequal-probability design (plan.md §1.3).

The other variance tests check that the covariance is the cluster sandwich we chose; this one checks
that the choice is right. It draws repeated two-stage samples from one synthetic finite population
and counts how often `fit_models`' coefficient ± 1.645·SE contains the census (whole-population)
coefficient. The population has cluster random effects and predictors that vary between clusters,
and the within-cluster selection oversamples very happy respondents, so both ignoring the weights
and ignoring the clusters make intervals too narrow or off-centre. The test also checks that this
design has the power to show that: weighted fits with non-clustered robust SEs, and the old
unweighted iid fits, must cover clearly less.

Fixed seeds make it deterministic. About 40 s; skip with `pytest -m "not slow"`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from microhappiness.estimate import _FORMULA_RHS, fit_models

pytestmark = pytest.mark.slow

Z90 = 1.6448536  # the CI draws are normal, so the 90% interval is ± 1.645 SE
N_REPS = 300


def _population(seed=0, n_clusters=400, per_cluster=200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = np.repeat(np.arange(n_clusters), per_cluster)
    n = len(c)
    z = rng.normal(size=n_clusters)[c]               # cluster-level trait shared by the predictors
    effect = rng.normal(0, 1.0, n_clusters)[c]       # cluster random effect on happiness

    def bern(lin):
        return (rng.uniform(size=n) < 1 / (1 + np.exp(-lin))).astype(float)

    d = pd.DataFrame({
        "year": 2000, "vstrat": (c // 2 + 1).astype(float), "vpsu": (c % 2 + 1).astype(float),
        "married": bern(1.0 * z),
        "employment": np.where(rng.uniform(size=n) < 0.08 + 0.05 * (z < 0), "unemployed",
                               np.where(rng.uniform(size=n) < 0.33, "nilf", "employed")),
        "home_owner": bern(0.4 + 1.5 * z),
        "lives_alone": bern(np.full(n, -1.1)),
        "income4": np.clip(np.round(1.5 + 1.2 * z + rng.normal(0, 0.6, n)), 0, 3),
        "health": bern(-1.4 - 1.0 * z),
        "_cluster": c,
    })
    lin = (-0.9 + 0.6 * d["married"] - 0.5 * (d["employment"] == "unemployed")
           + 0.2 * (d["employment"] == "nilf") + 0.15 * d["home_owner"] - 0.1 * d["lives_alone"]
           - 0.1 * d["income4"] + 0.05 * d["income4"] ** 2 - 0.8 * d["health"] + effect)
    u = lin + rng.logistic(size=n)
    d["happy"] = np.select([u > 0.5, u > -1.5], [3.0, 2.0], 1.0)
    return d


def _with_outcomes(d):
    return d.assign(very_happy=(d["happy"] == 3).astype(int),
                    score=d["happy"].map({3: 100.0, 2: 50.0, 1: 0.0}))


def _census(pop):
    d = _with_outcomes(pop)
    logit = smf.glm(f"very_happy ~ {_FORMULA_RHS}", d, family=sm.families.Binomial()).fit()
    ols = smf.ols(f"score ~ {_FORMULA_RHS}", d).fit()
    return logit.params, ols.params


def _sample(pop, rng, n_clusters=60, per_cluster=25):
    """Two stages: clusters with probability proportional to a random size measure, then
    respondents within each cluster, oversampling health=1 and very happy (x2 each).
    wtssps = 1 / inclusion probability (first-order approximation for the pps stage)."""
    size = rng.uniform(0.5, 2.0, pop["_cluster"].max() + 1)
    p1 = size / size.sum()
    pi1 = np.minimum(1.0, n_clusters * p1)
    parts = []
    for k in rng.choice(len(p1), n_clusters, replace=False, p=p1):
        g = pop[pop["_cluster"] == k]
        a = np.where(g["health"] == 1, 2.0, 1.0) * np.where(g["happy"] == 3, 2.0, 1.0)
        rows = rng.choice(len(g), per_cluster, replace=False, p=a / a.sum())
        pi2 = np.minimum(1.0, per_cluster * a / a.sum())
        parts.append(g.iloc[rows].assign(wtssps=1 / (pi1[k] * pi2[rows])))
    return pd.concat(parts, ignore_index=True)


def _covers(res, truth):
    return (np.abs(res.params - truth) <= Z90 * res.bse).to_numpy()


@pytest.fixture(scope="module")
def coverage():
    pop = _population()
    true_logit, true_ols = _census(pop)
    rng = np.random.default_rng(1)
    hits = {k: [] for k in ("logit", "ols", "logit_hc1", "ols_hc1", "logit_old", "ols_old")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(N_REPS):
            s = _sample(pop, rng)
            logit, ols, _ = fit_models(s)                      # production: weighted + cluster
            hits["logit"].append(_covers(logit, true_logit))
            hits["ols"].append(_covers(ols, true_ols))
            d = _with_outcomes(s)
            w = d["wtssps"] / d["wtssps"].mean()
            f = f"very_happy ~ {_FORMULA_RHS}"
            g = f"score ~ {_FORMULA_RHS}"
            # weighted, robust but not clustered
            hits["logit_hc1"].append(_covers(smf.glm(f, d, family=sm.families.Binomial(),
                                                     var_weights=w).fit(cov_type="HC1"), true_logit))
            hits["ols_hc1"].append(_covers(smf.wls(g, d, weights=w).fit(cov_type="HC1"), true_ols))
            # the pre-fix code: unweighted, iid
            hits["logit_old"].append(_covers(smf.glm(f, d, family=sm.families.Binomial()).fit(),
                                             true_logit))
            hits["ols_old"].append(_covers(smf.ols(g, d).fit(), true_ols))
    return {k: np.mean(v, axis=0) for k, v in hits.items()}   # per-coefficient coverage


@pytest.mark.parametrize("model", ["logit", "ols"])
def test_production_intervals_reach_nominal_coverage(coverage, model):
    per_coef = coverage[model]
    # 60 clusters: CRV1 runs slightly under nominal (0.887 / 0.886 here), so allow 0.85-0.95.
    assert 0.85 <= per_coef.mean() <= 0.95, per_coef
    assert per_coef.min() >= 0.82, per_coef


@pytest.mark.parametrize("model", ["logit", "ols"])
def test_design_detects_ignored_clusters_and_weights(coverage, model):
    """Guards the test's power: if these failed, the design couldn't tell good SEs from bad ones."""
    good = coverage[model].mean()
    assert coverage[f"{model}_hc1"].mean() <= good - 0.03     # 0.841 / 0.831 here
    assert coverage[f"{model}_old"].mean() <= 0.80             # 0.773 / 0.750 here
