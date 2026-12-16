"""Acceptance: coefficient covariance is cluster-robust by year x stratum x PSU, and the MC draws
use it (plan.md §1.1, §1.3, §1.4).

New interface these tests assume (plan.md §1.1):
  gss.cluster_id(df) -> pd.Series, one id per unique (year, vstrat, vpsu); NaN if any part is missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from microhappiness import gss
from microhappiness.binning import PREDICTORS
from microhappiness.estimate import (_FORMULA_RHS, _draw_predictions, build_seed_m5, fit_models,
                                     fit_models_m5)


# ----- the cluster id ------------------------------------------------------------------------------

def test_design_columns_are_loaded():
    assert "vstrat" in gss.GSS_COLUMNS and "vpsu" in gss.GSS_COLUMNS


def test_cluster_id_distinguishes_year_stratum_psu():
    df = pd.DataFrame({"year": [2000, 2000, 2002, 2000, 2000],
                       "vstrat": [1.0, 1.0, 1.0, 2.0, 1.0],
                       "vpsu": [1.0, 1.0, 1.0, 1.0, 2.0]})
    ids = gss.cluster_id(df)
    assert ids.iloc[0] == ids.iloc[1]          # same year, stratum, PSU
    assert ids.iloc[:1].isin(ids.iloc[2:]).sum() == 0  # PSU 1 in another year/stratum is distinct
    assert ids.iloc[2:].nunique() == 3


def test_cluster_id_missing_design_is_missing():
    df = pd.DataFrame({"year": [2000, 2000], "vstrat": [1.0, np.nan], "vpsu": [1.0, 1.0]})
    assert gss.cluster_id(df).isna().tolist() == [False, True]


@pytest.mark.parametrize("col", ["vstrat", "vpsu"])
def test_fit_row_without_cluster_id_is_an_error(gss_synth, col):
    d = gss_synth.copy()
    d.loc[d.index[0], col] = np.nan
    with pytest.raises(ValueError):
        fit_models(d)


# ----- the fits ------------------------------------------------------------------------------------

def _n_clusters(d):
    fit = d.dropna(subset=["happy", *PREDICTORS])
    return fit.groupby(["year", "vstrat", "vpsu"]).ngroups


def test_m4_fits_use_cluster_covariance(gss_synth):
    logit, ols, _ = fit_models(gss_synth)
    for res in (logit, ols):
        assert res.cov_type == "cluster"
        assert res.n_groups == _n_clusters(gss_synth)


def _manual_crv1(res, kind):
    """Cluster sandwich (CRV1, small-sample corrected) computed by hand from the fitted model.

    statsmodels warns that robust covariance is 'not fully supported with var_weights'; this checks
    the numbers it returns are the weighted pseudo-likelihood sandwich we intend."""
    X, y = res.model.exog, res.model.endog
    w = res.model.var_weights if kind == "logit" else res.model.weights
    groups = np.asarray(res.cov_kwds["groups"])
    b = res.params.to_numpy()
    if kind == "logit":
        p = 1 / (1 + np.exp(-X @ b))
        score, hw = (w * (y - p))[:, None] * X, w * p * (1 - p)
    else:
        score, hw = (w * (y - X @ b))[:, None] * X, w
    H = (X * hw[:, None]).T @ X
    sums = pd.DataFrame(score).groupby(groups).sum().to_numpy()
    B = sums.T @ sums
    n, k, g = X.shape[0], X.shape[1], sums.shape[0]
    Hi = np.linalg.inv(H)
    return g / (g - 1) * (n - 1) / (n - k) * Hi @ B @ Hi


def test_cluster_covariance_matches_hand_computed_sandwich(gss_synth):
    logit, ols, _ = fit_models(gss_synth)
    np.testing.assert_allclose(logit.cov_params().to_numpy(), _manual_crv1(logit, "logit"), rtol=1e-6)
    np.testing.assert_allclose(ols.cov_params().to_numpy(), _manual_crv1(ols, "ols"), rtol=1e-6)


def test_graft_ses_are_design_based(gss_synth):
    """The graft SEs that feed the MC draws must be the weighted, cluster-robust ones."""
    _, _, coef, _, bse, _ = fit_models_m5(gss_synth)
    d = gss_synth.assign(very_happy=(gss_synth["happy"] == 3).astype(int),
                         score=gss_synth["happy"].map({3: 100.0, 2: 50.0, 1: 0.0}))
    for extra in coef:
        sub = d.dropna(subset=["happy", *PREDICTORS, extra])
        groups = gss.cluster_id(sub).to_numpy()
        lg = smf.glm(f"very_happy ~ {_FORMULA_RHS} + {extra}", data=sub, family=sm.families.Binomial(),
                     var_weights=sub["wtssps"]).fit(cov_type="cluster", cov_kwds={"groups": groups})
        ol = smf.wls(f"score ~ {_FORMULA_RHS} + {extra}", data=sub,
                     weights=sub["wtssps"]).fit(cov_type="cluster", cov_kwds={"groups": groups})
        assert bse[extra][0] == pytest.approx(float(lg.bse[extra]), rel=1e-6)
        assert bse[extra][1] == pytest.approx(float(ol.bse[extra]), rel=1e-6)


# ----- the Monte Carlo draws -----------------------------------------------------------------------

def test_mc_draw_spread_matches_fitted_covariance(gss_synth):
    """Per seed cell, the spread of the drawn linear predictor must equal x'Σx + graft variances,
    where Σ is the fit's (cluster-robust) cov_params() and each graft variance is bse² times the
    squared centered regressor (extra - P(extra | health))."""
    logit, ols, coef, cond, bse, _ = fit_models_m5(gss_synth)
    seed = build_seed_m5(gss_synth, logit, ols, coef, cond).iloc[::40].reset_index(drop=True)
    pct, idx = _draw_predictions(seed, logit, ols, coef, bse, cond, n_draws=20000, rng_seed=0)

    import patsy
    X = np.asarray(patsy.dmatrix(_FORMULA_RHS, seed, return_type="dataframe"))
    mh = seed["mental_health"].to_numpy() - seed["health"].map(cond["mental_health"]).to_numpy()
    smk = seed["smoker"].to_numpy() - seed["health"].map(cond["smoker"]).to_numpy()

    def expected_sd(res, j):
        cov = res.cov_params().to_numpy()
        quad = np.einsum("ij,jk,ik->i", X, cov, X)
        return np.sqrt(quad + mh ** 2 * bse["mental_health"][j] ** 2 + smk ** 2 * bse["smoker"][j] ** 2)

    lin = np.log(pct / (100.0 - pct))  # back to the logit scale
    np.testing.assert_allclose(lin.std(axis=1), expected_sd(logit, 0), rtol=0.03)
    np.testing.assert_allclose(idx.std(axis=1), expected_sd(ols, 1), rtol=0.03)
