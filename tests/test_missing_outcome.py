"""Acceptance: no respondent with missing HAPPY enters any fit (plan.md §1.4)."""

from __future__ import annotations

import numpy as np

from microhappiness.binning import PREDICTORS
from microhappiness.estimate import fit_models, fit_models_m5


def _with_missing_happy(d, n=300, seed=2):
    """Blank HAPPY on n respondents who DO have the graft variables, and make them all
    mental_health=1 / smoker=1 so that wrongly counting them as 'not very happy' moves the graft."""
    rng = np.random.default_rng(seed)
    d = d.copy()
    for extra in ("mental_health", "smoker"):
        rows = rng.choice(d.index[d[extra].notna()], n // 2, replace=False)
        d.loc[rows, "happy"] = np.nan
        d.loc[rows, extra] = 1.0
    return d


def test_grafts_ignore_missing_happy(gss_synth):
    d = _with_missing_happy(gss_synth)
    clean = d[d["happy"].notna()]
    _, _, coef_d, _, bse_d, _ = fit_models_m5(d)
    _, _, coef_c, _, bse_c, _ = fit_models_m5(clean)
    for extra in coef_d:
        np.testing.assert_allclose(coef_d[extra], coef_c[extra], rtol=1e-8)
        np.testing.assert_allclose(bse_d[extra], bse_c[extra], rtol=1e-8)


def test_m4_fit_sample_excludes_missing_happy(gss_synth):
    d = _with_missing_happy(gss_synth)
    logit, ols, n_fit = fit_models(d)
    expected = len(d.dropna(subset=["happy", *PREDICTORS]))
    assert n_fit == expected
    assert int(logit.nobs) == expected and int(ols.nobs) == expected
