"""Acceptance checks on the real GSS file (skipped without data/gss_cumulative.dta)."""

from __future__ import annotations

import numpy as np
import pytest

from microhappiness import gss
from microhappiness.binning import PREDICTORS
from microhappiness.estimate import fit_models

pytestmark = pytest.mark.gss


@pytest.fixture(scope="module")
def fitted(gss_real):
    logit, ols, _ = fit_models(gss_real)
    return gss_real.dropna(subset=["happy", *PREDICTORS]), logit, ols


def test_weighted_predictions_reproduce_weighted_actual(fitted):
    """A weighted logit/OLS with an intercept reproduces the weighted outcome mean exactly (the
    score equation for the intercept). Closes the 29.35 vs 29.81 gap in plan.md §1.6."""
    d, logit, ols = fitted
    w = d["wtssps"].to_numpy(float)
    very = (d["happy"] == 3).to_numpy(float)
    score = d["happy"].map({3: 100.0, 2: 50.0, 1: 0.0}).to_numpy(float)
    assert np.average(logit.predict(d), weights=w) == pytest.approx(np.average(very, weights=w), abs=1e-8)
    assert np.average(ols.predict(d), weights=w) == pytest.approx(np.average(score, weights=w), abs=1e-6)


def test_every_fit_row_has_a_cluster_id(fitted):
    d, _, _ = fitted
    assert gss.cluster_id(d).notna().all()


def test_fit_sample_has_no_missing_weights(fitted):
    d, _, _ = fitted
    assert d["wtssps"].notna().all() and (d["wtssps"] > 0).all()
