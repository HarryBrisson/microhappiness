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


def test_cluster_counts_match_the_gss_design():
    """cluster_id reproduces the documented design (plan.md §1.1), over all respondents per year.

    Catches a wrong key, e.g. clustering on vpsu alone (PSU codes repeat across strata) or
    dropping year (would merge clusters only if stratum codes repeated across years; they don't)."""
    from tests.conftest import GSS_PATH

    g = gss.load_gss(GSS_PATH, columns=("year", "vstrat", "vpsu"))
    g["cid"] = gss.cluster_id(g)
    per_year = g.groupby("year").agg(strata=("vstrat", "nunique"), clusters=("cid", "nunique"),
                                     no_design=("cid", lambda s: int(s.isna().sum())))
    expected = {2018: (78, 156), 2021: (9, 3563), 2022: (66, 132), 2024: (67, 134)}
    for year, (strata, clusters) in expected.items():
        assert tuple(per_year.loc[year, ["strata", "clusters"]]) == (strata, clusters), year
    # 1972-74 were quota samples with no design codes; every later year has them.
    assert (per_year.loc[[1972, 1973, 1974], "no_design"] > 0).all()
    assert (per_year.loc[per_year.index >= 1975, "no_design"] == 0).all()
    # Stratum codes are year-specific, so clusters never span years.
    assert g.dropna(subset=["vstrat"]).groupby("vstrat")["year"].nunique().max() == 1
    assert g["cid"].nunique() == per_year["clusters"].sum()


def test_fit_sample_has_no_missing_weights(fitted):
    d, _, _ = fitted
    assert d["wtssps"].notna().all() and (d["wtssps"] > 0).all()
