"""Acceptance: the fit, seed, conditional shares and calibration target all use the same weights
and year normalisation (plan.md §1.2-1.5).

Each component is checked with the duplication test: doubling a respondent's weight must give the
same result as listing that respondent twice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microhappiness import calibrate
from microhappiness.estimate import build_seed, fit_models, fit_models_m5
from microhappiness.binning import PREDICTORS
from tests.conftest import double_some


def test_fit_coefficients_respect_weights(gss_synth):
    weighted, duplicated = double_some(gss_synth)
    lw, ow, _ = fit_models(weighted)
    ld, od, _ = fit_models(duplicated)
    np.testing.assert_allclose(lw.params.to_numpy(), ld.params.to_numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(ow.params.to_numpy(), od.params.to_numpy(), rtol=1e-6, atol=1e-8)


def test_fit_is_weighted(gss_synth):
    """Guard against the duplication test passing trivially: changing weights must move the fit."""
    flat = gss_synth.assign(wtssps=1.0)
    l1, _, _ = fit_models(gss_synth)
    l0, _, _ = fit_models(flat)
    assert not np.allclose(l1.params.to_numpy(), l0.params.to_numpy(), atol=1e-4)


def test_graft_coefficients_respect_weights(gss_synth):
    weighted, duplicated = double_some(gss_synth)
    _, _, coef_w, _, _, _ = fit_models_m5(weighted)
    _, _, coef_d, _, _, _ = fit_models_m5(duplicated)
    for extra in coef_w:
        np.testing.assert_allclose(coef_w[extra], coef_d[extra], rtol=1e-6, atol=1e-8)


def test_seed_respects_weights(gss_synth):
    weighted, duplicated = double_some(gss_synth)
    keys = list(PREDICTORS)
    sw = build_seed(weighted).set_index(keys)["_w"].sort_index()
    sd = build_seed(duplicated).set_index(keys)["_w"].sort_index()
    pd.testing.assert_series_equal(sw, sd, rtol=1e-10)


def test_conditional_shares_respect_weights(gss_synth):
    """cond[extra][health] = P(extra=1 | health) extends the weighted seed, so it must be weighted."""
    weighted, duplicated = double_some(gss_synth)
    _, _, _, cond_w, _, _ = fit_models_m5(weighted)
    _, _, _, cond_d, _, _ = fit_models_m5(duplicated)
    for extra in cond_w:
        for h in (0.0, 1.0):
            assert cond_w[extra][h] == pytest.approx(cond_d[extra][h], rel=1e-10)


def test_calibration_target_respects_weights(gss_synth):
    weighted, duplicated = double_some(gss_synth)
    tw, td = calibrate.gss_national(weighted), calibrate.gss_national(duplicated)
    for k in tw:
        assert tw[k] == pytest.approx(td[k], rel=1e-10)


def _blank_one_weight(d):
    d = d.copy()
    d.loc[d.index[0], "wtssps"] = np.nan  # row 0 is complete on every predictor
    return d


@pytest.mark.parametrize("component", [
    pytest.param(lambda d: fit_models(d), id="fit_models"),
    pytest.param(lambda d: fit_models_m5(d), id="fit_models_m5"),
    pytest.param(lambda d: build_seed(d), id="build_seed"),
    pytest.param(lambda d: calibrate.gss_national(d), id="gss_national"),
])
def test_missing_weight_is_an_error(gss_synth, component):
    """A missing weight must raise, not silently become weight 1 (plan.md §1.5)."""
    with pytest.raises(ValueError):
        component(_blank_one_weight(gss_synth))
