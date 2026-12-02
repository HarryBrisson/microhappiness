"""Reference check: the production fits match R's `survey` package on the real GSS file (plan.md §1.3).

An independent implementation of the same design-based estimator: svyglm with ids = year x vstrat x
vpsu and weights = wtssps. Coefficients must agree, and our CRV1 SEs must equal R's times
sqrt((n-1)/(n-k)). See diagnostics/survey_reference.py for the reasoning and the stratified run.

Needs data/gss_cumulative.dta and Rscript with the survey package; skips otherwise. About 15 s.
"""

from __future__ import annotations

import numpy as np
import pytest

from diagnostics.survey_reference import compare, r_survey_available

pytestmark = [pytest.mark.gss, pytest.mark.r_survey,
              pytest.mark.skipif(not r_survey_available(), reason="needs Rscript with the survey package")]


@pytest.fixture(scope="module")
def comparison(gss_real):
    return compare(gss_real)


def test_every_term_is_compared(comparison):
    assert set(comparison["sample"]) == {"m4", "mental_health", "smoker"}
    assert comparison["in_r"].all(), comparison.loc[~comparison["in_r"], ["sample", "term"]]


def test_coefficients_match_r(comparison):
    np.testing.assert_allclose(comparison["estimate"], comparison["r_estimate_cluster"],
                               rtol=1e-5, atol=1e-5)


def test_cluster_ses_match_r_up_to_the_crv1_factor(comparison):
    np.testing.assert_allclose(comparison["se_ratio_vs_r_cluster"], 1.0, atol=1e-4)
