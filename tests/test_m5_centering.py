"""M5 graft terms are centered on P(extra | health), so they don't count the extras twice (plan.md §2.6).

M4 is fit without mental health or smoking, so a cell's M4 prediction already averages over them.
Centered, the M5 sub-cells of each M4 cell average back to the M4 prediction (exactly for the index,
on the log-odds scale for pct), and the CI draws are centered the same way as the point estimate.
"""

from __future__ import annotations

import numpy as np

from microhappiness.binning import PREDICTORS
from microhappiness.estimate import (M5_EXTRA, _draw_predictions, build_seed, build_seed_m5,
                                     fit_models_m5, predict_cells)


def _seeds(gss):
    logit, ols, coef, cond, bse, _ = fit_models_m5(gss)
    m4 = predict_cells(build_seed(gss), logit, ols)
    m5 = build_seed_m5(gss, logit, ols, coef, cond)
    return logit, ols, coef, cond, bse, m4, m5


def _per_m4_cell(m5, values):
    """Seed-weighted mean of `values` over each M4 cell's M5 sub-cells."""
    d = m5.assign(_v=values * m5["_w"])
    g = d.groupby(list(PREDICTORS))[["_v", "_w"]].sum()
    return g["_v"] / g["_w"]


def test_m5_subcells_average_back_to_m4(gss_synth):
    _, _, _, _, _, m4, m5 = _seeds(gss_synth)
    m4 = m4.set_index(list(PREDICTORS))
    idx = _per_m4_cell(m5, m5["index"]).reindex(m4.index)
    np.testing.assert_allclose(idx, m4["index"], atol=1e-9)
    lin5 = np.log(m5["pct_very"] / (100 - m5["pct_very"]))
    lin4 = np.log(m4["pct_very"] / (100 - m4["pct_very"]))
    np.testing.assert_allclose(_per_m4_cell(m5, lin5).reindex(m4.index), lin4, atol=1e-9)


def test_seed_weights_carry_the_conditional_shares(gss_synth):
    """The centering uses the same P(extra | health) the seed weights are built from."""
    _, _, _, cond, _, _, m5 = _seeds(gss_synth)
    for extra in M5_EXTRA:
        for h in (0.0, 1.0):
            sub = m5[m5["health"] == h]
            share = float((sub["_w"] * sub[extra]).sum() / sub["_w"].sum())
            assert abs(share - cond[extra][h]) < 1e-12


def test_draws_are_centred_like_the_point_estimate(gss_synth):
    """With every SE at ~0, each draw equals the point prediction."""
    logit, ols, coef, cond, bse, _, m5 = _seeds(gss_synth)

    class _Pinned:  # the fit's params with a zero covariance
        def __init__(self, res):
            self._res, self.params = res, res.params

        def cov_params(self):
            return self._res.cov_params() * 0.0

        def __getattr__(self, name):
            return getattr(self._res, name)

    zero_bse = {k: (0.0, 0.0) for k in bse}
    pct, idx = _draw_predictions(m5, _Pinned(logit), _Pinned(ols), coef, zero_bse, cond,
                                 n_draws=3, rng_seed=0)
    np.testing.assert_allclose(idx, np.repeat(m5["index"].to_numpy()[:, None], 3, axis=1), atol=1e-8)
    np.testing.assert_allclose(pct, np.repeat(m5["pct_very"].to_numpy()[:, None], 3, axis=1), atol=1e-8)
