"""Shared fixtures for the plan.md acceptance-criteria tests.

Most tests run on a small synthetic GSS-like frame (already recoded + binned), so they need no data
files. Tests marked `gss` need data/gss_cumulative.dta; tests marked `places_cache` need the PLACES
cache in data/places_cache/. Both skip when the file is missing.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
GSS_PATH = REPO / "data" / "gss_cumulative.dta"
PLACES_CACHE = Path(os.environ.get("MICROHAPPINESS_PLACES_CACHE", REPO / "data" / "places_cache"))


def make_gss(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Synthetic binned GSS frame with the columns the fits, seed and target read.

    Design: 4 years x 3 strata x 2 PSUs (24 clusters) with a cluster-level random effect, so
    cluster-robust SEs differ from iid ones. Weights vary (0.3-3) so weighted != unweighted.
    mental_health is observed only in years 2000/2002 and smoker only in 2004/2006, mimicking the
    disjoint GSS modules the M5 grafts are fit on.
    """
    rng = np.random.default_rng(seed)
    years = np.array([2000, 2002, 2004, 2006])
    d = pd.DataFrame({
        "year": rng.choice(years, n),
        "vstrat": rng.integers(1, 4, n).astype(float),
        "vpsu": rng.integers(1, 3, n).astype(float),
        "wtssps": rng.uniform(0.3, 3.0, n),
        "married": rng.integers(0, 2, n).astype(float),
        "employment": rng.choice(["employed", "unemployed", "nilf"], n, p=[0.6, 0.08, 0.32]),
        "home_owner": rng.integers(0, 2, n).astype(float),
        "lives_alone": rng.integers(0, 2, n).astype(float),
        "income4": rng.integers(0, 4, n).astype(float),
        "health": (rng.uniform(size=n) < 0.2).astype(float),
    })
    d["mental_health"] = (rng.uniform(size=n) < 0.10 + 0.15 * d["health"]).astype(float)
    d["smoker"] = (rng.uniform(size=n) < 0.15 + 0.10 * d["health"]).astype(float)
    d.loc[~d["year"].isin([2000, 2002]), "mental_health"] = np.nan
    d.loc[~d["year"].isin([2004, 2006]), "smoker"] = np.nan

    cluster = d["year"].astype(str) + "_" + d["vstrat"].astype(str) + "_" + d["vpsu"].astype(str)
    effect = {c: rng.normal(0, 0.4) for c in cluster.unique()}
    lin = (-0.8 + 0.6 * d["married"] - 0.5 * (d["employment"] == "unemployed")
           + 0.15 * d["income4"] - 0.7 * d["health"] + 0.1 * d["home_owner"]
           - 0.1 * d["lives_alone"] + cluster.map(effect)
           - 0.5 * d["mental_health"].fillna(0) - 0.2 * d["smoker"].fillna(0))
    # Ordered outcome on the 3/2/1 scale (3 = very happy), as gss.recode_predictors produces.
    u = lin + rng.logistic(size=n)
    d["happy"] = np.select([u > 0.5, u > -1.5], [3.0, 2.0], 1.0)
    return d


def double_some(d: pd.DataFrame, frac: float = 0.2, seed: int = 1):
    """Return (weighted, duplicated): the same respondents, where a random subset either has its
    weight doubled or appears twice. A component that uses the weights correctly gives identical
    results on both."""
    rng = np.random.default_rng(seed)
    pick = rng.uniform(size=len(d)) < frac
    weighted = d.copy()
    weighted.loc[pick, "wtssps"] *= 2
    duplicated = pd.concat([d, d[pick]], ignore_index=True)
    return weighted, duplicated


@pytest.fixture
def gss_synth() -> pd.DataFrame:
    return make_gss()


@pytest.fixture(scope="session")
def gss_real():
    if not GSS_PATH.exists():
        pytest.skip(f"needs {GSS_PATH}")
    from microhappiness.binning import bin_gss
    from microhappiness.gss import GSS_COLUMNS, load_gss, recode_predictors

    return bin_gss(recode_predictors(load_gss(GSS_PATH, columns=GSS_COLUMNS)))
