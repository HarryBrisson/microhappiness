"""Acceptance: ACS and GSS 'married' and 'lives_alone' mean the same thing; adult_pop is 18+
(plan.md §2.1, §2.2, §2.7).

New interface these tests assume (plan.md §2.2):
  places._acs_adult_pop(geoids) -> {geoid: 18+ population from ACS B01001}, used for the KY/PA
  rows backfilled from the 2023 PLACES release (which has no totalpop18plus).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from microhappiness import acs, places
from microhappiness.binning import bin_gss
from microhappiness.gss import recode_predictors
from tests.conftest import PLACES_CACHE

# ----- married ------------------------------------------------------------------------------------

SEPARATED = ["B12001_007E", "B12001_016E"]  # male / female separated (B12001 line numbers)


def test_acs_pull_includes_separated():
    assert set(SEPARATED) <= set(acs._VARS)


MARRIED_15_17 = ["B12002_020E", "B12002_051E", "B12002_113E", "B12002_144E"]
POP_15_17 = ["B01001_006E", "B01001_030E"]


def _married_share(**counts):
    row = {v: 100.0 for v in acs._VARS}  # every count 100 unless set below
    row.update({v: 0.0 for v in MARRIED_15_17 + POP_15_17})
    row.update({"B12001_001E": 1000.0, "B12001_004E": 300.0, "B12001_013E": 250.0,
                "B12001_007E": 20.0, "B12001_016E": 30.0, **counts})
    return acs._margins_from_frame(pd.DataFrame([row], index=["17031010100"]))["17031010100"]["married"]


def test_acs_married_excludes_separated():
    assert _married_share()[1.0] == pytest.approx((300 + 250 - 20 - 30) / 1000)


def test_acs_married_is_a_share_of_adults_18_plus():
    """B12001 is 15+; the 15-17 cells come off both sides (plan.md §2.1)."""
    m = _married_share(B01001_006E=40.0, B01001_030E=35.0, B12002_020E=1.0, B12002_051E=2.0,
                       B12002_113E=3.0, B12002_144E=4.0)
    assert m[1.0] == pytest.approx((300 + 250 - 20 - 30 - 10) / (1000 - 75))
    assert {*MARRIED_15_17, *POP_15_17} <= set(acs._VARS)


def _gss_rows(marital):
    n = len(marital)
    return pd.DataFrame({"year": 2000, "happy": 1, "marital": marital, "wrkstat": 1, "educ": 12,
                         "race": 1, "hispanic": 1, "realinc": np.linspace(1e4, 9e4, n),
                         "age": 40, "sex": 1})


def test_gss_separated_is_not_married():
    # GSS MARITAL: 1 married, 2 widowed, 3 divorced, 4 separated, 5 never married
    out = bin_gss(recode_predictors(_gss_rows([1, 2, 3, 4, 5])))
    assert out["married"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_gss_missing_marital_stays_missing():
    """Missing MARITAL must not become 'not married' (today it does: NaN == 'married' is False)."""
    out = bin_gss(recode_predictors(_gss_rows([1, np.nan, 5])))
    assert np.isnan(out["married"].iloc[1])


# ----- lives alone (plan.md §2.7) -----------------------------------------------------------------

def test_acs_lives_alone_is_a_share_of_adults():
    """Adults 18+ in households living alone / adults 18+ in households (B09021), not one-person
    households / households (B11001), which is about twice as large."""
    row = {v: 100.0 for v in acs._VARS}
    row.update({v: 0.0 for v in MARRIED_15_17 + POP_15_17})
    row.update({"B09021_001E": 2000.0, "B09021_002E": 300.0})
    m = acs._margins_from_frame(pd.DataFrame([row], index=["17031010100"]))["17031010100"]
    assert m["lives_alone"][1.0] == pytest.approx(300 / 2000)
    assert not {"B11001_001E", "B11001_008E"} & set(acs._VARS)


def test_gss_lives_alone_is_a_one_person_household():
    out = recode_predictors(_gss_rows([1, 1, 1, 1]).assign(hompop=[1, 2, 3, np.nan]))
    assert out["lives_alone"].tolist()[:3] == [1, 0, 0]
    assert pd.isna(out["lives_alone"].iloc[3])


@pytest.mark.parametrize("fetch", [lambda y: acs.fetch_acs_margins("17", year=y, key="unused"),
                                   lambda y: acs.fetch_acs_margins_sf(year=y)])
def test_years_without_b09021_fail_up_front(fetch, monkeypatch):
    monkeypatch.setattr(acs, "_get", lambda *a, **k: pytest.fail("fetched before the year check"))
    monkeypatch.setattr(acs, "_sf_table_path", lambda *a, **k: pytest.fail("fetched before the year check"))
    with pytest.raises(ValueError, match="B09021"):
        fetch(2014)


def test_first_b09021_year_is_accepted():
    acs.check_margin_year(acs.MIN_YEAR)


# ----- adult population ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, rows):
        self._body = json.dumps(rows).encode()

    def read(self):
        return self._body


def _fake_places(monkeypatch, tmp_path, primary_rows, fallback_rows):
    monkeypatch.setenv("MICROHAPPINESS_PLACES_CACHE", str(tmp_path))

    def urlopen(url, timeout=None):
        if places._TRACT_FALLBACK in url:
            st = "KY" if "stateabbr=KY" in url else "PA"
            return _FakeResponse([r for r in fallback_rows if r.pop("_st", st) == st])
        return _FakeResponse(primary_rows)

    monkeypatch.setattr(places, "urlopen", urlopen)


def test_primary_release_uses_18plus(monkeypatch, tmp_path):
    rows = [{"locationname": "17031010100", "data_value": "20.0",
             "totalpopulation": "4000", "totalpop18plus": "3100"}]
    _fake_places(monkeypatch, tmp_path, rows, [])
    out = places.fetch_measure("GHLTH", geography="zcta")
    assert out["17031010100"]["adult_pop"] == 3100.0


def test_select_requests_18plus(monkeypatch, tmp_path):
    urls = []
    monkeypatch.setenv("MICROHAPPINESS_PLACES_CACHE", str(tmp_path))
    monkeypatch.setattr(places, "urlopen", lambda url, timeout=None: urls.append(url) or _FakeResponse([]))
    places.fetch_measure("GHLTH", geography="zcta")
    assert all("totalpop18plus" in u for u in urls)


def test_backfilled_states_use_acs_adult_pop(monkeypatch, tmp_path):
    primary = [{"locationname": "17031010100", "data_value": "20.0",
                "totalpopulation": "4000", "totalpop18plus": "3100"}]
    fallback = [{"_st": "KY", "locationname": "21111000100", "data_value": "25.0",
                 "totalpopulation": "5000"},
                {"_st": "PA", "locationname": "42101000100", "data_value": "22.0",
                 "totalpopulation": "6000"}]
    _fake_places(monkeypatch, tmp_path, primary, fallback)
    monkeypatch.setattr(places, "_acs_adult_pop",
                        lambda geoids: {g: {"21111000100": 3800.0, "42101000100": 4700.0}[g]
                                        for g in geoids}, raising=False)
    out = places.fetch_measure("GHLTH", geography="tract")
    assert out["17031010100"]["adult_pop"] == 3100.0
    assert out["21111000100"]["adult_pop"] == 3800.0
    assert out["42101000100"]["adult_pop"] == 4700.0


@pytest.mark.places_cache
@pytest.mark.parametrize("geography", ["tract", "zcta"])
def test_national_adult_pop_is_adults_only(geography):
    """US 18+ population is ~260M (ACS 2022); all-ages is ~330M. Today the cache sums to ~328M.
    Refetch after the fix (delete data/places_cache/) before this can pass."""
    path = PLACES_CACHE / f"GHLTH_{geography}_us.json"
    if not path.exists():
        pytest.skip(f"needs {path}")
    total = sum(r["adult_pop"] for r in json.loads(path.read_text()).values())
    assert 240e6 < total < 280e6, f"adult_pop sums to {total / 1e6:.1f}M"
