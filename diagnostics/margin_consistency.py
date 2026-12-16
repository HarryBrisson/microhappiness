"""National margin consistency: weighted GSS predictor shares vs the national ACS/PLACES margins.

  python -m diagnostics.margin_consistency                       # prints the table
  python -m diagnostics.margin_consistency --out margins.csv     # also writes it

Raking moves each area's seed onto its ACS/PLACES margins, so wherever the GSS share of a predictor
level differs from the national margin, the raked national mean differs from the GSS mean, and that
shows up in the calibration offset δ (plan.md §2.1, Phase 3 δ breakdown). This lists, per predictor
level:

- gss_fit_sample: weighted share in the fit sample (complete cases, the seed's population);
- gss_recent: weighted share among respondents with that predictor, in --recent years;
- national_margin: the national ACS/PLACES share. ACS counts are summed over every tract and passed
  through `acs._margins_from_frame`, so the margin definition is exactly the one the pipeline uses
  (e.g. married before/after §2.1). Health is PLACES GHLTH weighted by its adult_pop.

Unit caveats (binning.py UNIT NOTE): ACS married is per adult 18+, employment per person 16+,
lives_alone per adult 18+ in households, home_owner / income4 per household; GSS shares are per
adult 18+.
Reads the keyed ACS cache (fetches missing states; needs CENSUS_API_KEY) and the PLACES cache.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from microhappiness import acs
from microhappiness.binning import PREDICTORS, bin_gss
from microhappiness.estimate import survey_weights
from microhappiness.gss import GSS_COLUMNS, load_gss, recode_predictors
from microhappiness.places import fetch_measure
from microhappiness.run import STATES


def national_acs_margins(year: int = 2022) -> dict:
    key = acs.census_key()
    totals = sum(acs._get(year, acs._VARS, key, geography="tract", state=st)[acs._VARS].sum()
                 for st in STATES)
    return acs._margins_from_frame(pd.DataFrame([totals], index=["us"]))["us"]


def national_health(geography: str = "tract") -> dict:
    gh = fetch_measure("GHLTH", geography=geography)
    f = np.array([r["fraction"] for r in gh.values()])
    pop = np.array([r["adult_pop"] for r in gh.values()])
    p = float(np.average(f, weights=pop))
    return {1.0: p, 0.0: 1 - p}


def gss_shares(gss, sample) -> dict:
    out = {}
    for pred in PREDICTORS:
        d = sample.dropna(subset=[pred])
        w = survey_weights(d, f"GSS {pred} share")
        out[pred] = {lvl: float(w[(d[pred] == lvl).to_numpy()].sum() / w.sum())
                     for lvl in sorted(d[pred].unique(), key=str)}
    return out


def table(gss, recent=(2018, 2024), year: int = 2022) -> pd.DataFrame:
    fit = gss.dropna(subset=["happy", *PREDICTORS])
    fit_sh = gss_shares(gss, fit)
    recent_sh = gss_shares(gss, gss[gss["year"].between(*recent)])
    margins = {**national_acs_margins(year), "health": national_health()}
    rows = []
    for pred in PREDICTORS:
        for lvl, m in margins[pred].items():
            rows.append({"predictor": pred, "level": lvl, "gss_fit_sample": fit_sh[pred].get(lvl),
                         "gss_recent": recent_sh[pred].get(lvl), "national_margin": m})
    out = pd.DataFrame(rows)
    out["margin_minus_fit"] = out["national_margin"] - out["gss_fit_sample"]
    out["margin_minus_recent"] = out["national_margin"] - out["gss_recent"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gss", default="data/gss_cumulative.dta")
    ap.add_argument("--acs-year", type=int, default=2022)
    ap.add_argument("--recent", default="2018-2024", help="GSS years for the recent-share column")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.recent.split("-"))
    gss = bin_gss(recode_predictors(load_gss(args.gss, columns=GSS_COLUMNS)))
    out = table(gss, (lo, hi), args.acs_year)
    if args.out:
        out.to_csv(args.out, index=False)
    print(f"GSS recent = {lo}-{hi}; ACS {args.acs_year} 5-year (tracts summed); PLACES GHLTH tract")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
