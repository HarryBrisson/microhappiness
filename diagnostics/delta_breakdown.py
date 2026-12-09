"""Where the calibration offset δ comes from: switch each Phase 1-2 fix on or off (plan.md Phase 3).

  python -m diagnostics.delta_breakdown                         # Illinois (FIPS 17), prints the table
  python -m diagnostics.delta_breakdown --out data/il_debug/delta_breakdown.csv

δ = T - (adult_pop-weighted mean of the pre-calibration area estimates), where T is the design-weighted
GSS national rate (calibrate.gss_national). For one state, δ also contains how that state differs from
the nation, so label the table with the state.

The committed code has only the fixed behavior, so the pre-fix behavior each switch restores is
re-implemented here, in this file, from the code before each fix (6069b99 for Phase 1, e5ca41d for
Phase 2). Two rows check that: BASELINE must reproduce the Phase 0 IL offsets (data/baseline/il) and
PRODUCTION the current pipeline's (`python -m microhappiness.run --states 17`). Point estimates
only: δ does not depend on the CI draws.

Switches (Config):
- weighted (Phase 1): wtssps in the M4 fit, the grafts and P(extra | health), with missing-HAPPY rows
  out of the logit graft. Off = the old unweighted fits (the seed and T were already weighted).
- married (§2.1): "15plus_with_sep" (old: B12001 married incl. separated over 15+; GSS missing MARITAL
  counted as unmarried), "sep" (separated excluded, missing stays missing), "18plus" (also 15-17
  removed).
- lives_alone (§2.7): "households" (old: B11001 one-person share of households) or "adults" (B09021).
- adult_pop (§2.2): "all_ages" (old PLACES totalpopulation, data/places_cache_baseline/) or "18plus".
  It only changes how areas are weighted in the mean, not any area's estimate.
- model: "m5" (production) or "m4" (no mental-health / smoking grafts or margins).
- target: "all" (production: every respondent with HAPPY, 1972-2024), "fit_sample" (the fit's complete
  cases) or "recent" (2018-2024).
- year_weights: "raw" (production: wtssps pooled as is) or "equal" (each year's wtssps rescaled to the
  same total, MR52 option (c)), applied to the fit, seed, P(extra | health) and T alike.
- graft (§2.6): "raw" (old: M4 + coef * extra, which counts the extras twice) or "centered"
  (production: M4 + coef * (extra - P(extra | health))).

`--areas DIR` also writes each configuration's per-area pre-calibration values.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from microhappiness import acs
from microhappiness import estimate as est
from microhappiness.binning import PREDICTORS, bin_gss
from microhappiness.calibrate import gss_national
from microhappiness.gss import GSS_COLUMNS, load_gss, recode_predictors
from microhappiness.places import fetch_measure
from microhappiness.poststratify import precompute_masks, rake

OLD_LIVES_ALONE = {"alone": "B11001_008E", "total": "B11001_001E"}
BASELINE_PLACES = Path("data/places_cache_baseline")


@dataclass(frozen=True)
class Config:
    weighted: bool = True
    married: str = "18plus"
    lives_alone: str = "adults"
    adult_pop: str = "18plus"
    model: str = "m5"
    target: str = "all"
    year_weights: str = "raw"
    graft: str = "centered"


PRODUCTION = Config()
BASELINE = Config(weighted=False, married="15plus_with_sep", lives_alone="households", adult_pop="all_ages",
                  graft="raw")

# (label, config). Cumulative steps go from BASELINE to PRODUCTION in plan order.
CUMULATIVE = [
    ("0 baseline (Phase 0 code)", BASELINE),
    ("1 + weighted fits (Phase 1)", replace(BASELINE, weighted=True)),
    ("2 + married excludes separated (§2.1)", replace(BASELINE, weighted=True, married="sep")),
    ("3 + married 18+ (§2.1)", replace(BASELINE, weighted=True, married="18plus")),
    ("4 + lives_alone per adult (§2.7)", replace(PRODUCTION, adult_pop="all_ages", graft="raw")),
    ("5 + adult_pop 18+ (§2.2)", replace(PRODUCTION, graft="raw")),
    ("6 + centered grafts (§2.6) = production", PRODUCTION),
]
ALONE = [
    ("weighted fits alone", replace(BASELINE, weighted=True)),
    ("married excludes separated alone", replace(BASELINE, married="sep")),
    ("married 18+ alone", replace(BASELINE, married="18plus")),
    ("lives_alone per adult alone", replace(BASELINE, lives_alone="adults")),
    ("adult_pop 18+ alone", replace(BASELINE, adult_pop="18plus")),
    ("centered grafts alone", replace(BASELINE, graft="centered")),
]
DIAGNOSTIC = [  # not adopted; each on top of production
    ("D1 T on the fit sample", replace(PRODUCTION, target="fit_sample")),
    ("D2 M4 instead of M5", replace(PRODUCTION, model="m4")),
    ("D3 T = 2018-2024", replace(PRODUCTION, target="recent")),
    ("D4 equal weight per year", replace(PRODUCTION, year_weights="equal")),
    ("D5 M4 and T on the fit sample", replace(PRODUCTION, model="m4", target="fit_sample")),
]


# ----- GSS side -----------------------------------------------------------------------------------

def gss_frame(recoded, cfg: Config) -> pd.DataFrame:
    g = bin_gss(recoded)
    if cfg.married == "15plus_with_sep":            # old bin_gss: NaN == "married" is False -> 0
        g["married"] = g["married"].fillna(0.0)
    if cfg.year_weights == "equal":
        tot = g.groupby("year")["wtssps"].transform("sum")
        g["wtssps"] = g["wtssps"] / tot * tot.groupby(g["year"]).first().mean()
    return g


def _fit_unweighted(gss):
    """The Phase 0 fits (6069b99): unweighted logit/OLS; grafts keep missing-HAPPY rows in the logit
    (very_happy = 0 there); P(extra | health) unweighted."""
    import statsmodels.formula.api as smf

    rhs = est._FORMULA_RHS
    d = est._outcomes(gss.dropna(subset=["happy", *PREDICTORS]))
    logit = smf.logit(f"very_happy ~ {rhs}", data=d).fit(disp=0)
    ols = smf.ols(f"score ~ {rhs}", data=d).fit()
    coef, cond = {}, {}
    all_rows = gss.copy()
    all_rows["very_happy"] = (all_rows["happy"] == 3).astype(int)
    all_rows["score"] = all_rows["happy"].map({3: 100.0, 2: 50.0, 1: 0.0})
    for extra in est.M5_EXTRA:
        sub = all_rows.dropna(subset=["very_happy", *PREDICTORS, extra])
        lg = smf.logit(f"very_happy ~ {rhs} + {extra}", data=sub).fit(disp=0)
        ol = smf.ols(f"score ~ {rhs} + {extra}", data=sub).fit()
        coef[extra] = (float(lg.params[extra]), float(ol.params[extra]))
        cobs = all_rows.dropna(subset=["health", extra])
        cond[extra] = {h: float(cobs.loc[cobs["health"] == h, extra].mean()) for h in (0.0, 1.0)}
    return logit, ols, coef, cond


def seed_cells(gss, cfg: Config) -> tuple[pd.DataFrame, tuple]:
    if cfg.weighted:
        logit, ols, coef, cond, _, _ = est.fit_models_m5(gss)
    else:
        logit, ols, coef, cond = _fit_unweighted(gss)
    if cfg.model == "m4":
        return est.predict_cells(est.build_seed(gss), logit, ols), PREDICTORS
    seed = est.build_seed_m5(gss, logit, ols, coef, cond)       # centered (production)
    if cfg.graft == "raw":                                      # undo the centering (pre-§2.6)
        lin = np.log(seed["pct_very"] / (100.0 - seed["pct_very"]))
        for extra, (c_logit, c_ols) in coef.items():
            expected = seed["health"].map(cond[extra])          # P(extra = 1 | health)
            lin = lin + c_logit * expected
            seed["index"] = seed["index"] + c_ols * expected
        seed["pct_very"] = 100.0 / (1.0 + np.exp(-lin))
    return seed, (*PREDICTORS, *est.M5_EXTRA)


def target(gss, cfg: Config) -> dict:
    if cfg.target == "fit_sample":
        return gss_national(gss.dropna(subset=["happy", *PREDICTORS]))
    if cfg.target == "recent":
        return gss_national(gss[gss["year"].between(2018, 2024)])
    return gss_national(gss)


# ----- area side ----------------------------------------------------------------------------------

def acs_frame(state: str, year: int = 2022) -> pd.DataFrame:
    """Every ACS count any switch needs, in one cached pull."""
    return acs._get(year, sorted({*acs._VARS, *OLD_LIVES_ALONE.values()}), acs.census_key(),
                    geography="tract", state=state)


def acs_margins(df: pd.DataFrame, cfg: Config) -> dict:
    out = acs._margins_from_frame(df)        # production married (18+) and lives_alone (B09021)
    for geoid, m in out.items():
        r = df.loc[geoid]
        if cfg.married != "18plus":
            married = sum(r[v] for v in acs.MARRIED)
            if cfg.married == "sep":
                married -= sum(r[v] for v in acs.SEPARATED)
            p = married / r["B12001_001E"]
            m["married"] = {1.0: p, 0.0: 1 - p}
        if cfg.lives_alone == "households":
            p = r[OLD_LIVES_ALONE["alone"]] / r[OLD_LIVES_ALONE["total"]]
            m["lives_alone"] = {1.0: p, 0.0: 1 - p}
    return out


def places_margins(cfg: Config) -> dict:
    places = {m: fetch_measure(m, geography="tract") for m in ("GHLTH", "MHLTH", "CSMOKING")}
    if cfg.adult_pop == "all_ages":         # the pre-§2.2 cache: adult_pop = totalpopulation
        old = json.loads((BASELINE_PLACES / "GHLTH_tract_us.json").read_text(encoding="utf-8"))
        places["GHLTH"] = {g: {**r, "adult_pop": old[g]["adult_pop"]}
                           for g, r in places["GHLTH"].items() if g in old}
    return places


# ----- one configuration --------------------------------------------------------------------------

def run(cfg: Config, recoded, acs_df, cache: dict, areas: dict | None = None) -> dict:
    gss = gss_frame(recoded, cfg)
    key = (cfg.weighted, cfg.married, cfg.model, cfg.year_weights, cfg.graft)
    if key not in cache:
        cache[key] = seed_cells(gss, cfg)
    seed, dims = cache[key]
    masks = precompute_masks({p: seed[p].to_numpy() for p in dims})
    w0, ix, pv = seed["_w"].to_numpy(), seed["index"].to_numpy(), seed["pct_very"].to_numpy()
    places = places_margins(cfg)
    rows, geoids = [], []
    for geoid, margin in acs_margins(acs_df, cfg).items():
        recs = {k: places[k].get(geoid) for k in places}
        if not all(recs.values()):
            continue
        m = dict(margin)
        m["health"] = {1.0: recs["GHLTH"]["fraction"], 0.0: 1 - recs["GHLTH"]["fraction"]}
        if cfg.model == "m5":
            m["mental_health"] = {1.0: recs["MHLTH"]["fraction"], 0.0: 1 - recs["MHLTH"]["fraction"]}
            m["smoker"] = {1.0: recs["CSMOKING"]["fraction"], 0.0: 1 - recs["CSMOKING"]["fraction"]}
        w = rake(masks, w0, m)
        rows.append((float(w @ pv), float(w @ ix), recs["GHLTH"]["adult_pop"]))
        geoids.append(geoid)
    a = np.array(rows)
    if areas is not None:
        areas[cfg] = pd.DataFrame(a, index=pd.Index(geoids, name="geoid"),
                                  columns=["pct_very_happy", "happiness_index", "adult_pop"])
    t = target(gss, cfg)
    mean_pv = float(np.average(a[:, 0], weights=a[:, 2]))
    mean_ix = float(np.average(a[:, 1], weights=a[:, 2]))
    return {"areas": len(a), "T_pct": t["pct_very_happy"], "mean_pct": mean_pv,
            "delta_pct": t["pct_very_happy"] - mean_pv, "T_index": t["happiness_index"],
            "mean_index": mean_ix, "delta_index": t["happiness_index"] - mean_ix}


def table(state: str = "17", gss_path: str = "data/gss_cumulative.dta",
          areas: dict | None = None) -> pd.DataFrame:
    recoded = recode_predictors(load_gss(gss_path, columns=GSS_COLUMNS))
    acs_df = acs_frame(state)
    cache: dict = {}
    out = []
    for group, rows in (("cumulative", CUMULATIVE), ("alone vs baseline", ALONE),
                        ("diagnostic vs production", DIAGNOSTIC)):
        for label, cfg in rows:
            out.append({"group": group, "step": label, **run(cfg, recoded, acs_df, cache, areas)})
            if areas is not None and cfg in areas:
                areas[label] = areas.pop(cfg)
    df = pd.DataFrame(out)
    base = df.iloc[0]
    prod = df[df["step"].str.endswith("= production")].iloc[0]
    df["change_pct"] = np.nan
    df["change_index"] = np.nan
    cum = df["group"] == "cumulative"
    df.loc[cum, "change_pct"] = df.loc[cum, "delta_pct"].diff()
    df.loc[cum, "change_index"] = df.loc[cum, "delta_index"].diff()
    for grp, ref in (("alone vs baseline", base), ("diagnostic vs production", prod)):
        sel = df["group"] == grp
        df.loc[sel, "change_pct"] = df.loc[sel, "delta_pct"] - ref["delta_pct"]
        df.loc[sel, "change_index"] = df.loc[sel, "delta_index"] - ref["delta_index"]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="17")
    ap.add_argument("--gss", default="data/gss_cumulative.dta")
    ap.add_argument("--out", default=None)
    ap.add_argument("--areas", default=None, help="directory for per-configuration area values")
    args = ap.parse_args()
    areas = {} if args.areas else None
    df = table(args.state, args.gss, areas)
    if areas:
        d = Path(args.areas)
        d.mkdir(parents=True, exist_ok=True)
        for label, frame in areas.items():
            name = label.split(" ")[0] if label[0] in "0123456789D" else label.replace(" ", "_")
            frame.to_csv(d / f"{name}.csv")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
    cols = ["step", "areas", "T_pct", "mean_pct", "delta_pct", "change_pct",
            "T_index", "mean_index", "delta_index", "change_index"]
    pd.set_option("display.width", 200)
    for grp, sub in df.groupby("group", sort=False):
        print(f"\n{grp} (state {args.state})")
        print(sub[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
