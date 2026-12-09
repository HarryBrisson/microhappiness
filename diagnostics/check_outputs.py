"""Output checks for one run, written to <out-dir>/check_outputs.json, for before/after comparisons.

  python -m diagnostics.check_outputs --out-dir data/baseline
  python -m diagnostics.check_outputs --out-dir data/baseline/il --geographies tract

`validate.py` has the checks but no entry point, and nothing calls `convergent_validity_depression`.
This runs them for the CSVs in --out-dir:

- convergent validity: tract estimates vs CDC PLACES diagnosed depression, which is held out of the
  model (tract only; expect a negative correlation);
- national trend: per-year modeled vs actual GSS very-happy rate, correlated over years, with and
  without the 2021/2024 web-mode waves. This depends on the fit, not on the CSVs, so it refits on
  --gss with the current code;
- per geography: CI-width distribution and the national population-weighted mean;
- per geography, if <out-dir>/ckpt_<geo>/ (or <out-dir>/ckpt for a single-geography run) exists:
  the calibration target and offsets from 06_published_values and the pre-calibration means from
  05_estimates_before_calibration.

The post-calibration national level is not checked: it equals the target by construction.

PLACES depression is fetched once and cached in data/places_cache/DEPRESSION_tract_us.json. Keep that
file when the rest of the PLACES cache is refetched, so before/after runs are compared against the
same depression data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from microhappiness.binning import bin_gss
from microhappiness.estimate import fit_models
from microhappiness.gss import GSS_COLUMNS, load_gss, recode_predictors
from microhappiness.places import fetch_measure
from microhappiness.validate import convergent_validity_depression, national_trend

METRICS = ("pct_very_happy", "happiness_index")
MODE_BREAK = (2021, 2024)


def ci_widths(df: pd.DataFrame) -> dict:
    out = {}
    for m in METRICS:
        lo, hi = f"{m}_lo", f"{m}_hi"
        if lo in df and hi in df:
            w = (df[hi] - df[lo]).dropna()
            out[m] = {q: round(float(w.quantile(p)), 3)
                      for q, p in (("p5", .05), ("median", .5), ("p95", .95))}
    return out


def popweighted_means(df: pd.DataFrame) -> dict:
    pop = df["adult_pop"].to_numpy(dtype=float)
    return {m: round(float(np.average(df[m], weights=pop)), 3) for m in METRICS if m in df}


def checkpoint_summary(ckpt: Path) -> dict | None:
    pub, pre = ckpt / "06_published_values.json", ckpt / "05_estimates_before_calibration.json"
    if not pub.exists():
        return None
    p = json.loads(pub.read_text())
    out = {"checkpoint_dir": str(ckpt), "target": p.get("target"),
           "calibration_offsets": p.get("calibration_offsets")}
    if pre.exists():
        out["before_calibration"] = json.loads(pre.read_text())
    return out


def trend(gss_path: str) -> dict:
    gss = bin_gss(recode_predictors(load_gss(gss_path, columns=GSS_COLUMNS)))
    logit, _ols, _n = fit_models(gss)
    df, r_all = national_trend(gss, logit)
    keep = df[~df["year"].isin(MODE_BREAK)]
    return {"pearson_all_years": r_all,
            "pearson_excl_mode_break": round(float(keep["actual"].corr(keep["modeled"])), 3),
            "mode_break_years": list(MODE_BREAK),
            "by_year": df.round(3).to_dict(orient="records")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="run output folder holding happiness_<geo>.csv")
    ap.add_argument("--geographies", default="tract,zcta")
    ap.add_argument("--gss", default="data/gss_cumulative.dta")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    geos = [g for g in args.geographies.split(",") if (out_dir / f"happiness_{g}.csv").exists()]
    if not geos:
        raise SystemExit(f"no happiness_<geo>.csv for {args.geographies} in {out_dir}")

    result: dict = {"out_dir": str(out_dir), "geographies": {}}
    for geo in geos:
        df = pd.read_csv(out_dir / f"happiness_{geo}.csv", dtype={"geoid": str})
        g = {"n_areas": int(len(df)), "adult_pop_total": float(df["adult_pop"].sum()),
             "popweighted_mean": popweighted_means(df), "ci_width": ci_widths(df)}
        ckpt = out_dir / f"ckpt_{geo}"
        if not ckpt.exists() and len(geos) == 1:
            ckpt = out_dir / "ckpt"
        g["checkpoint"] = checkpoint_summary(ckpt)
        if geo == "tract":
            g["convergent_validity_depression"] = convergent_validity_depression(
                df, fetch_measure("DEPRESSION", geography="tract"))
        result["geographies"][geo] = g
    result["national_trend"] = trend(args.gss)

    path = out_dir / "check_outputs.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    for geo, g in result["geographies"].items():
        cv = g.get("convergent_validity_depression") or {}
        ck = g["checkpoint"] or {}
        print(f"{geo}: {g['n_areas']} areas; offsets {ck.get('calibration_offsets')}; "
              f"median CI width {({m: v['median'] for m, v in g['ci_width'].items()})}"
              + (f"; r(index, depression) {cv.get('pearson_index_vs_depression')}, "
                 f"r(pct_very, depression) {cv.get('pearson_pct_very_vs_depression')}" if cv else ""))
    t = result["national_trend"]
    print(f"national trend r = {t['pearson_all_years']} all years, {t['pearson_excl_mode_break']} "
          f"excluding {MODE_BREAK} -> {path}")


if __name__ == "__main__":
    main()
