"""GSS microdata: load the cumulative datafile and recode predictors to match ACS categories.

The recodes are the contract between survey and census: a GSS `marital` category must mean the same
thing as the ACS B12001 bucket it'll be poststratified against. Keep these aligned with acs.py.

Source: GSS cumulative datafile 1972-present (https://gss.norc.org/get-the-data), Stata/SPSS. Or the
`gssr` R package. Public use; geography is region-only (which is *why* we model + poststratify).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

# GSS columns we pull (cumulative-file names, lowercased on load).
GSS_COLUMNS = (
    "year", "happy", "attend", "pray", "relig", "god", "reliten", "satfin", "trust",
    "socfrend", "socommun", "socbar", "fear", "life", "srcbelt",
    "marital", "age", "sex", "race", "hispanic",
    "wrkstat", "educ", "degree", "realinc", "income", "region",
    "health", "mntlhlth",           # self-rated health + poor-mental-health days (some years)
    "dwelown", "hompop", "childs", "hrs1",  # GNH domains: home ownership / household / kids / time
    "born", "vetyears", "physhlth", "smoke", "wrkslf", "prestg10",  # more ACS/PLACES-analog constructs
    "wtssps", "wtssall",
    "vstrat", "vpsu",               # sampling stratum + PSU, for design-based (cluster-robust) SEs
)

HAPPY_RECODE = {1: 3, 2: 2, 3: 1}  # GSS: 1=very,2=pretty,3=not too  ->  3/2/1 (higher = happier)

# GSS cumulative cross-sectional datafile (1972-present). The exact asset URL changes per release;
# override with MICROHAPPINESS_GSS_URL or just hand `download_gss` the current link / drop the file.
GSS_CUMULATIVE_URL = "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/GSS_stata.zip"


def download_gss(dest: str | Path = "data/gss_cumulative.dta", url: str | None = None) -> Path:
    """Fetch the GSS cumulative Stata file (zip or raw .dta) to `dest`. Idempotent."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = url or GSS_CUMULATIVE_URL
    blob = urlopen(Request(url, headers={"User-Agent": "microhappiness/0.0"}), timeout=600).read()
    if url.endswith(".zip") or blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".dta"))
            dest.write_bytes(zf.read(name))
    else:
        dest.write_bytes(blob)
    return dest


def load_gss(path: str | Path, columns: tuple[str, ...] | None = GSS_COLUMNS) -> pd.DataFrame:
    """Read the GSS cumulative .dta/.sav, keep only the columns we need, as RAW numeric codes.

    `convert_categoricals=False` is essential: it returns integer codes (which the recodes below
    expect) and skips value-label conversion — the GSS cumulative file has columns whose labels aren't
    pandas-categorical-safe, and reading only our columns sidesteps them entirely.
    """
    path = Path(path)
    want = [c.lower() for c in columns] if columns else None
    if path.suffix.lower() != ".dta":
        df = pd.read_spss(path)
        df.columns = [c.lower() for c in df.columns]
        return df[[c for c in (want or df.columns) if c in df.columns]].copy()
    # Discover available columns cheaply (header + 1 row), then read just the ones we want.
    with pd.read_stata(path, convert_categoricals=False, chunksize=1) as reader:
        available = [c.lower() for c in next(reader).columns]
    use = [c for c in (want or available) if c in available]
    df = pd.read_stata(path, columns=use, convert_categoricals=False)
    df.columns = [c.lower() for c in df.columns]
    return df


def cluster_id(df: pd.DataFrame) -> pd.Series:
    """Sampling-cluster id per respondent: one code per (year, vstrat, vpsu); NaN if any part is missing.

    GSS stratum codes are year-specific and PSU codes are only unique within a stratum, so a cluster is
    the triple. 1972-74 (quota samples) have no design codes; MR137 says strata and clustering are not
    used for those years. Codes are integers numbered within `df`, so they only identify clusters
    within the frame they were computed on.
    """
    parts = df[["year", "vstrat", "vpsu"]]
    ok = parts.notna().all(axis=1)
    ids = pd.Series(np.nan, index=df.index, dtype=float)
    if ok.any():
        codes, _ = pd.factorize(pd.MultiIndex.from_frame(parts[ok]))
        ids[ok] = codes
    return ids


def recode_predictors(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw GSS codes onto the ACS-aligned categories named in models.py.

    NOTE: bucket boundaries below are the design intent; verify exact GSS code values against the
    current cumulative codebook at build time (they are stable but worth confirming once).
    """
    out = df.copy()
    out["happy"] = out["happy"].map(HAPPY_RECODE)

    # Additional modeled outcomes (outcomes.py derives top-box shares from these raw ordinal codes):
    # ATTEND 0=never..8=more than once a week; PRAY 1=several times a day..6=never; RELIG 4=none;
    # SATFIN 1=satisfied..3=not at all; TRUST 1=can trust,2=can't be too careful,3=depends;
    # SOCFREND/SOCOMMUN/SOCBAR 1=almost daily..7=never.
    # FEAR 1=yes afraid to walk at night nearby, 2=no; SRCBELT 1=central city top-12 SMSA .. 6=rural
    # (through 2022; the belt anchors the density bridge in density.py); GOD 6=know God exists;
    # RELITEN 1=strong affiliation; LIFE 1=exciting,2=routine,3=dull.
    for col, lo, hi in (("attend", 0, 8), ("pray", 1, 6), ("relig", 1, 13), ("god", 1, 6),
                        ("reliten", 1, 4), ("satfin", 1, 3), ("trust", 1, 3), ("socfrend", 1, 7),
                        ("socommun", 1, 7), ("socbar", 1, 7), ("fear", 1, 2), ("life", 1, 3),
                        ("srcbelt", 1, 6)):
        if col in out:
            v = pd.to_numeric(out[col], errors="coerce")
            out[col] = v.where((v >= lo) & (v <= hi))

    # marital -> {married, prev_married, never_married}. "married" is MARITAL=1 only: separated (4)
    # goes to prev_married. The ACS side matches it: acs.MARRIED is B12001 "Now married" minus the
    # separated lines (acs.SEPARATED), i.e. married, not separated, in both. (B12001's universe is
    # 15+, GSS's 18+; not aligned.)
    out["marital"] = out["marital"].map({
        1: "married", 2: "prev_married", 3: "prev_married", 4: "prev_married", 5: "never_married",
    })
    # employment (WRKSTAT) -> {employed, unemployed, nilf} to match ACS B23025. The happiness signal
    # is *unemployment* (strongly negative), which full-time-vs-rest hid by lumping retirees/students.
    out["employment"] = out["wrkstat"].map({
        1: "employed", 2: "employed", 3: "employed",          # full/part-time, temp-not-working
        4: "unemployed",                                       # unemployed / laid off
        5: "nilf", 6: "nilf", 7: "nilf", 8: "nilf",            # retired, school, keeping house, other
    })
    # education -> years (EDUC is already 0-20); also a degree bucket for ACS B15003 crosswalk.
    out["education"] = out["educ"]
    # race/ethnicity -> {hispanic, white_nh, black_nh, other_nh} to match ACS B03002.
    out["race_ethnicity"] = _race_ethnicity(out)
    # income -> decile of REALINC within year (cross-sectional rank is the load-bearing signal).
    out["income"] = out.groupby("year")["realinc"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["sex"] = out["sex"].map({1: "male", 2: "female"})
    # self-rated health -> fair-or-poor binary, to align with PLACES GHLTH (1=excel..4=poor).
    if "health" in out:
        out["health"] = out["health"].map({1: 0, 2: 0, 3: 1, 4: 1})  # 1 = fair-or-poor
    # mental health -> >=14 poor-mental-health days, to align with PLACES MHLTH (asked some years only).
    # Preserve NaN where MNTLHLTH wasn't asked — otherwise those respondents look falsely "good".
    if "mntlhlth" in out:
        mh = pd.to_numeric(out["mntlhlth"], errors="coerce")
        out["mental_health"] = (mh >= 14).where(mh.notna()).astype("Int64")
    # GNH-domain candidates, each fittable in GSS AND reproducible locally (ACS):
    if "dwelown" in out:                                            # material wellbeing  <-> ACS B25003
        out["home_owner"] = out["dwelown"].map({1: 1, 2: 0, 3: 0}).astype("Int64")
    if "hompop" in out:                                            # social connectedness <-> ACS B09021
        hp = pd.to_numeric(out["hompop"], errors="coerce")
        out["lives_alone"] = (hp == 1).where(hp >= 1).astype("Int64")
    if "childs" in out:                                            # material/social      <-> ACS B09002
        ch = pd.to_numeric(out["childs"], errors="coerce")
        out["num_children"] = ch.where(ch <= 8)                    # GSS tops at "8 or more"; 9=NA
    if "hrs1" in out:                                              # time balance         <-> ACS B23022
        hr = pd.to_numeric(out["hrs1"], errors="coerce")
        out["hours_worked"] = hr.where((hr >= 0) & (hr <= 89))     # NaN for non-workers / DK
    # Further ACS/PLACES-analog constructs (for the full transparency catalog):
    if "born" in out:                                              # nativity             <-> ACS B05002
        out["us_born"] = out["born"].map({1: 1, 2: 0}).astype("Int64")
    if "vetyears" in out:                                          # veteran status       <-> ACS B21001
        vy = pd.to_numeric(out["vetyears"], errors="coerce")
        out["veteran"] = (vy > 1).where(vy.isin([1, 2, 3, 4])).astype("Int64")  # 1=none,2-4=served
    if "physhlth" in out:                                          # physical health      <-> PLACES PHLTH
        ph = pd.to_numeric(out["physhlth"], errors="coerce")
        out["poor_phys_health"] = (ph >= 14).where(ph.notna()).astype("Int64")
    if "smoke" in out:                                             # smoking              <-> PLACES CSMOKING
        out["smoker"] = out["smoke"].map({1: 1, 2: 0}).astype("Int64")
    if "wrkslf" in out:                                            # self-employment      <-> ACS B24080
        out["self_employed"] = out["wrkslf"].map({1: 1, 2: 0}).astype("Int64")
    if "prestg10" in out:                                          # occ. prestige        <-> ACS occupation
        pr = pd.to_numeric(out["prestg10"], errors="coerce")
        out["occ_prestige"] = pr.where(pr > 0)
    return out


def _race_ethnicity(df: pd.DataFrame) -> pd.Series:
    hisp = df.get("hispanic", pd.Series(1, index=df.index)) != 1  # HISPANIC==1 is "not hispanic"
    race = df["race"]  # 1=white, 2=black, 3=other
    out = pd.Series("other_nh", index=df.index)
    out[race == 1] = "white_nh"
    out[race == 2] = "black_nh"
    out[hisp] = "hispanic"
    return out
