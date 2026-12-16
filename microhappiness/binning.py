"""Shared binning so the GSS fit, the poststrat seed, and the ACS/PLACES margins use IDENTICAL bins.

v1 poststratification predictors (chosen for clean ACS + PLACES margins; a documented simplification
of M4 — drops the weak `education`, bins income into 4 brackets):
  married (2) · employment (3: employed/unemployed/nilf) · home_owner (2) · lives_alone (2) ·
  income4 (4 brackets) · health (2: fair-or-poor vs not)  -> 2·3·2·2·4·2 = 192 cells.

UNIT NOTE (v1 approximation; METHODOLOGY §4a): marital is per adult 18+, employment per person
16+, lives_alone per adult 18+ in a household (B09021, matching the GSS HOMPOP recode),
tenure/income are household-level, health is adult-level. v1 treats every margin as a proportion
of the adult population — an approximation for employment and tenure/income (household size
correlates with tenure/income); refine in v2.
"""

from __future__ import annotations

import numpy as np

PREDICTORS = ("married", "employment", "home_owner", "lives_alone", "income4", "health")
CATEGORICAL = ("employment",)  # the rest are already 0-indexed ints

# Identity poststrat dims — used ONLY by outcomes that explicitly allow identity (outcomes.py; the
# happiness models remain identity-free by policy). Bins chosen for clean ACS margins: age4 from
# B01001 adult cells, sex from B01001, race4 from B03002.
IDENTITY_PREDICTORS = ("age4", "sex", "race_ethnicity")
AGE4_CUTS = (35, 50, 65)  # 18-34 / 35-49 / 50-64 / 65+

# National household-income bracket percentile cut points (approx. US distribution) used to bin GSS
# income onto the same 4 brackets ACS publishes (<25k / 25-50k / 50-100k / 100k+).
INCOME_PCT_CUTS = (0.20, 0.43, 0.73)


def bin_gss(df):
    """Add the v1 binned predictor columns to an already-recoded GSS frame (see gss.recode_predictors)."""
    out = df.copy()
    # Missing MARITAL stays missing (dropped as an incomplete case), not "not married".
    out["married"] = (out["marital"] == "married").astype("float").where(out["marital"].notna())
    # employment already {employed, unemployed, nilf}; home_owner / lives_alone / health already 0/1.
    pct = out.groupby("year")["realinc"].rank(pct=True)
    out["income4"] = np.digitize(pct, INCOME_PCT_CUTS).astype("float")
    out.loc[pct.isna(), "income4"] = np.nan
    for col in ("home_owner", "lives_alone", "health"):
        if col in out:
            out[col] = out[col].astype("float")
    if "age" in out:
        age = out["age"].where(out["age"] >= 18)
        out["age4"] = np.digitize(age, AGE4_CUTS).astype("float")
        out.loc[age.isna(), "age4"] = np.nan
    return out
