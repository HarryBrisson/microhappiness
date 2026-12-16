"""Check the production fits against an independent survey package: R's `survey` (svyglm).

  python -m diagnostics.survey_reference                     # prints the comparison
  python -m diagnostics.survey_reference --out ref.csv       # also writes it

Needs Rscript with the `survey` package (install.packages("survey")); tested with survey 4.4-2.

For the M4 fit and both M5 grafts, it fits the same weighted models in R twice:
- cluster only (ids = year x vstrat x vpsu, weights = wtssps): the design statsmodels uses. The
  coefficients must match ours, and our CRV1 SEs must equal R's times sqrt((n-1)/(n-k)), the one
  small-sample factor CRV1 adds (both apply g/(g-1); the PSU score totals sum to zero at the
  estimate, so survey's centering changes nothing without strata).
- stratified (strata = vstrat, ids = vpsu, nest = TRUE): how GSS computes design-based SEs
  (MR137: svyset [pweight=wtssps], strata(vstrat) psu(vpsu)). The ratio of our SEs to these shows
  how conservative ignoring the strata is (plan.md §1.1). Strata with a single sampled PSU use
  survey.lonely.psu = "adjust" (GSS's example uses Stata's singleunit(scaled), which is similar).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from microhappiness.binning import PREDICTORS
from microhappiness.estimate import M5_EXTRA, _FORMULA_RHS, _fit_weighted, _outcomes
from microhappiness.gss import cluster_id

# R term name -> statsmodels/patsy term name (R's factor reference level is also "employed").
_R_TERMS = {"(Intercept)": "Intercept", "employmentnilf": "C(employment)[T.nilf]",
            "employmentunemployed": "C(employment)[T.unemployed]", "I(income4^2)": "I(income4 ** 2)"}

_R_SCRIPT = r"""
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu = "adjust")
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
rhs <- "married + employment + home_owner + lives_alone + income4 + I(income4^2) + health"
out <- list()
for (name in strsplit(args[2], ",")[[1]]) {
  d <- read.csv(file.path(dir, paste0(name, ".csv")))
  d$employment <- factor(d$employment, levels = c("employed", "nilf", "unemployed"))
  extra <- if (name == "m4") "" else paste0(" + ", name)
  # A factor with one observed level (the mental-health module asks only employed respondents)
  # has no contrasts; statsmodels keeps all-zero dummy columns instead, which are compared as absent.
  terms <- rhs
  if (nlevels(droplevels(d$employment)) < 2) terms <- sub("employment \\+ ", "", terms)
  designs <- list(
    cluster = svydesign(ids = ~cid, weights = ~wtssps, data = d),
    stratified = svydesign(ids = ~vpsu, strata = ~stratum, weights = ~wtssps, nest = TRUE, data = d))
  for (dn in names(designs)) {
    for (m in c("logit", "ols")) {
      f <- as.formula(paste(if (m == "logit") "very_happy" else "score", "~", terms, extra))
      fam <- if (m == "logit") quasibinomial() else gaussian()
      fit <- svyglm(f, design = designs[[dn]], family = fam)
      out[[length(out) + 1]] <- data.frame(sample = name, model = m, design = dn,
                                           term = names(coef(fit)), estimate = unname(coef(fit)),
                                           se = unname(sqrt(diag(vcov(fit)))))
    }
  }
}
write.csv(do.call(rbind, out), file.path(dir, "r_results.csv"), row.names = FALSE)
"""


def r_survey_available(rscript: str = "Rscript") -> bool:
    if shutil.which(rscript) is None:
        return False
    ok = subprocess.run([rscript, "-e", 'quit(status = !requireNamespace("survey", quietly = TRUE))'],
                        capture_output=True)
    return ok.returncode == 0


def _samples(gss_binned) -> dict:
    out = {"m4": (gss_binned.dropna(subset=["happy", *PREDICTORS]), _FORMULA_RHS)}
    for extra in M5_EXTRA:
        out[extra] = (gss_binned.dropna(subset=["happy", *PREDICTORS, extra]),
                      f"{_FORMULA_RHS} + {extra}")
    return {k: (_outcomes(d), rhs) for k, (d, rhs) in out.items()}


def compare(gss_binned, rscript: str = "Rscript") -> pd.DataFrame:
    """One row per (sample, model, term): our estimate and SE, R's under both designs, and ratios."""
    samples = _samples(gss_binned)
    ours = []
    for name, (d, rhs) in samples.items():
        logit, ols = _fit_weighted(d, "very_happy", "score", rhs, name)
        for model, res in (("logit", logit), ("ols", ols)):
            n, k = len(d), len(res.params)
            for term in res.params.index:
                ours.append({"sample": name, "model": model, "term": term, "n": n, "k": k,
                             "n_clusters": int(res.n_groups),
                             "estimate": float(res.params[term]), "se": float(res.bse[term])})
    ours = pd.DataFrame(ours)

    with tempfile.TemporaryDirectory() as tmp:
        cols = ["very_happy", "score", *PREDICTORS, *M5_EXTRA, "wtssps", "vpsu"]
        for name, (d, _) in samples.items():
            d = d.assign(cid=cluster_id(d).astype(int),
                         # vstrat codes are already unique across years; keep year in the key anyway
                         stratum=pd.factorize(pd.MultiIndex.from_frame(d[["year", "vstrat"]]))[0] + 1)
            d[[c for c in cols if c in d] + ["cid", "stratum"]].to_csv(Path(tmp) / f"{name}.csv", index=False)
        script = Path(tmp) / "fit.R"
        script.write_text(_R_SCRIPT)
        run = subprocess.run([rscript, str(script), tmp, ",".join(samples)], capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"Rscript failed:\n{run.stderr}")
        r = pd.read_csv(Path(tmp) / "r_results.csv")

    r["term"] = r["term"].map(lambda t: _R_TERMS.get(t, t))
    r = r.pivot_table(index=["sample", "model", "term"], columns="design", values=["estimate", "se"])
    r.columns = [f"r_{v}_{dsn}" for v, dsn in r.columns]
    out = ours.merge(r.reset_index(), on=["sample", "model", "term"], how="left", validate="1:1")
    # Terms R dropped (single-level factor): statsmodels' all-zero columns, not estimated in R.
    out["in_r"] = out["r_estimate_cluster"].notna()
    out["crv1_factor"] = np.sqrt((out["n"] - 1) / (out["n"] - out["k"]))
    out["se_ratio_vs_r_cluster"] = out["se"] / (out["r_se_cluster"] * out["crv1_factor"])
    out["se_ratio_vs_r_stratified"] = out["se"] / out["r_se_stratified"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gss", default="data/gss_cumulative.dta")
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--out", default=None, help="write the full comparison to this CSV")
    args = ap.parse_args()
    if not r_survey_available(args.rscript):
        raise SystemExit("needs Rscript with the survey package: install.packages('survey')")

    from microhappiness.binning import bin_gss
    from microhappiness.gss import GSS_COLUMNS, load_gss, recode_predictors

    gss = bin_gss(recode_predictors(load_gss(args.gss, columns=GSS_COLUMNS)))
    out = compare(gss, args.rscript)
    if args.out:
        out.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    dropped = out[~out["in_r"]]
    if len(dropped):
        print("not estimable in R (single-level factor in that sample); statsmodels values:")
        print(dropped[["sample", "model", "term", "estimate", "se"]].to_string(index=False), "\n")
    out = out[out["in_r"]]
    print(out[["sample", "model", "term", "estimate", "r_estimate_cluster", "se", "r_se_cluster",
               "se_ratio_vs_r_cluster", "r_se_stratified", "se_ratio_vs_r_stratified"]]
          .round(4).to_string(index=False))
    print("\nmax |estimate - R cluster estimate|:",
          f"{(out['estimate'] - out['r_estimate_cluster']).abs().max():.2e}")
    print("SE / (R cluster SE x CRV1 factor): "
          f"{out['se_ratio_vs_r_cluster'].min():.6f}-{out['se_ratio_vs_r_cluster'].max():.6f}")
    summary = out.groupby(["sample", "model"])["se_ratio_vs_r_stratified"].agg(["min", "median", "max"])
    print("\nSE / R stratified SE (how conservative ignoring strata is):")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
