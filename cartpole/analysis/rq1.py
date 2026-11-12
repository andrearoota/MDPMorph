"""RQ1 (validity) analysis from data/funnel.csv (proposal section 6, plan C2).

  python analysis/rq1.py [--funnel data/funnel.csv]
  python analysis/rq1.py --agreement data/rq1/failure_coding.csv   # after both authors coded

Identical code (after normalisation) is counted once within the scope of each statistic: per run for
the per-run stage counts, per model x prompt configuration for validity rates and the regression.
Writes to data/rq1/:
  stage_counts.csv   per configuration and stage: unique candidates passing, mean and sd over runs
  validity.csv       per configuration: valid / unique, rate, Wilson 95% CI
  logit.txt          logistic regression of validity on model size and prompt, SEs clustered by run
  failure_coding.csv one row per failed unique candidate, columns for the two coders
  summary.md         the tables above plus the RQ1 negative rule (< 10% valid in every configuration)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import DATA_DIR, STAGES  # noqa: E402

CODE_COLS = ("code_A", "code_B", "resolved_code", "note")  # filled in by hand in the coding sheets
OUT_DIR = os.path.join(DATA_DIR, "rq1")


def dedupe(df: pd.DataFrame, scope: list[str]) -> pd.DataFrame:
    """Keep the first of each identical code within scope. Candidates without code (no code block
    extracted) are all distinct."""
    has_code = df["code_hash"].notna()
    first = df[has_code].sort_values(["run", "sample"]).drop_duplicates(scope + ["code_hash"])
    return pd.concat([first, df[~has_code]]).sort_values(["model", "prompt", "run", "sample"])


def load(path: str) -> pd.DataFrame:
    """All candidates; duplicates carry the funnel result of the copy that was evaluated."""
    df = pd.read_csv(path)
    for s in STAGES + ["valid"]:
        df[s] = df[s].fillna(False).astype(str).str.lower().eq("true")
    df["size"] = df["model"].str.extract(r"(\d+)").astype(float)
    return df


def stage_counts(df: pd.DataFrame) -> pd.DataFrame:
    df = dedupe(df, ["model", "prompt", "run"])
    per_run = df.groupby(["model", "prompt", "run"]).agg(unique=("id", "count"), **{s: (s, "sum") for s in STAGES})
    out = per_run.groupby(["model", "prompt"]).agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.round(2).reset_index()


def validity(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "prompt"]).agg(unique=("id", "count"), valid=("valid", "sum")).reset_index()
    lo, hi = proportion_confint(g["valid"], g["unique"], alpha=0.05, method="wilson")
    g["rate"], g["ci_low"], g["ci_high"] = g["valid"] / g["unique"], lo, hi
    return g.round(4)


def logit(df: pd.DataFrame) -> str:
    """valid ~ C(size) + C(prompt), cluster-robust SEs by (model, prompt, run). Skipped when the
    outcome has no variation or the fit separates perfectly."""
    import statsmodels.formula.api as smf

    if df["valid"].nunique() < 2:
        return f"Skipped: every unique candidate has valid = {bool(df['valid'].iloc[0])}."
    d = df.assign(y=df["valid"].astype(int), cluster=df["model"] + "_" + df["prompt"] + "_" + df["run"].astype(str))
    terms = [t for t, col in (("C(size)", "size"), ("C(prompt)", "prompt")) if d[col].nunique() > 1]
    if not terms:
        return "Skipped: only one configuration."
    n_clusters = d["cluster"].nunique()
    # Cluster-robust SEs need enough clusters; with few (e.g. a one-run pilot) they collapse to ~0
    clustered = n_clusters >= 10
    kw = {"cov_type": "cluster", "cov_kwds": {"groups": pd.factorize(d["cluster"])[0]}} if clustered else {}
    try:
        fit = smf.logit(f"y ~ {' + '.join(terms)}", d).fit(disp=False, **kw)
    except Exception as e:  # noqa: BLE001 - perfect separation, singular matrix, ...
        return f"Skipped: {type(e).__name__}: {e}"
    ci = np.exp(fit.conf_int())
    table = pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues})
    se = f"SEs clustered by run ({n_clusters} clusters)" if clustered else \
        f"ordinary SEs: only {n_clusters} run clusters, too few for cluster-robust SEs"
    return f"{fit.summary()}\n\nOdds ratios (95% CI, {se}):\n{table.round(4).to_string()}\n"


def write_coding_sheet(sheet: pd.DataFrame, path: str):
    """Write a manual-coding sheet (one row per `id`) with empty CODE_COLS for the two coders, keeping
    the codes already entered in an existing sheet at `path`."""
    old = pd.read_csv(path, dtype=str).set_index("id") if os.path.exists(path) else None
    for col in CODE_COLS:
        sheet[col] = sheet["id"].map(old[col]).fillna("") if old is not None and col in old else ""
    sheet.to_csv(path, index=False)


def coding_sheet(df: pd.DataFrame, path: str):
    failed = df[~df["valid"]][["id", "model", "prompt", "run", "sample", "fail_stage", "fail_reason"]].copy()
    write_coding_sheet(failed, path)


def agreement(path: str) -> str:
    d = pd.read_csv(path, dtype=str).fillna("")
    d = d[(d["code_A"] != "") & (d["code_B"] != "")]
    if d.empty:
        return "No rows coded by both authors yet."
    po = float((d["code_A"] == d["code_B"]).mean())
    cats = sorted(set(d["code_A"]) | set(d["code_B"]))
    pe = sum((d["code_A"] == c).mean() * (d["code_B"] == c).mean() for c in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return f"{len(d)} rows coded by both: agreement {po:.1%}, Cohen's kappa {kappa:.3f}; {int((d['code_A'] != d['code_B']).sum())} to resolve"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--funnel", default=os.path.join(DATA_DIR, "funnel.csv"))
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--agreement", help="coding sheet to compute inter-coder agreement on")
    args = parser.parse_args()
    if args.agreement:
        print(agreement(args.agreement))
        return

    os.makedirs(args.out, exist_ok=True)
    all_rows = load(args.funnel)
    df = dedupe(all_rows, ["model", "prompt"])  # per configuration: validity, regression, funnel totals
    counts, val, lg = stage_counts(all_rows), validity(df), logit(df)
    counts.to_csv(os.path.join(args.out, "stage_counts.csv"), index=False)
    val.to_csv(os.path.join(args.out, "validity.csv"), index=False)
    with open(os.path.join(args.out, "logit.txt"), "w", encoding="utf-8") as f:
        f.write(lg)
    coding_sheet(df, os.path.join(args.out, "failure_coding.csv"))

    negative = bool((val["rate"] < 0.10).all())
    funnel_totals = pd.DataFrame({s: [int(df[s].sum())] for s in STAGES}, index=["unique candidates passing"])
    summary = "\n\n".join([
        "# RQ1 validity",
        f"{len(all_rows)} candidates, {len(df)} unique per configuration ({args.funnel}).",
        "## Funnel (all configurations)\n\n" + funnel_totals.to_markdown(),
        "## Validity per configuration (Wilson 95% CI)\n\n" + val.to_markdown(index=False),
        "## Stage counts per run (mean, sd over runs)\n\n" + counts.to_markdown(index=False),
        "## Logistic regression\n\n```\n" + lg + "\n```",
        f"## Negative rule\n\nFewer than 10% valid in every configuration: **{'yes, RQ1 is negative' if negative else 'no'}**.",
    ])
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(val.to_string(index=False))
    print(f"RQ1 negative: {negative}  -> {args.out}")


if __name__ == "__main__":
    main()
