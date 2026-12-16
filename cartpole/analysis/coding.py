"""Blind manual coding by two authors.

  python analysis/coding.py copy failures --coder A [--pilot]   # personal sheet for one coder
  python analysis/coding.py copy levels --coder B [--pilot]
  python analysis/coding.py merge failures                      # both personal sheets -> the shared sheet
  python analysis/coding.py merge levels

Sheets: `failures` = data/rq1/failure_coding.csv (why each invalid candidate failed, RQ1) and
`levels` = data/rq2/mr_classification.csv (single-step / multi-step / global of each valid MR, RQ2).

`copy` writes data/coding/<sheet>_<coder>[_pilot].csv: the context columns, the file to read, and two
empty columns `code` and `comment`. data/coding/ is not tracked by git, so neither coder sees the other's
codes. --pilot keeps 20 rows, the same for both coders (fixed seed).

`merge` reads data/coding/<sheet>_A.csv and _B.csv, checks that every row is coded, and writes code_A,
code_B and note ("A: ...  B: ...") into the shared sheet. Where the two codes agree it also fills
resolved_code; the rows left with an empty resolved_code are the disagreements to discuss. Afterwards:
python analysis/rq1.py --agreement <shared sheet>  (Cohen's kappa, before any resolution).
"""

import argparse
import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
SHEETS = {"failures": os.path.join(DATA, "rq1", "failure_coding.csv"),
          "levels": os.path.join(DATA, "rq2", "mr_classification.csv")}
LEVELS = {"single-step", "multi-step", "global"}
CODING_DIR = os.path.join(DATA, "coding")
PILOT_ROWS = 20


def read(path: str) -> pd.DataFrame:
    """Read a sheet that may have been saved by Excel (BOM, ';' separator in some locales)."""
    return pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig").fillna("")


def candidate_base(row) -> str:
    return f"data/candidates/{row['model']}/{row['prompt']}/run{row['run']}/c{row['sample']}"


def pilot(df: pd.DataFrame, sheet: str) -> pd.DataFrame:
    """PILOT_ROWS rows spread over the failure stages (failures) or over distinct profiles (levels)."""
    if sheet == "levels":
        return df.drop_duplicates("profile").sample(PILOT_ROWS, random_state=0).sort_index()
    share = df["fail_stage"].value_counts(normalize=True)
    n = (share * PILOT_ROWS).round().clip(lower=1).astype(int)
    rows = [df[df["fail_stage"] == s].sample(min(k, (df["fail_stage"] == s).sum()), random_state=0)
            for s, k in n.items()]
    return pd.concat(rows).sort_index().head(PILOT_ROWS)


def personal_sheet(sheet: str, is_pilot: bool) -> pd.DataFrame:
    """The shared sheet without the coding columns, plus the files to read and empty code / comment."""
    df = read(SHEETS[sheet])
    if sheet == "failures":
        base = df.apply(candidate_base, axis=1)
        df["code_file"] = [b + ".py" if s != "extracted" else "" for b, s in zip(base, df["fail_stage"])]
        df["reply_file"] = base + ".json"  # reply with the thinking trace
        tau = read(os.path.join(DATA, "funnel.csv")).set_index("id")["tau"]
        df["tau"] = df["id"].map(tau)
    df = df.drop(columns=["code_A", "code_B", "resolved_code", "note"])
    if is_pilot:
        df = pilot(df, sheet)
    df["code"], df["comment"] = "", ""
    return df


def write_new(df: pd.DataFrame, out: str):
    if os.path.exists(out):
        sys.exit(f"{out} exists; delete it first if you really want a fresh copy (its codes would be lost)")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")  # BOM: Excel then opens it as UTF-8
    print(f"{len(df)} rows -> {out}")


def copy(sheet: str, coder: str, is_pilot: bool):
    write_new(personal_sheet(sheet, is_pilot), os.path.join(CODING_DIR, f"{sheet}_{coder}{'_pilot' if is_pilot else ''}.csv"))


def merge(sheet: str, force: bool):
    shared = read(SHEETS[sheet])
    coded = {}
    for coder in ("A", "B"):
        path = os.path.join(CODING_DIR, f"{sheet}_{coder}.csv")
        d = read(path).set_index("id")
        missing = sorted(set(shared["id"]) - set(d.index))
        empty = d.index[d["code"].str.strip() == ""].tolist()
        if missing or empty:
            sys.exit(f"{path}: {len(missing)} rows missing, {len(empty)} rows without a code "
                     f"(first: {(missing + empty)[:3]})")
        if sheet == "levels":
            bad = d.index[~d["code"].str.strip().isin(LEVELS)].tolist()
            if bad:
                sys.exit(f"{path}: codes must be one of {sorted(LEVELS)}; check {bad[:3]}")
        coded[coder] = d
    if not force and (shared["code_A"].ne("") | shared["code_B"].ne("")).any():
        sys.exit("The shared sheet already has codes; rerun with --force to overwrite them.")
    a = shared["id"].map(coded["A"]["code"].str.strip())
    b = shared["id"].map(coded["B"]["code"].str.strip())
    shared["code_A"], shared["code_B"] = a, b
    shared["resolved_code"] = a.where(a == b, "")
    notes = [" ".join(f"{c}: {t}" for c, t in (("A", ca), ("B", cb)) if t)
             for ca, cb in zip(shared["id"].map(coded["A"]["comment"]), shared["id"].map(coded["B"]["comment"]))]
    shared["note"] = notes
    shared.to_csv(SHEETS[sheet], index=False)
    print(f"{len(shared)} rows merged into {SHEETS[sheet]}: {int((a == b).sum())} agree, "
          f"{int((a != b).sum())} to resolve (empty resolved_code)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("copy")
    c.add_argument("sheet", choices=SHEETS)
    c.add_argument("--coder", required=True, choices=["A", "B"])
    c.add_argument("--pilot", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("sheet", choices=SHEETS)
    m.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.command == "copy":
        copy(args.sheet, args.coder, args.pilot)
    else:
        merge(args.sheet, args.force)


if __name__ == "__main__":
    main()
