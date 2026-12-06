"""Build the cleaned Lending Club dataset.

Usage:  python src/clean.py [raw_dir] [out_dir]
        defaults: data/raw  ->  data/

Reads the four LoanStats3*_securev1.csv files and writes:
  data/loans_clean.parquet   every loan (887k rows), cleaned, with `default`, `split`, `portfolio` columns.
                             `default` is a 12-month target: did the loan stop paying within 12 months of
                             issue? Every loan old enough to know counts, finished or not, so there is no
                             selection on loans that happened to finish by the snapshot.
                             Model-specific steps (filling blanks, capping, encoding) are NOT done here:
                             they are fitted on train only, in src/preprocess.py.
  data/sample.parquet        50k-row random sample for quick testing (small enough to commit)
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data")
# Target: bad = the loan ended badly AND its last payment came within HORIZON months of issue.
# A loan is labelled only if it is at least HORIZON + LAG months old at the snapshot, so a loan that
# stops paying in month 12 has had time to show up as late or charged off.
HORIZON = 12
LAG = 4
# Credit-bureau fields (tot_cur_bal, bc_util, num_*, mo_sin_* ...) start with loans issued Sep 2012.
BUREAU_START = "2012-09-01"  # labelled loans issued before this -> "pre_bureau" (no-bureau experiment only)
TEST_START = "2014-01-01"    # Sep 2012 - Dec 2013 -> train, Jan 2014 - last labelled month -> test
SEED = 42

BAD = {"Charged Off", "Default", "Late (31-120 days)",
       "Does not meet the credit policy. Status:Charged Off"}
LIVE = {"Current", "In Grace Period", "Late (16-30 days)"}   # still running -> the portfolio to score

DROP = [
    # IDs, free text, constant columns
    "member_id", "url", "desc", "title", "emp_title", "zip_code", "policy_code", "pymnt_plan",
    # duplicates of other columns (investor-share copies)
    "funded_amnt_inv", "out_prncp_inv", "total_pymnt_inv",
    # leak the outcome directly: total_pymnt = principal + interest + late fees + recoveries;
    # next_pymnt_d is blank once a loan is charged off; dates replaced by months_on_book
    "total_pymnt", "next_pymnt_d", "last_pymnt_d", "last_credit_pull_d",
    # raw FICO ranges replaced by last_fico_avg
    "last_fico_range_low", "last_fico_range_high",
]
MAX_MISSING = 0.95   # drop columns missing in more than 95% of rows (joint-application and *_il fields)


def load(raw: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(raw / "LoanStats3*_securev1.csv")))
    if not files:
        sys.exit(f"No LoanStats3*_securev1.csv files in {raw}")
    # first line is a prospectus note; footer lines ("Total amount funded...") have no loan_amnt
    df = pd.concat([pd.read_csv(f, skiprows=1, low_memory=False) for f in files], ignore_index=True)
    return df[df["loan_amnt"].notna()].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # snapshot date = latest payment / credit pull in the file
    last_pymnt = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y")
    snapshot = max(last_pymnt.max(), pd.to_datetime(df["last_credit_pull_d"], format="%b-%Y").max())

    df["id"] = df["id"].astype("int64")
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["term_months"] = df.pop("term").str.extract(r"(\d+)")[0].astype("int16")
    df["int_rate"] = df["int_rate"].str.rstrip("%").astype("float32")
    df["revol_util"] = df["revol_util"].str.rstrip("%").astype("float32")
    df["emp_length_yrs"] = (df.pop("emp_length").str.replace("< 1", "0", regex=False)
                            .str.extract(r"(\d+)")[0].astype("float32"))
    ecl = pd.to_datetime(df.pop("earliest_cr_line"), format="%b-%Y")
    df["credit_hist_months"] = ((df["issue_d"] - ecl).dt.days / 30.44).round().astype("float32")

    # 12-month target. Loans that never paid count as stopping at issue.
    stop = last_pymnt.fillna(df["issue_d"])
    went_bad_early = df["loan_status"].isin(BAD) & (stop < df["issue_d"] + pd.DateOffset(months=HORIZON))
    last_labelled = snapshot - pd.DateOffset(months=HORIZON + LAG)
    labelled = df["issue_d"] <= last_labelled
    df["default"] = went_bad_early.astype("float32").where(labelled)   # NaN = too new to know
    df["portfolio"] = df["loan_status"].isin(LIVE)          # live loans to score (risk-manager view)
    df["split"] = np.select(
        [~labelled, df["issue_d"] < BUREAU_START, df["issue_d"] < TEST_START],
        ["too_new", "pre_bureau", "train"], default="test")

    # merge tiny groups (228 loans OTHER/NONE/ANY; 423 "educational", which LC stopped offering)
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    df["purpose"] = df["purpose"].replace({"educational": "other"})
    df["credit_policy_fail"] = df["loan_status"].str.startswith("Does not meet")

    # engineered
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df["last_fico_avg"] = (df["last_fico_range_low"] + df["last_fico_range_high"]) / 2
    df.loc[df["last_fico_avg"] == 0, "last_fico_avg"] = np.nan   # 0 = no pull on record
    df["fico_drift"] = df["last_fico_avg"] - df["fico_avg"]
    inc = df["annual_inc"].replace(0, np.nan)
    df["loan_to_income"] = df["loan_amnt"] / inc
    df["installment_to_income"] = df["installment"] * 12 / inc
    # loan age AT THE SNAPSHOT for every loan (a function of the issue date only). Not a model feature:
    # it describes the live portfolio. (v2 ran it to the last payment, which leaked how loans ended.)
    df["months_on_book"] = ((snapshot - df["issue_d"]).dt.days / 30.44).round()
    df["pct_term_elapsed"] = (df["months_on_book"] / df["term_months"]).clip(upper=1)
    df["prncp_paid_pct"] = df["total_rec_prncp"] / df["funded_amnt"]
    df["late_fee_flag"] = df["total_rec_late_fee"] > 0

    miss = df.isna().mean()
    df = df.drop(columns=DROP + [c for c in miss[miss > MAX_MISSING].index if c not in DROP])

    # shrink: categories and float32
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if c not in ("split",):
            df[c] = df[c].astype("category")
    df["split"] = df["split"].astype("category")
    for c in df.select_dtypes(include="float64").columns:
        df[c] = df[c].astype("float32")
    df.attrs["snapshot"] = str(snapshot.date())
    df.attrs["last_labelled"] = str(last_labelled.date())
    return df.sort_values("issue_d").reset_index(drop=True)


def main() -> None:
    df = clean(load(RAW))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "loans_clean.parquet", compression="zstd", index=False)
    df.sample(50_000, random_state=SEED).to_parquet(OUT / "sample.parquet", compression="zstd", index=False)

    print(f"rows {len(df):,}  cols {df.shape[1]}  snapshot {df.attrs['snapshot']}  "
          f"labelled through {df.attrs['last_labelled']}")
    for s in ("train", "test"):
        part = df[df["split"] == s]
        print(s, "issued", part["issue_d"].min().date(), "to", part["issue_d"].max().date())
    print("bad rate by issue year:", df.groupby(df["issue_d"].dt.year)["default"].mean().round(3).to_dict())
    print(df.groupby("split", observed=True)["default"].agg(["size", "mean"]).rename(columns={"mean": "bad_rate"}))
    print("portfolio (live) loans:", int(df["portfolio"].sum()))
    for f in ("loans_clean.parquet", "sample.parquet"):
        print(f, f"{(OUT / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
