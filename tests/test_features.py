"""Guards against the leaks found in data-v2. Run: python -m pytest tests"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.features import AGE, BUREAU, FICO, IN_LIFE, LC_GRADE, LGD_ONLY, model_a, no_bureau

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample.parquet"
ALL_SETS = [model_a(f, g) for f in (True, False) for g in (True, False)] + [no_bureau()]


@pytest.mark.parametrize("cols", ALL_SETS)
def test_no_outcome_columns_in_any_feature_set(cols):
    assert not set(cols) & set(AGE + IN_LIFE + LGD_ONLY + ["default", "loan_status", "split"])


def test_no_grade_set_has_no_price():
    cols = model_a(with_grade=False)
    assert not set(cols) & set(LC_GRADE)
    # installment_to_income / loan_to_income = annuity factor = the interest rate
    assert not {"installment_to_income", "loan_to_income"} <= set(cols)


def test_no_fico_set_has_no_fico():
    assert not set(model_a(with_fico=False)) & set(FICO + ["last_fico_avg", "fico_drift"])


def test_no_bureau_set():
    assert not set(no_bureau()) & set(BUREAU)


needs_data = pytest.mark.skipif(not SAMPLE.exists(), reason="data/sample.parquet not present")


@needs_data
def test_target_is_12_month_and_has_no_selection():
    df = pd.read_parquet(SAMPLE)
    assert set(df["split"].astype(str)) <= {"train", "test", "pre_bureau", "too_new"}
    assert df.loc[df["split"] == "too_new", "default"].isna().all()
    lab = df[df["split"].isin(["train", "test"])]
    assert lab["default"].notna().all()
    # every loan in a labelled cohort counts, including ones still running
    assert lab["portfolio"].any()
    rates = lab.groupby(lab["issue_d"].dt.year)["default"].mean()
    assert rates.max() - rates.min() < 0.02, rates


@needs_data
def test_no_single_feature_gives_away_the_target():
    df = pd.read_parquet(SAMPLE)
    tr = df[df["split"] == "train"]
    for c in model_a():
        x = tr[c]
        if not pd.api.types.is_numeric_dtype(x) or x.nunique() < 3:
            continue
        ok = x.notna()
        auc = roc_auc_score(tr.loc[ok, "default"], x[ok])
        assert max(auc, 1 - auc) < 0.75, (c, auc)


@needs_data
def test_no_grade_set_has_no_rate_proxy():
    df = pd.read_parquet(SAMPLE)
    for term in (36, 60):
        d = df[df["term_months"] == term]
        for c in model_a(with_grade=False):
            if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 2:
                rho = d[c].corr(d["int_rate"], method="spearman")
                assert abs(rho) < 0.9, (term, c, rho)
