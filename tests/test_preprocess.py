import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import model_a, no_bureau
from src.preprocess import NEVER, Preprocessor

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample.parquet"


def frame(**cols):
    return pd.DataFrame(cols)


def train_test():
    tr = frame(dti=[10.0, 20.0, np.nan, 30.0] * 25,
               mths_since_last_delinq=[5.0, np.nan, 12.0, np.nan] * 25,
               annual_inc=[50e3, 60e3, 70e3, 9e6] * 25,
               grade=pd.Categorical(["A", "B", "C", "G"] * 25),
               purpose=pd.Categorical(["car", "debt", "car", "house"] * 25),
               late_fee_flag=[True, False, False, False] * 25)
    te = frame(dti=[np.nan, 15.0],
               mths_since_last_delinq=[np.nan, 3.0],
               annual_inc=[5e7, 40e3],
               grade=pd.Categorical(["B", "F"]),
               purpose=pd.Categorical(["wedding", "car"]),     # "wedding" never seen in train
               late_fee_flag=[True, False])
    return tr, te


def test_no_blanks_and_same_columns_as_train():
    tr, te = train_test()
    pre = Preprocessor().fit(tr)
    a, b = pre.transform(tr), pre.transform(te)
    assert list(a.columns) == list(b.columns)
    assert not a.isna().any().any() and not b.isna().any().any()


def test_never_happened_fill_and_flags():
    tr, te = train_test()
    out = Preprocessor().fit(tr).transform(te)
    assert out.loc[0, "mths_since_last_delinq"] == NEVER
    assert out.loc[0, "mths_since_last_delinq_missing"] == 1
    assert out.loc[0, "dti"] == np.median([10, 20, 30])   # train median, not test
    assert out.loc[1, "dti_missing"] == 0


def test_caps_use_train_percentiles():
    tr, te = train_test()
    pre = Preprocessor().fit(tr)
    assert pre.transform(te).loc[0, "annual_inc"] == pytest.approx(pre.hi_["annual_inc"])
    assert pre.hi_["annual_inc"] <= 9e6


def test_grades_ordinal_and_unseen_category_is_all_zero():
    tr, te = train_test()
    out = Preprocessor().fit(tr).transform(te)
    assert list(out["grade"]) == [2, 6]
    purpose = out.filter(like="purpose=")
    assert purpose.loc[0].sum() == 0 and purpose.loc[1, "purpose=car"] == 1


def test_impute_false_keeps_blanks_for_xgboost():
    tr, te = train_test()
    out = Preprocessor(impute=False).fit(tr).transform(te)
    assert np.isnan(out.loc[0, "dti"])
    assert not any(c.endswith("_missing") for c in out.columns)


def test_scale_standardizes_numbers_not_dummies():
    tr, _ = train_test()
    out = Preprocessor(scale=True).fit(tr).transform(tr)
    assert abs(out["dti"].mean()) < 1e-5
    assert set(out["purpose=car"].unique()) <= {0, 1}
    assert set(out["dti_missing"].unique()) <= {0, 1}


def test_missing_column_is_an_error():
    tr, te = train_test()
    with pytest.raises(ValueError):
        Preprocessor().fit(tr).transform(te.drop(columns="dti"))


@pytest.mark.skipif(not SAMPLE.exists(), reason="data/sample.parquet not present")
@pytest.mark.parametrize("cols", [model_a(), model_a(False, False), no_bureau()])
def test_real_sample_and_pickle(cols):
    df = pd.read_parquet(SAMPLE)
    tr, te = df.iloc[:40_000][cols], df.iloc[40_000:][cols]
    pre = Preprocessor(scale=True).fit(tr)
    out = pickle.loads(pickle.dumps(pre)).transform(te)
    assert out.shape[0] == len(te) and not out.isna().any().any()
    assert out.dtypes.eq("float32").all()
