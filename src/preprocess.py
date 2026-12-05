"""Shared preprocessing: fill blanks, cap extreme values, encode categories.

Fitted on the TRAIN split only, then applied unchanged to test and the live portfolio, so no test
information leaks into training. Every model uses this, so differences in results come from the model.

    from src.features import model_a
    from src.preprocess import Preprocessor, load_split

    X_tr, y_tr, X_te, y_te = load_split("data/loans_clean.parquet", model_a())
    pre = Preprocessor()                      # trees: RF, AdaBoost, XGBoost
    pre = Preprocessor(scale=True)            # ANN
    pre = Preprocessor(impute=False)          # optional extra: XGBoost on raw blanks
    Xtr = pre.fit_transform(X_tr); Xte = pre.transform(X_te)

It is a scikit-learn transformer, so put it in a Pipeline with the model and save the whole pipeline
with joblib for the API.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NEVER = 999.0          # fill for "months since X" when X never happened
CAP_Q = (0.01, 0.99)   # cap numbers at the 1st and 99th percentile of train
GRADES = "ABCDEFG"
SUB_GRADES = [g + str(i) for g in GRADES for i in range(1, 6)]
ORDINAL = {"grade": {g: i + 1 for i, g in enumerate(GRADES)},          # A=1 ... G=7
           "sub_grade": {s: i + 1 for i, s in enumerate(SUB_GRADES)}}  # A1=1 ... G5=35


def is_never_col(col: str) -> bool:
    """Blank means the event never happened (no delinquency, no record, no inquiry...)."""
    return col.startswith("mths_since_")


def load_split(path, features, target="default", train="train", test="test"):
    """Read the cleaned parquet and return X_train, y_train, X_test, y_test for the given features."""
    df = pd.read_parquet(path, columns=list(dict.fromkeys(features + [target, "split"])))
    tr, te = df[df["split"] == train], df[df["split"] == test]
    return (tr[features].reset_index(drop=True), tr[target].astype(int).reset_index(drop=True),
            te[features].reset_index(drop=True), te[target].astype(int).reset_index(drop=True))


class Preprocessor(BaseEstimator, TransformerMixin):
    """Cap -> fill blanks (+ missing flags) -> ordinal grades -> one-hot -> optional scaling.

    impute: fill blanks. mths_since_* -> 999 ("never"), everything else -> train median.
            A 0/1 `<col>_missing` flag is added for each column that had blanks in train.
            False leaves NaN in place (XGBoost only).
    scale:  standardize the non-0/1 columns with train mean/std (for the ANN).
    """

    def __init__(self, impute=True, scale=False):
        self.impute = impute
        self.scale = scale

    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, mapping in ORDINAL.items():
            if col in X:
                X[col] = X[col].astype("object").map(mapping).astype("float64")
        for col in X.select_dtypes(include="bool").columns:
            X[col] = X[col].astype("float64")
        return X

    def fit(self, X: pd.DataFrame, y=None):
        X = self._base(X)
        self.cat_cols_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_]
        num = X[self.num_cols_].astype("float64")
        self.lo_ = num.quantile(CAP_Q[0])
        self.hi_ = num.quantile(CAP_Q[1])
        num = num.clip(self.lo_, self.hi_, axis=1)
        self.flag_cols_ = [c for c in self.num_cols_ if num[c].isna().any()] if self.impute else []
        self.fill_ = pd.Series({c: NEVER if is_never_col(c) else num[c].median() for c in self.num_cols_})
        self.categories_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.cat_cols_}
        if self.scale:
            out = self._transform(X, scale=False)
            self.scale_cols_ = [c for c in self.num_cols_ if not out[c].dropna().isin([0, 1]).all()]
            self.mean_ = out[self.scale_cols_].mean()
            self.std_ = out[self.scale_cols_].std().replace(0, 1)
        self.feature_names_out_ = list(self._transform(X.head(1), scale=False).columns)
        return self

    def _transform(self, X: pd.DataFrame, scale: bool) -> pd.DataFrame:
        num = X[self.num_cols_].astype("float64").clip(self.lo_, self.hi_, axis=1)
        parts = [num]
        if self.impute:
            flags = num[self.flag_cols_].isna().astype("float64").add_suffix("_missing")
            num = num.fillna(self.fill_)
            parts = [num, flags]
        for c in self.cat_cols_:   # fixed columns from train; unseen categories -> all zeros
            vals = X[c].astype("object").astype(str)
            parts.append(pd.DataFrame({f"{c}={v}": (vals == v).astype("float64") for v in self.categories_[c]},
                                      index=X.index))
        out = pd.concat(parts, axis=1)
        if scale and self.scale:
            out[self.scale_cols_] = (out[self.scale_cols_] - self.mean_) / self.std_
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.num_cols_ + self.cat_cols_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        out = self._transform(self._base(X), scale=True)
        return out[self.feature_names_out_].astype("float32")

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
