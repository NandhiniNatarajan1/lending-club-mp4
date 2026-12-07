"""The model as a function: loan information (URL query strings) in, the team's XGBoost score out.

    from predictor import predict
    predict({"loan_amnt": "10000", "grade": "C", ...})
    -> {"risk_score": 0.36, "predicted_default": False, "cutoff": 0.5, ...}

Self-contained: needs only xgboost, pandas and numpy, plus the two files next to it:
  xgb_model.json    XGBoost weights (Booster.save_model)
  preprocess.json   everything the team's Preprocessor (src/preprocess.py) learned from the training loans

model_inputs() re-does exactly what Preprocessor.transform does, step by step:
  1. grade A=1..G=7, sub_grade A1=1..G5=35
  2. cap every number at the train 1st / 99th percentile
  3. add <col>_missing = 1 flags for columns that had blanks in train
  4. fill blanks: mths_since_* -> 999 ("never happened"), everything else -> train median
  5. one-hot the categories seen in train (an unseen category -> all zeros)
  6. put the columns in the model's order, as float32
"""
import json
import math
import os
from pathlib import Path

# One thread only, set BEFORE numpy/xgboost load. On shared hosts like PythonAnywhere, XGBoost otherwise starts
# one thread per core it sees (dozens) on a tiny CPU share, and a single prediction can hang. One loan per
# request gains nothing from threads; scores are identical.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "preprocess.json").read_text())

FEATURES = P["features"]                 # the 73 raw loan columns the model takes
NUM_COLS = P["num_cols"]
CAT_COLS = P["cat_cols"]
ORDINAL = P["ordinal"]                   # {"grade": {"A": 1, ...}, "sub_grade": {"A1": 1, ...}}
TEXT_COLS = set(CAT_COLS) | set(ORDINAL)  # arrive as text, never parsed as numbers
LO = pd.Series(P["lo"], dtype="float64")
HI = pd.Series(P["hi"], dtype="float64")
FILL = pd.Series(P["fill"], dtype="float64")
FLAG_COLS = P["flag_cols"]
CATEGORIES = P["categories"]
MODEL_COLUMNS = P["model_columns"]       # final column order the booster was trained on
CUTOFF = P["cutoff"]                     # same as notebooks/tree_models.ipynb

BOOSTER = xgb.Booster()
BOOSTER.load_model(str(HERE / "xgb_model.json"))
BOOSTER.set_param({"nthread": 1})


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw loan columns (any number of rows) -> the exact matrix the model expects."""
    X = raw[FEATURES].copy()
    for col, mapping in ORDINAL.items():                                   # step 1
        X[col] = X[col].astype("object").map(mapping).astype("float64")
    num = X[NUM_COLS].astype("float64").clip(LO, HI, axis=1)              # step 2
    flags = num[FLAG_COLS].isna().astype("float64").add_suffix("_missing")  # step 3
    num = num.fillna(FILL)                                                 # step 4
    parts = [num, flags]
    for c in CAT_COLS:                                                     # step 5
        vals = X[c].astype("object").astype(str)
        parts.append(pd.DataFrame({f"{c}={v}": (vals == v).astype("float64") for v in CATEGORIES[c]},
                                  index=X.index))
    return pd.concat(parts, axis=1)[MODEL_COLUMNS].astype("float32")      # step 6


def model_inputs(params):
    """URL query parameters (strings) -> (model matrix, inputs used, bad inputs, unknown parameter names)."""
    row, used, errors = {}, {}, {}
    for col in FEATURES:
        raw = params.get(col)
        if raw is None or str(raw).strip() == "":
            row[col] = np.nan                    # left blank: filled like a blank in training
            continue
        raw = str(raw).strip()
        if col in TEXT_COLS:
            row[col] = raw
        else:
            try:
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError
            except ValueError:
                errors[col] = f"not a number: {raw!r}"
                continue
            row[col] = val
        used[col] = row[col]
    unknown = sorted(set(params) - set(FEATURES))
    return transform(pd.DataFrame([row], columns=FEATURES)), used, errors, unknown


def score(matrix: pd.DataFrame) -> np.ndarray:
    """Model matrix -> risk scores (the same number as the team pipeline's predict_proba[:, 1])."""
    return BOOSTER.predict(xgb.DMatrix(matrix, feature_names=MODEL_COLUMNS, nthread=1))


def predict(params) -> dict:
    """Loan information from the URL -> the team's model output."""
    X, used, errors, unknown = model_inputs(params)
    if errors:
        return {"error": "invalid input", "details": errors}
    if not used:
        return {"error": "no model inputs given", "hint": "see /features for the column names"}
    s = float(score(X)[0])
    return {
        "model": P["model"],
        "risk_score": round(s, 4),
        "predicted_default": s >= CUTOFF,
        "cutoff": CUTOFF,
        "note": "class-weighted score: ranks loans, not a calibrated probability",
        "inputs_used": used,
        "defaulted_fields": [c for c in FEATURES if c not in used],
        "ignored_parameters": unknown,
    }
