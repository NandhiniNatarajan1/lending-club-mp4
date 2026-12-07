"""Flask API for the team's final model (XGBoost, all features, data-v3).

Run locally (from the repo root):  .venv/bin/python ExstraCredit/app.py
Then open:
  http://127.0.0.1:5000/api/health
  http://127.0.0.1:5000/api/predict?loan_amnt=10000&term_months=36&annual_inc=60000&dti=18&fico_avg=700&grade=C

Any of the model's 73 input columns can be passed as a query parameter. Columns left out are blank, and the
team's Preprocessor fills them the way it fills blanks in training (train median, or 999 for mths_since_*).

PythonAnywhere WSGI file:
    import sys
    sys.path.insert(0, "/home/<username>/lending-club-mp4/ExstraCredit")
    from app import app as application
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))   # the pickle needs src.preprocess importable

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

MODEL = joblib.load(HERE / "models" / "xgboost_all_features.joblib")
META = json.loads((HERE / "models" / "model_meta.json").read_text())
FEATURES = META["features"]
PRE = MODEL.named_steps["pre"]
CATEGORICAL = set(PRE.cat_cols_) | {"grade", "sub_grade"}   # grades arrive as letters, mapped by Preprocessor
# Same cutoff as notebooks/tree_models.ipynb: "with balanced class weights, 0.5 is the natural cutoff"
CUTOFF = 0.5

app = Flask(__name__)
application = app   # for WSGI servers


def build_row(args):
    """One-row DataFrame with every model column; unknown parameters are reported, not used."""
    row, used, errors = {}, {}, {}
    for col in FEATURES:
        raw = args.get(col)
        if raw is None or raw.strip() == "":
            row[col] = np.nan
            continue
        if col in CATEGORICAL:
            row[col] = raw.strip()
        else:
            try:
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError
                row[col] = val
            except ValueError:
                errors[col] = f"not a number: {raw!r}"
                continue
        used[col] = row[col]
    unknown = sorted(set(args) - set(FEATURES))
    return pd.DataFrame([row], columns=FEATURES), used, errors, unknown


@app.get("/api/health")
def health():
    return jsonify(status="ok", model=META["model"], target=META["target"], test_auc=META["test_auc"],
                   n_features=len(FEATURES))


@app.get("/api/features")
def features():
    return jsonify(features=FEATURES, categorical=sorted(c for c in FEATURES if c in CATEGORICAL),
                   categories={c: PRE.categories_[c] for c in PRE.cat_cols_ if c not in ("grade", "sub_grade")})


@app.get("/api/predict")
def predict():
    X, used, errors, unknown = build_row(request.args)
    if errors:
        return jsonify(error="invalid input", details=errors), 400
    if not used:
        return jsonify(error="no model inputs given", hint="see /api/features for the column names"), 400
    score = float(MODEL.predict_proba(X)[0, 1])
    return jsonify(
        model=META["model"],
        risk_score=round(score, 4),
        predicted_default=score >= CUTOFF,
        cutoff=CUTOFF,
        note=META["note"],
        inputs_used=used,
        defaulted_fields=[c for c in FEATURES if c not in used],
        ignored_parameters=unknown,
    )


if __name__ == "__main__":
    app.run(debug=False)
