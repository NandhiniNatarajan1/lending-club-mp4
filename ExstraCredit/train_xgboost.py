"""Recreate the team's final model (XGBoost, all features, data-v3) and save it for the API.

Rebuilds the exact pipeline from notebooks/tree_models.ipynb (cells 5 and 7) with the hyper-parameters its
search chose, hard-coded, so the search is skipped. Nothing outside ExstraCredit/ is modified.

Usage (from the repo root):  .venv/bin/python ExstraCredit/train_xgboost.py

Writes:
  ExstraCredit/models/xgboost_all_features.joblib   full pipeline: raw model_a() columns in, score out
  ExstraCredit/models/model_meta.json               features, params, versions, test AUC

Loading the joblib needs the repo's src/ package importable (the pickle references src.preprocess.Preprocessor).
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import model_a
from src.preprocess import Preprocessor, load_split

DATA = ROOT / "data" / "loans_clean.parquet"
OUT = Path(__file__).resolve().parent / "models"
SEED = 42
EXPECTED_AUC = 0.7122   # tree_models.ipynb, XGBoost, All features

# Chosen by the RandomizedSearchCV in tree_models.ipynb (time-fold AUC 0.7121). Exact learning rate from
# no_score_model.ipynb cell 4 ("settings tuned on ALL features in tree_models.ipynb").
BEST_PARAMS = dict(colsample_bytree=0.8, learning_rate=0.024463251027205275, max_depth=4, min_child_weight=50,
                   n_estimators=572, reg_lambda=10, subsample=0.8)


def main() -> None:
    if not DATA.exists():
        sys.exit(f"{DATA} missing: run  gh release download data-v3 -D data --clobber")
    features = model_a()
    X_tr, y_tr, X_te, y_te = load_split(str(DATA), features)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    pipe = Pipeline([
        ("pre", Preprocessor()),
        ("model", XGBClassifier(tree_method="hist", eval_metric="auc", random_state=SEED, n_jobs=-1,
                                scale_pos_weight=pos_weight, **BEST_PARAMS)),
    ])
    pipe.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    print(f"train {len(y_tr):,} loans | test {len(y_te):,} loans | scale_pos_weight {pos_weight:.2f}")
    print(f"test AUC {auc:.4f} (notebook: {EXPECTED_AUC})")
    if abs(auc - EXPECTED_AUC) > 0.001:
        print("WARNING: AUC differs from the notebook by more than 0.001")

    OUT.mkdir(exist_ok=True)
    model_path = OUT / "xgboost_all_features.joblib"
    joblib.dump(pipe, model_path)
    meta = {
        "model": "XGBoost, all features (model_a), data-v3",
        "target": "default within 12 months of issue",
        "features": features,
        "params": BEST_PARAMS | {"tree_method": "hist", "random_state": SEED, "scale_pos_weight": pos_weight},
        "test_auc": round(auc, 4),
        "test_bad_rate": round(float(y_te.mean()), 4),
        "note": "class-weighted: scores rank loans but are not calibrated probabilities",
        "versions": {p: version(p) for p in ("xgboost", "scikit-learn", "pandas", "numpy")}
                    | {"python": sys.version.split()[0]},
    }
    (OUT / "model_meta.json").write_text(json.dumps(meta, indent=2))

    # reload check: the saved file must give the same scores in a fresh load
    reloaded = joblib.load(model_path)
    auc2 = roc_auc_score(y_te, reloaded.predict_proba(X_te)[:, 1])
    assert np.isclose(auc, auc2), (auc, auc2)
    print(f"saved {model_path.relative_to(ROOT)} ({model_path.stat().st_size / 1e6:.1f} MB); reload AUC {auc2:.4f}")


if __name__ == "__main__":
    main()
