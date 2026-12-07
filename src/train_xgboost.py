"""Train the final model, XGBoost on all features (data-v3), and save it for the API.

Repeats the XGBoost steps of notebooks/tree_models.ipynb exactly: the same time-ordered folds, the same seeded
random search (20 candidates, seed 42), the same refit on every training loan, and the same pipeline,
Preprocessor() + XGBClassifier, saved with joblib under the notebook's file name. With the same data and package
versions it gives the same model, weight for weight.

    python src/train_xgboost.py                     # reads data/loans_clean.parquet
    python src/train_xgboost.py --data other/path/loans_clean.parquet

Get the data first with `gh release download data-v3 -D data --clobber` (see the README). Takes about 2 minutes.

Writes, in models/data-v3/:
    xgboost__all_features.joblib   the fitted pipeline: the raw model_a() columns go in, a default score comes out
    xgboost__all_features.json     its settings, input columns, test metrics, data checksum and package versions

Load it with the repository root on the path, since the pipeline uses src.preprocess.Preprocessor:
    model = joblib.load("models/data-v3/xgboost__all_features.joblib")
    score = model.predict_proba(loans[model_a()])[:, 1]
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import model_a
from src.preprocess import Preprocessor, load_split

warnings.filterwarnings("ignore", category=FutureWarning)
DATA_VERSION = "data-v3"
SEED = 42
N_JOBS = -1
CUTOFF = 0.5                      # tree_models.ipynb: with balanced class weights, 0.5 is the natural cutoff
NAME = "xgboost__all_features"    # the name tree_models.ipynb saves this pipeline under
REFERENCE = ROOT / "results" / DATA_VERSION / "tree-models" / "tree_models_metrics.csv"

# tree_models.ipynb, Step 1: the XGBoost search space and budget
GRID = {"model__n_estimators": randint(200, 800),
        "model__learning_rate": loguniform(0.02, 0.15),
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__min_child_weight": [5, 10, 20, 50],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.4, 0.6, 0.8],
        "model__reg_lambda": [1, 5, 10]}
N_ITER = 20


def pos_weight(y):
    return float((np.asarray(y) == 0).sum() / (np.asarray(y) == 1).sum())


def pipe(model):
    return Pipeline([("pre", Preprocessor()), ("model", clone(model))])


def time_folds(issue_dates):
    """Fit on loans issued up to a month, validate on the next two months (Sep 2012 = month 0)."""
    period = ((issue_dates.dt.year - 2012) * 12 + issue_dates.dt.month - 9).to_numpy()
    return [(np.where(period <= end)[0], np.where((period > end) & (period <= end + 2))[0]) for end in (9, 11, 13)]


# tree_models.ipynb, Step 2: the test metrics
def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def top_share(y, p, frac):
    top = np.asarray(y)[np.argsort(-p)[: int(len(p) * frac)]]
    return top.mean(), top.sum() / np.sum(y)


def evaluate(y, p, cutoff=CUTOFF):
    y = np.asarray(y); pred = (p >= cutoff).astype(int)
    auc = roc_auc_score(y, p)
    return {"ROC-AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p), "PR-AUC": average_precision_score(y, p),
            "F1": f1_score(y, pred), "Recall": recall_score(y, pred), "Precision": precision_score(y, pred),
            "Flagged %": pred.mean(), "Brier": brier_score_loss(y, p),
            "Bad rate top 10%": top_share(y, p, 0.10)[0], "Defaults caught top 20%": top_share(y, p, 0.20)[1]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "loans_clean.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / DATA_VERSION)
    args = parser.parse_args()
    if not args.data.exists():
        sys.exit(f"{args.data} not found. From the repository root: gh release download data-v3 -D data --clobber")

    cols = model_a()
    X_tr, y_tr, X_te, y_te = load_split(str(args.data), cols)
    dates = pd.read_parquet(args.data, columns=["issue_d", "split"])
    issue_tr = dates.loc[dates["split"] == "train", "issue_d"].reset_index(drop=True)
    issue_te = dates.loc[dates["split"] == "test", "issue_d"].reset_index(drop=True)
    assert len(issue_tr) == len(y_tr) and len(issue_te) == len(y_te)
    print(f"train: {len(y_tr):,} loans ({issue_tr.min():%b %Y} – {issue_tr.max():%b %Y}), bad rate {y_tr.mean():.2%}")
    print(f"test:  {len(y_te):,} loans ({issue_te.min():%b %Y} – {issue_te.max():%b %Y}), bad rate {y_te.mean():.2%}")

    spw = pos_weight(y_tr)
    base = XGBClassifier(tree_method="hist", eval_metric="auc", scale_pos_weight=spw, n_jobs=1, random_state=SEED)

    # Step 1: seeded random search on the time-ordered folds (training loans only)
    t0 = time.time()
    search = RandomizedSearchCV(pipe(base), GRID, n_iter=N_ITER, scoring="roc_auc", cv=time_folds(issue_tr),
                                n_jobs=N_JOBS, random_state=SEED, refit=False)
    search.fit(X_tr[cols], y_tr)
    best = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in search.best_params_.items()}
    fold_auc, fold_sd = search.best_score_, search.cv_results_["std_test_score"][search.best_index_]
    print(f"search: time-fold AUC {fold_auc:.4f} (sd {fold_sd:.4f}) in {(time.time() - t0) / 60:.1f} min")
    print("   ", {k.replace("model__", ""): v for k, v in best.items()})

    # Step 2: refit on every training loan with those settings, then score the 2014 test loans once
    model = pipe(base).set_params(**best)
    model.set_params(model__n_jobs=N_JOBS, model__scale_pos_weight=pos_weight(y_tr))
    model.fit(X_tr[cols], y_tr)
    p_te = model.predict_proba(X_te[cols])[:, 1]
    metrics = {"Train ROC-AUC": roc_auc_score(y_tr, model.predict_proba(X_tr[cols])[:, 1]), **evaluate(y_te, p_te)}
    metrics = {k: float(v) for k, v in metrics.items()}
    print(f"test ROC-AUC {metrics['ROC-AUC']:.10f}, PR-AUC {metrics['PR-AUC']:.4f}")

    check = None
    if REFERENCE.exists():   # the numbers tree_models.ipynb reported for this model
        ref = pd.read_csv(REFERENCE).query("model == 'XGBoost' and features == 'All features'").iloc[0]
        diff = max(abs(metrics[k] - float(ref[k])) for k in metrics)
        check = {"reference": str(REFERENCE.relative_to(ROOT)), "max_abs_difference": diff, "matches": diff < 1e-9}
        print(f"matches tree_models.ipynb: {check['matches']} (largest metric difference {diff:.1e})")

    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / f"{NAME}.joblib"
    joblib.dump(model, model_path)
    booster = model.named_steps["model"].get_booster()
    categorical = [c for c in cols if not pd.api.types.is_numeric_dtype(X_tr[c])]
    card = {
        "model": "XGBoost on all features: the final model (notebooks/tree_models.ipynb)",
        "file": model_path.name,
        "file_sha256": sha256(model_path),
        "weights_sha256": hashlib.sha256(bytes(booster.save_raw(raw_format="json"))).hexdigest(),
        "load": "joblib.load(file) with the repository root on sys.path (the pipeline uses src.preprocess)",
        "predict": "model.predict_proba(X[input_columns])[:, 1]",
        "output": (f"Default score. Trained with scale_pos_weight {spw:.2f} (balanced classes), so it ranks loans by "
                   f"risk but is not a calibrated probability. At the notebook's cutoff of {CUTOFF}, it flags "
                   f"{metrics['Flagged %']:.1%} of the 2014 test loans."),
        "target": "default within 12 months of issue (README, Target)",
        "input_columns": cols,
        "input_dtypes": {c: str(X_tr[c].dtype) for c in cols},
        "categories_seen_in_training": {c: sorted(map(str, X_tr[c].dropna().unique())) for c in categorical},
        "params": {**{k.replace("model__", ""): v for k, v in best.items()}, "tree_method": "hist",
                   "eval_metric": "auc", "scale_pos_weight": spw, "random_state": SEED},
        "tuning": {"method": f"RandomizedSearchCV, {N_ITER} candidates, random_state {SEED}, 3 time-ordered folds "
                             "of the training loans, ROC-AUC",
                   "time_fold_auc": float(fold_auc), "time_fold_auc_sd": float(fold_sd)},
        "test_metrics": metrics,
        "matches_tree_models_notebook": check,
        "data": {"version": DATA_VERSION, "file_sha256": sha256(args.data),
                 "train": {"loans": len(y_tr), "issued": f"{issue_tr.min():%b %Y} – {issue_tr.max():%b %Y}",
                           "bad_rate": float(y_tr.mean())},
                 "test": {"loans": len(y_te), "issued": f"{issue_te.min():%b %Y} – {issue_te.max():%b %Y}",
                          "bad_rate": float(y_te.mean())}},
        "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "joblib": joblib.__version__},
        "code": {"script": "src/train_xgboost.py", "git_commit": git("rev-parse", "--short", "HEAD"),
                 "uncommitted_changes_in_src": bool(git("status", "--porcelain", "--", "src"))},
        "created": time.strftime("%Y-%m-%d"),
    }
    (args.out / f"{NAME}.json").write_text(json.dumps(card, indent=2) + "\n")
    print(f"saved {model_path.relative_to(ROOT) if model_path.is_relative_to(ROOT) else model_path} "
          f"and {NAME}.json")


if __name__ == "__main__":
    main()
