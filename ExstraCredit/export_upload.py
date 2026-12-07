"""Export the saved team XGBoost into the self-contained ExstraCredit/upload/ folder, then prove it matches.

Usage (from the repo root):  .venv/bin/python ExstraCredit/export_upload.py
Needs ExstraCredit/models/xgboost_all_features.joblib (made by train_xgboost.py) and data/loans_clean.parquet.

Writes:
  upload/xgb_model.json         XGBoost weights via save_model
  upload/preprocess.json        the fitted Preprocessor's numbers (caps, fills, categories, column order)
  upload/frontend_config.json   the front end's field spec (frontend_spec.py) plus numbers learned from the data:
                                typical values, importance shares, the 2014 book's decile table, sample loans
"""
import importlib
import json
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPLOAD = HERE / "upload"
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from frontend_spec import (CARDS, CONSTANTS, DERIVED, FACTOR_GROUPS, FIELDS, FULL_GROUPS, NOT_PROVIDED, PURPOSES,
                           STATES)
from src.preprocess import ORDINAL, load_split

DATA = ROOT / "data" / "loans_clean.parquet"
SEED = 42
# Sample loans for the form: (risk decile, label, only loans that defaulted?). Chosen at random within the decile;
# the last one is deliberately a loan that did default, so the demo can show one (its label says so).
EXAMPLES = [(2, "Lower-risk loan", False), (5, "Mid-book loan", False), (10, "Higher-risk loan", False),
            (10, "Higher-risk loan that defaulted", True)]


def nan_to_none(series):
    return {k: (None if np.isnan(v) else float(v)) for k, v in series.items()}


def clean_number(v):
    """Shortest decimal that is the same float32 the model sees (16.95, not 16.950000762939453)."""
    return float(np.format_float_positional(np.float32(v), trim="-"))


def label_number(kind, v):
    """Human-readable value for a placeholder such as 'Typical: $63,000'."""
    text = f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}".rstrip("0").rstrip(".")
    return {"money": f"${text}", "percent": f"{text}%", "months": f"{text} months", "years": f"{text} years"}.get(
        kind, text)


# ---- front-end config ------------------------------------------------------------------------------------------
def base_column(model_col):
    """Model input column -> the raw loan column it came from (one-hot and missing flags fold back)."""
    return model_col[: -len("_missing")] if model_col.endswith("_missing") else model_col.split("=")[0]


def importance_shares(predictor, X_te):
    """Share of the model's decision weight per raw column: mean |TreeSHAP| on 5,000 test loans."""
    sample = predictor.transform(X_te.sample(5000, random_state=SEED))
    dm = xgb.DMatrix(sample, feature_names=predictor.MODEL_COLUMNS, nthread=1)
    contrib = predictor.BOOSTER.predict(dm, pred_contribs=True)[:, :-1]
    shares = pd.Series(np.abs(contrib).mean(axis=0), index=predictor.MODEL_COLUMNS).groupby(base_column).sum()
    return shares / shares.sum()


def column_typicals(X_tr):
    """What a typical training-period borrower looks like, column by column (None = 'never happened')."""
    typical = {}
    for col in X_tr.columns:
        x = X_tr[col]
        if not pd.api.types.is_numeric_dtype(x):
            typical[col] = str(x.astype(str).mode()[0])
        elif col.startswith("mths_since_") and x.isna().mean() > 0.5:
            typical[col] = None          # most borrowers had no such event: typical = never
        else:
            typical[col] = clean_number(x.median())
    return typical


def build_fields(X_tr, col_typ, shares):
    col_to_field = {c: f["key"] for f in FIELDS for c in f["columns"]}
    field_share = defaultdict(float)
    for col, s in shares.items():
        if col in col_to_field:
            field_share[col_to_field[col]] += s
        elif col in DERIVED:             # a derived column's weight is split over the fields it is computed from
            for key in DERIVED[col]:
                field_share[key] += s / len(DERIVED[col])
    total = sum(field_share.values())
    top = sorted(field_share, key=field_share.get, reverse=True)[:6]

    fields = []
    for spec in FIELDS:
        f = dict(spec)
        key = f["key"]
        if key == "fico":
            typ = clean_number(X_tr["fico_avg"].median())
        elif key == "credit_hist_years":
            typ = round(float(X_tr["credit_hist_months"].median()) / 12, 2)
        elif f["kind"] == "select" and pd.api.types.is_numeric_dtype(X_tr[f["columns"][0]]):
            typ = str(int(X_tr[f["columns"][0]].median()))          # numeric selects: term, years employed
        else:
            typ = col_typ[f["columns"][0]]
        f["typical"] = typ
        if typ is None:
            f["typical_label"] = "Never"
        elif f["kind"] == "select":
            f["typical_label"] = dict(f["options"])[str(typ)]
        else:
            f["typical_label"] = label_number(f["kind"], typ)
        f["share"] = round(field_share[key] / total, 5)
        f["high_impact"] = key in top
        fields.append(f)
    return fields


def build_factors(fields):
    """Every raw column -> the plain-English factor it is reported under in 'key drivers'."""
    factors, factor_of = {}, {}
    for f in fields:
        for col in f["columns"]:
            factor_of[col] = f["key"]
        factors[f["key"]] = {"label": f["label"], "columns": list(f["columns"]), "display": f["columns"][0],
                             "kind": f["kind"]}
        if f["kind"] == "select":
            factors[f["key"]]["options"] = dict(f["options"])
    for key, grp in FACTOR_GROUPS.items():
        for col in grp["columns"]:
            old = factor_of.get(col)
            if old and old != key and old in factors:
                factors[old]["columns"] = [c for c in factors[old]["columns"] if c != col]
            factor_of[col] = key
        factors[key] = dict(grp)
    factors = {k: v for k, v in factors.items() if v["columns"]}
    return factors, factor_of


def book_stats(scores, y):
    cuts = np.quantile(scores, np.linspace(0.1, 0.9, 9))
    decile = np.searchsorted(cuts, scores, side="right") + 1
    flagged = scores >= 0.5
    return {
        "loans": int(len(y)),
        "default_rate": round(float(y.mean()), 5),
        "decile_cuts": [float(c) for c in cuts],
        "decile_default_rate": [round(float(y[decile == d].mean()), 5) for d in range(1, 11)],
        "decile_loans": [int((decile == d).sum()) for d in range(1, 11)],
        "percentiles": [float(q) for q in np.quantile(scores, np.linspace(0, 1, 101))],
        "top20_default_share": round(float(y[decile >= 9].sum() / y.sum()), 4),
        "flag": {"cutoff": 0.5, "share_flagged": round(float(flagged.mean()), 4),
                 "default_rate_flagged": round(float(y[flagged].mean()), 4),
                 "default_rate_not_flagged": round(float(y[~flagged].mean()), 4)},
    }, decile


def pick_examples(X_te, y, scores, decile, issue, loan_id):
    """Real 2014 test loans from the target deciles, with a complete file (so the form can reproduce them exactly)."""
    rng = np.random.default_rng(SEED)
    must_have = [c for c in X_te.columns
                 if pd.api.types.is_numeric_dtype(X_te[c]) and not c.startswith("mths_since_") and c != "emp_length_yrs"]
    complete = X_te[must_have].notna().all(axis=1).to_numpy()
    out = []
    for d, label, only_defaults in EXAMPLES:
        pool = (decile == d) & complete & ((y == 1) if only_defaults else True)
        i = int(rng.choice(np.flatnonzero(pool)))
        row = X_te.iloc[i]
        values = {}
        for col, v in row.items():
            if pd.isna(v):
                values[col] = None
            elif isinstance(v, str) or not pd.api.types.is_numeric_dtype(X_te[col]):
                values[col] = str(v)
            else:
                values[col] = clean_number(v)
        purpose = PURPOSES.get(values["purpose"], values["purpose"])
        out.append({"label": f"{label} · {values['sub_grade']} · ${values['loan_amnt']:,.0f} · {purpose}",
                    "loan_id": int(loan_id[i]), "issued": pd.Timestamp(issue[i]).strftime("%b %Y"),
                    "decile": int(d), "defaulted": bool(y[i] == 1), "score": round(float(scores[i]), 4),
                    "values": values})
    return out


def section_auc(predictor, X_te, y, col_typ, fields):
    """Test AUC when only some cards are filled in and everything else is set to a typical borrower."""
    by_card = defaultdict(list)
    for f in fields:
        by_card[f["card"]].extend(f["columns"])
    steps = [("Loan + borrower cards", ["loan", "borrower"]),
             ("+ credit file highlights (the visible form)", ["loan", "borrower", "activity"]),
             ("+ full credit file (everything)", ["loan", "borrower", "activity", "full"])]
    rows = []
    for name, cards in steps:
        given = {c for card in cards for c in by_card[card]} | set(DERIVED) | set(CONSTANTS)
        X = X_te.copy()
        for col in X.columns:
            if col not in given:
                X[col] = np.nan if col_typ[col] is None else col_typ[col]
        n_inputs = sum(1 for f in fields if f["card"] in cards)
        rows.append({"step": name, "inputs": n_inputs,
                     "test_auc": round(float(roc_auc_score(y, predictor.score(predictor.transform(X)))), 4)})
    return rows


def build_frontend_config(predictor, meta, X_tr, X_te, y_te, scores):
    features = meta["features"]
    covered = [c for f in FIELDS for c in f["columns"]] + list(DERIVED) + list(CONSTANTS)
    assert sorted(covered) == sorted(features), set(covered) ^ set(features)   # every column exactly once
    for f in FIELDS:                         # every category the model knows has a label in the form
        if f["kind"] == "select" and f["columns"][0] in predictor.CATEGORIES:
            missing = set(predictor.CATEGORIES[f["columns"][0]]) - {v for v, _ in f["options"]}
            assert not missing, (f["key"], missing)
    assert set(predictor.CATEGORIES["application_type"]) == {CONSTANTS["application_type"]}

    y = y_te.to_numpy()
    shares = importance_shares(predictor, X_te)
    col_typ = column_typicals(X_tr)
    fields = build_fields(X_tr, col_typ, shares)
    factors, factor_of = build_factors(fields)
    assert set(factor_of) == set(features)
    book, decile = book_stats(scores, y)
    ids = pd.read_parquet(DATA, columns=["id", "issue_d", "split"])
    ids = ids[ids["split"] == "test"].reset_index(drop=True)
    assert len(ids) == len(y)
    examples = pick_examples(X_te, y, scores, decile, ids["issue_d"].to_numpy(), ids["id"].to_numpy())
    rate_by_sub = X_tr.groupby(X_tr["sub_grade"].astype(str), observed=True)["int_rate"].median()

    cards = []
    for card in CARDS:
        c = dict(card)
        c["share"] = round(sum(f["share"] for f in fields if f["card"] == card["id"]), 4)
        c["n_fields"] = sum(1 for f in fields if f["card"] == card["id"])
        cards.append(c)
    return {
        "model": {"name": meta["model"], "target": meta["target"], "test_auc": meta["test_auc"],
                  "train_period": "Sep 2012 – Dec 2013", "book_period": "Jan – Oct 2014"},
        "cards": cards,
        "full_groups": FULL_GROUPS,
        "fields": fields,
        "derived": DERIVED,
        "constants": CONSTANTS,
        "not_provided": NOT_PROVIDED,
        "states": STATES,
        "rate_by_subgrade": {k: clean_number(v) for k, v in rate_by_sub.items()},
        "factors": factors,
        "factor_of": factor_of,
        "book": book,
        "examples": examples,
        "section_auc": section_auc(predictor, X_te, y, col_typ, fields),
    }


def main() -> None:
    pipe = joblib.load(HERE / "models" / "xgboost_all_features.joblib")
    meta = json.loads((HERE / "models" / "model_meta.json").read_text())
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]

    model.save_model(UPLOAD / "xgb_model.json")
    params = {
        "model": meta["model"],
        "info": {"model": meta["model"], "target": meta["target"], "test_auc": meta["test_auc"],
                 "trained_with": meta["versions"]},
        "features": meta["features"],
        "num_cols": pre.num_cols_,
        "cat_cols": pre.cat_cols_,
        "ordinal": ORDINAL,
        "lo": nan_to_none(pre.lo_),
        "hi": nan_to_none(pre.hi_),
        "fill": nan_to_none(pre.fill_),
        "flag_cols": pre.flag_cols_,
        "categories": pre.categories_,
        "model_columns": pre.feature_names_out_,
        "cutoff": 0.5,
    }
    (UPLOAD / "preprocess.json").write_text(json.dumps(params, indent=1))

    # equivalence check: the upload folder must give the same scores as the team pipeline
    sys.path.insert(0, str(UPLOAD))
    predictor = importlib.import_module("predictor")
    X_tr, _, X_te, y_te = load_split(str(DATA), meta["features"])
    ref = pipe.predict_proba(X_te)[:, 1]
    new = predictor.score(predictor.transform(X_te))
    diff = float(np.max(np.abs(ref - new)))
    auc = roc_auc_score(y_te, new)
    print(f"{len(y_te):,} test loans | max |score difference| {diff:.2e} | AUC {auc:.4f} (team: 0.7122)")
    assert diff < 1e-6, diff

    config = build_frontend_config(predictor, meta, X_tr, X_te, y_te, new)
    (UPLOAD / "frontend_config.json").write_text(json.dumps(config, indent=1))
    print("\nForm sections filled in (rest = typical borrower) -> test AUC:")
    for row in config["section_auc"]:
        print(f"  {row['step']:46s} {row['inputs']:2d} inputs  AUC {row['test_auc']:.4f}")
    print("\nObserved 12-month default rate by score decile (2014 book):",
          [f"{r:.1%}" for r in config["book"]["decile_default_rate"]])
    print("High-impact fields:", [f["label"] for f in config["fields"] if f["high_impact"]])
    print("Card shares of model signal:", {c["title"]: f"{c['share']:.0%}" for c in config["cards"]})
    print("Examples:", [(e["label"], e["score"], "defaulted" if e["defaulted"] else "repaid") for e in config["examples"]])
    for f in ("xgb_model.json", "preprocess.json", "frontend_config.json"):
        print(f"wrote upload/{f} ({(UPLOAD / f).stat().st_size / 1e6:.2f} MB)")
    print("xgboost", version("xgboost"))


if __name__ == "__main__":
    main()
