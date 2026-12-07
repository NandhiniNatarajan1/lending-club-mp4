"""Business layer for the risk-manager front end: the team model's score -> a portfolio decision.

    from assess import assess
    assess({"loan_amnt": "10000", "sub_grade": "C3", ...})     # same inputs as /predict

It reuses predictor.py unchanged, so risk_score / predicted_default / cutoff are exactly what /predict returns.
On top it adds, using frontend_config.json (built from the data by ../export_upload.py):
  decile, percentile    where the score ranks among the 200,268 loans issued Jan-Oct 2014 (the "book")
  observed rate         the share of the book's loans in that decile that defaulted within 12 months
  tier, action          the portfolio decision for that decile (POLICY below)
  drivers               the factors pushing this loan's score up or down: XGBoost's built-in TreeSHAP
                        (pred_contribs, no extra library), summed per plain-English factor
The observed rate is a property of the decile, measured on real loans. It is not a calibrated probability
of default for this one loan; the raw score is still the team model's class-weighted score.
"""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

import predictor

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "frontend_config.json").read_text())
BOOK = CONFIG["book"]
CUTS = np.array(BOOK["decile_cuts"])          # 9 score cut points between the book's deciles
PERCENTILES = np.array(BOOK["percentiles"])   # book score at 0%, 1%, ... 100%
FACTORS = CONFIG["factors"]
FACTOR_OF = CONFIG["factor_of"]
NEVER_COLS = {c for f in CONFIG["fields"] if f["never"] for c in f["columns"]}
TOP_DRIVERS = 5

# Portfolio policy by risk decile (1 = safest tenth of the 2014 book, 10 = riskiest tenth).
POLICY = [
    # deciles   tier         status      action
    ((1, 2, 3), "Low",       "good",     "Hold"),
    ((4, 5, 6), "Moderate",  "neutral",  "Hold"),
    ((7, 8),    "Elevated",  "warning",  "Hold and monitor"),
    ((9,),      "High",      "serious",  "Add to watch list"),
    ((10,),     "Very high", "critical", "Consider selling"),
]


def _action_detail(decile, rate, relative):
    avg = BOOK["default_rate"]
    if decile <= 3:
        return f"Default risk is well below the book average of {avg:.1%}. No action needed."
    if decile <= 6:
        return f"Default risk is close to the book average of {avg:.1%}. No action needed."
    if decile <= 8:
        return "Above-average risk. Keep the loan, and review it at the next portfolio check."
    if decile == 9:
        return (f"In the riskiest 20% of the book, which holds {BOOK['top20_default_share']:.0%} of its 12-month "
                "defaults. Review the borrower and the exposure.")
    return (f"In the riskiest 10% of the book: these loans defaulted at {rate:.1%} within 12 months, "
            f"{relative:.1f}x the average. Consider selling the loan or reducing the exposure.")


# ---- formatting values for the drivers panel ---------------------------------------------------------------------
def _num(v, decimals=2):
    text = f"{v:,.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _format(info, value):
    kind = info["kind"]
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "percent":
        return f"{_num(value)}%"
    if kind == "count":
        return _num(value, 1)
    if kind == "months":
        return f"{_num(value, 0)} month{'' if value == 1 else 's'}"
    if kind == "months_as_years":
        return f"{_num(value / 12, 1)} years"
    if kind == "fico":
        return f"{value:.0f}"
    if kind == "ratio_pct":
        return f"{value * 100:.1f}%{info.get('suffix', '')}"
    if kind == "select":
        key = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        return info.get("options", {}).get(key, key)
    return str(value)


def _display_value(info, used):
    col = info["display"]
    if col in used:
        return _format(info, used[col])
    if col in NEVER_COLS:
        return "Never"
    if col in CONFIG["constants"]:
        return CONFIG["constants"][col]
    return "Not provided"


def _base(model_col):
    return model_col[: -len("_missing")] if model_col.endswith("_missing") else model_col.split("=")[0]


def explain(X, used):
    """TreeSHAP contributions summed per factor. Returns (raising, lowering, bias, margin) in log-odds."""
    dm = xgb.DMatrix(X, feature_names=predictor.MODEL_COLUMNS, nthread=1)
    contrib = predictor.BOOSTER.predict(dm, pred_contribs=True)[0]
    by_factor = {}
    for col, c in zip(predictor.MODEL_COLUMNS, contrib[:-1]):
        factor = FACTOR_OF[_base(col)]
        by_factor[factor] = by_factor.get(factor, 0.0) + float(c)
    items = [{"factor": f, "label": FACTORS[f]["label"], "impact": round(v, 4),
              "value": _display_value(FACTORS[f], used), "columns": FACTORS[f]["columns"]}
             for f, v in by_factor.items()]
    raising = sorted((i for i in items if i["impact"] > 0), key=lambda i: -i["impact"])[:TOP_DRIVERS]
    lowering = sorted((i for i in items if i["impact"] < 0), key=lambda i: i["impact"])[:TOP_DRIVERS]
    return raising, lowering, float(contrib[-1]), float(contrib.sum())


def assess(params) -> dict:
    """Same inputs as /predict -> the team model's output plus the risk-manager view."""
    out = predictor.predict(params)             # identical to /predict
    if "error" in out:
        return out
    X, used, _, _ = predictor.model_inputs(params)
    score = float(predictor.score(X)[0])        # unrounded, for ranking against the book
    decile = int(np.searchsorted(CUTS, score, side="right")) + 1
    rate = BOOK["decile_default_rate"][decile - 1]
    relative = rate / BOOK["default_rate"]
    tier, status, action = next((t, s, a) for d, t, s, a in POLICY if decile in d)
    raising, lowering, _, _ = explain(X, used)
    return {
        "tier": tier,
        "status": status,
        "decile": decile,
        "percentile": round(float(np.interp(score, PERCENTILES, np.arange(101))), 1),
        "observed_default_rate": rate,
        "book_default_rate": BOOK["default_rate"],
        "relative_risk": round(relative, 2),
        "action": action,
        "action_detail": _action_detail(decile, rate, relative),
        "drivers_raising_risk": raising,
        "drivers_lowering_risk": lowering,
        "drivers_note": "TreeSHAP contributions in log-odds, relative to an average loan",
        **out,
    }
