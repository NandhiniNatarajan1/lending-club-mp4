"""Engineered features for the no-score model (no FICO, no LC grade or price).

Every feature is built from columns in ORIGINATION only, so nothing reveals FICO, the grade or the
interest rate. In particular the payment uses a FIXED 12% rate for everyone (a function of loan amount
and term only), not the loan's actual rate.

    from src.no_score import NoScoreFeatures, no_score_columns
    pipe = Pipeline([("fe", NoScoreFeatures()), ("pre", Preprocessor()), ("model", XGBClassifier())])

It sits in src/ (not in a notebook) so pipelines saved with joblib can be loaded elsewhere.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features import model_a

FIXED_RATE = 0.12   # one rate for every loan: payment depends on amount and term only

# months-since columns about past delinquency; blank = never happened
DELINQ_MONTHS = ["mths_since_last_delinq", "mths_since_recent_bc_dlq",
                 "mths_since_recent_revol_delinq", "mths_since_last_major_derog"]


def _div(a, b):
    out = a.astype("float64") / b.astype("float64")
    return out.replace([np.inf, -np.inf], np.nan)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df plus ratio features (leverage, liquidity, credit-seeking, payment burden)."""
    X = df.copy()
    inc = X["annual_inc"].where(X["annual_inc"] > 0)
    monthly_inc = inc / 12

    # payment burden at a fixed rate (no price information)
    r = FIXED_RATE / 12
    n = X["term_months"].astype("float64")
    pmt = X["loan_amnt"] * r / (1 - (1 + r) ** (-n))
    X["pmt_fixed_to_inc"] = _div(pmt, monthly_inc)
    X["dti_after_loan"] = X["dti"] + 100 * X["pmt_fixed_to_inc"]
    X["monthly_debt"] = X["dti"] * monthly_inc / 100

    # leverage: balances and limits relative to income
    X["revol_bal_to_inc"] = _div(X["revol_bal"], inc)
    X["bal_ex_mort_to_inc"] = _div(X["total_bal_ex_mort"], inc)
    X["cur_bal_to_inc"] = _div(X["tot_cur_bal"], inc)
    X["avg_bal_to_inc"] = _div(X["avg_cur_bal"], inc)
    X["rev_limit_to_inc"] = _div(X["total_rev_hi_lim"], inc)
    X["il_limit_to_inc"] = _div(X["total_il_high_credit_limit"], inc)

    # liquidity: unused card credit relative to the loan and income
    X["bc_open_to_loan"] = _div(X["bc_open_to_buy"], X["loan_amnt"])
    X["bc_open_to_inc"] = _div(X["bc_open_to_buy"], inc)

    # the loan relative to the card debt it may refinance
    X["loan_to_revol_bal"] = _div(X["loan_amnt"], X["revol_bal"] + 1)
    X["loan_to_rev_limit"] = _div(X["loan_amnt"], X["total_rev_hi_lim"])

    # credit-seeking: recent accounts relative to the size and age of the file
    X["recent_acct_share"] = _div(X["acc_open_past_24mths"], X["total_acc"])
    X["tl_12m_share"] = _div(X["num_tl_op_past_12m"], X["total_acc"])
    X["accts_per_year"] = _div(X["total_acc"], X["credit_hist_months"] / 12)
    X["recent_vs_history"] = _div(X["acc_open_past_24mths"], X["credit_hist_months"] / 12)
    X["open_share"] = _div(X["open_acc"], X["total_acc"])
    X["rev_with_bal_share"] = _div(X["num_rev_tl_bal_gt_0"], X["num_op_rev_tl"])
    X["active_rev_share"] = _div(X["num_actv_rev_tl"], X["num_op_rev_tl"])

    # most recent delinquency of any kind (blank = never)
    X["mths_since_any_delinq"] = X[DELINQ_MONTHS].min(axis=1)
    X["n_derog"] = (X[["delinq_2yrs", "pub_rec", "num_accts_ever_120_pd", "tax_liens",
                       "pub_rec_bankruptcies"]].fillna(0).clip(lower=0).sum(axis=1))
    return X


ENGINEERED = ["pmt_fixed_to_inc", "dti_after_loan", "monthly_debt", "revol_bal_to_inc",
              "bal_ex_mort_to_inc", "cur_bal_to_inc", "avg_bal_to_inc", "rev_limit_to_inc",
              "il_limit_to_inc", "bc_open_to_loan", "bc_open_to_inc", "loan_to_revol_bal",
              "loan_to_rev_limit", "recent_acct_share", "tl_12m_share", "accts_per_year",
              "recent_vs_history", "open_share", "rev_with_bal_share", "active_rev_share",
              "mths_since_any_delinq", "n_derog"]
# "mths_since_any_delinq" starts with mths_since_, so the Preprocessor fills its blanks with 999 (never)


def no_score_columns():
    """Raw input columns the no-score pipeline needs: model_a without FICO and without grade/price."""
    return model_a(with_fico=False, with_grade=False)


class NoScoreFeatures(BaseEstimator, TransformerMixin):
    """Pipeline step that adds the engineered ratios. Stateless: nothing is learned from the data."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_features(X)
