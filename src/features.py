"""Shared column groups. Import these so every model uses the same feature sets.

    from src.features import model_a, no_bureau, TARGET

Changes in data-v3:
- months_on_book / pct_term_elapsed are no longer features (in v2 they ran to the last payment,
  so they recorded how the loan ended).
- installment_to_income moved to LC_GRADE: divided by loan_to_income it gives the annuity factor,
  which pins down the interest rate (rank correlation 0.99+ within each term).
- Model B (in-life payment features) is gone: those columns show each loan in Feb 2016, long after
  the 12-month target window, so they would leak the outcome.
"""

# Credit-bureau fields LendingClub only recorded for loans issued from Sep 2012.
BUREAU = [
    "mths_since_last_major_derog", "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim",
    "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy", "bc_util", "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc",
    "mths_since_recent_bc", "mths_since_recent_bc_dlq", "mths_since_recent_inq",
    "mths_since_recent_revol_delinq", "num_accts_ever_120_pd", "num_actv_bc_tl",
    "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats", "num_tl_120dpd_2m", "num_tl_30dpd",
    "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq", "percent_bc_gt_75",
    "tot_hi_cred_lim", "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit",
]

# Known when the loan was made, excluding FICO and LC's grade/pricing.
ORIGINATION = [
    "loan_amnt", "term_months", "emp_length_yrs", "home_ownership", "annual_inc",
    "verification_status", "purpose", "addr_state", "dti", "delinq_2yrs",
    "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "initial_list_status",
    "collections_12_mths_ex_med", "application_type", "acc_now_delinq",
    "chargeoff_within_12_mths", "delinq_amnt", "pub_rec_bankruptcies", "tax_liens",
    # engineered
    "credit_hist_months", "loan_to_income",
] + BUREAU

# FICO at origination. Removed in the "no FICO" experiment.
FICO = ["fico_range_low", "fico_range_high", "fico_avg"]

# LendingClub's grade and its price. Removed together in the "no grade" experiment: the rate,
# the payment and the payment-to-income ratio all reveal the grade.
LC_GRADE = ["grade", "sub_grade", "int_rate", "installment", "installment_to_income"]

# Loan age at the snapshot. Describes the live portfolio; NOT a model feature.
AGE = ["months_on_book", "pct_term_elapsed"]

# State of the loan in Feb 2016. NOT features: they postdate the 12-month window.
IN_LIFE = ["out_prncp", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
           "last_pymnt_amnt", "prncp_paid_pct", "late_fee_flag", "last_fico_avg", "fico_drift"]

# Only for estimating loss given default, never features.
LGD_ONLY = ["recoveries", "collection_recovery_fee"]

TARGET = "default"


def model_a(with_fico=True, with_grade=True):
    """The feature set for every model: origination data (+ FICO, + grade/price for the ablation)."""
    cols = list(ORIGINATION)
    if with_fico:
        cols += FICO
    if with_grade:
        cols += LC_GRADE
    return cols


def no_bureau(with_fico=True, with_grade=True):
    """model_a without the bureau fields, for training on pre_bureau + train loans."""
    return [c for c in model_a(with_fico, with_grade) if c not in BUREAU]
