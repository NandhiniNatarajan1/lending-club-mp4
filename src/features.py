"""Shared column groups. Import these so every model uses the same feature sets.

    from src.features import ORIGINATION, LC_GRADE, FICO, IN_LIFE, model_a, model_b
"""

# Known when the loan was made (application data), excluding FICO and LC's grade/pricing.
ORIGINATION = [
    "loan_amnt", "term_months", "emp_length_yrs", "home_ownership", "annual_inc",
    "verification_status", "purpose", "addr_state", "dti", "delinq_2yrs",
    "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "initial_list_status",
    "collections_12_mths_ex_med", "mths_since_last_major_derog", "application_type",
    "acc_now_delinq", "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim",
    "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy", "bc_util",
    "chargeoff_within_12_mths", "delinq_amnt", "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc",
    "mths_since_recent_bc", "mths_since_recent_bc_dlq", "mths_since_recent_inq",
    "mths_since_recent_revol_delinq", "num_accts_ever_120_pd", "num_actv_bc_tl",
    "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats", "num_tl_120dpd_2m",
    "num_tl_30dpd", "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq",
    "percent_bc_gt_75", "pub_rec_bankruptcies", "tax_liens", "tot_hi_cred_lim",
    "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit",
    # engineered
    "credit_hist_months", "loan_to_income", "installment_to_income",
]

# FICO at origination. The "no FICO" experiment removes these AND the in-life FICO below.
FICO = ["fico_range_low", "fico_range_high", "fico_avg"]
FICO_IN_LIFE = ["last_fico_avg", "fico_drift"]

# LendingClub's grade and the pricing set from it. The "no grade" experiment removes all of these,
# otherwise int_rate/installment leak the grade back in.
LC_GRADE = ["grade", "sub_grade", "int_rate", "installment"]

# Loan age at the data snapshot (risk-manager view).
AGE = ["months_on_book", "pct_term_elapsed"]

# In-life payment behaviour. Use with care: the file is a final snapshot, so for charged-off loans
# these show the state AFTER the loan went bad. Model B only, with the leakage caveat in the report.
IN_LIFE = ["out_prncp", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
           "last_pymnt_amnt", "prncp_paid_pct", "late_fee_flag"] + FICO_IN_LIFE

# Never use as features: they exist only because a loan defaulted. Kept in the file for LGD only.
LGD_ONLY = ["recoveries", "collection_recovery_fee"]

TARGET = "default"


def model_a(with_fico=True, with_grade=True):
    """Clean feature set: origination + loan age (+ FICO / grade for the ablation)."""
    cols = ORIGINATION + AGE
    if with_fico:
        cols += FICO
    if with_grade:
        cols += LC_GRADE
    return cols


def model_b(with_fico=True, with_grade=True):
    """Behavioural feature set: Model A + in-life payment features."""
    in_life = IN_LIFE if with_fico else [c for c in IN_LIFE if c not in FICO_IN_LIFE]
    return model_a(with_fico, with_grade) + in_life
