"""Human-readable spec for the risk-manager front end (Extra Credit #2).

Every one of the model's 73 input columns is covered exactly once, by one of:
  - a form field (plain-English label, card, unit, help text),
  - a derived column the page computes from other fields (DERIVED),
  - a constant (CONSTANTS).

export_upload.py merges this spec with numbers learned from the data (typical values, importance shares, the
2014 book's decile table) into upload/frontend_config.json, which both upload/frontend.html and upload/assess.py read.

Field kinds (how a value is entered and shown):
  money    dollars                     percent   a percentage, entered as 16.5 for 16.5%
  count    a whole number              months    a number of months
  years    years, stored as months     fico      one FICO score, stored as LendingClub's 5-point band
  select   a list of options; numeric selects (term, years employed) send the number
"""

# Cards in page order. The first three are always open; "full" is collapsed and optional.
CARDS = [
    {"id": "loan", "title": "Loan", "subtitle": "Terms of the loan on the book"},
    {"id": "borrower", "title": "Borrower", "subtitle": "As reported at origination"},
    {"id": "activity", "title": "Credit file highlights",
     "subtitle": "Recent credit activity: the bureau fields the model relies on most"},
    {"id": "full", "title": "Full credit file", "collapsed": True,
     "subtitle": "Optional. Anything left blank is set to a typical 2012–13 borrower"},
]

# Sub-groups inside the collapsed "full" card, in display order.
FULL_GROUPS = ["Delinquency & public records", "Balances & limits", "Accounts & account ages", "Listing details"]

NOT_PROVIDED = "__na__"   # select value meaning "not provided": sent as a blank, as in the LendingClub file

PURPOSES = {
    "debt_consolidation": "Debt consolidation", "credit_card": "Credit card refinancing",
    "home_improvement": "Home improvement", "major_purchase": "Major purchase", "small_business": "Small business",
    "car": "Car", "medical": "Medical", "moving": "Moving", "house": "Home purchase", "vacation": "Vacation",
    "wedding": "Wedding", "renewable_energy": "Renewable energy", "other": "Other",
}

STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

SUB_GRADES = [g + str(i) for g in "ABCDEFG" for i in range(1, 6)]


def _f(key, label, card, kind, help=None, columns=None, group=None, options=None, step=None, min=0, max=None):
    field = {"key": key, "label": label, "card": card, "kind": kind, "columns": columns or [key]}
    if help:
        field["help"] = help
    if group:
        field["group"] = group
    if options is not None:
        field["options"] = [[str(v), text] for v, text in options]
    field["never"] = key.startswith("mths_since_")   # "Never" toggle: blank in the data = the event never happened
    field["step"] = step or {"money": 1, "percent": 0.01, "count": 1, "months": 1, "years": 0.1, "fico": 1}.get(kind)
    field["min"], field["max"] = min, max
    return field


D, B, A, L = FULL_GROUPS   # short names for the full-card groups

FIELDS = [
    # ---- Loan -------------------------------------------------------------------------------------------------
    _f("loan_amnt", "Loan amount", "loan", "money", "Amount originally lent."),
    _f("term_months", "Term", "loan", "select", options=[(36, "36 months"), (60, "60 months")]),
    _f("sub_grade", "LendingClub sub-grade", "loan", "select",
       "LendingClub's rating at origination, from A1 (safest) to G5. Also sets the letter grade.",
       columns=["sub_grade", "grade"], options=[(s, s) for s in SUB_GRADES]),
    _f("int_rate", "Interest rate", "loan", "percent", "Leave blank to use the typical rate for the sub-grade.",
       max=40),
    _f("purpose", "Loan purpose", "loan", "select", options=list(PURPOSES.items())),
    # ---- Borrower ---------------------------------------------------------------------------------------------
    _f("annual_inc", "Annual income", "borrower", "money", "Stated at application."),
    _f("dti", "Debt-to-income ratio", "borrower", "percent",
       "Monthly debt payments, excluding the mortgage and this loan, divided by monthly income.", max=100),
    _f("fico", "FICO score", "borrower", "fico",
       "At origination. LendingClub required at least 660; stored as its 5-point band (e.g. 740–744).",
       columns=["fico_range_low", "fico_range_high", "fico_avg"], min=300, max=850),
    _f("emp_length_yrs", "Years employed", "borrower", "select",
       options=[(0, "Less than 1 year"), (1, "1 year")] + [(n, f"{n} years") for n in range(2, 10)]
               + [(10, "10+ years"), (NOT_PROVIDED, "Not provided")]),
    _f("home_ownership", "Home ownership", "borrower", "select",
       options=[("MORTGAGE", "Mortgage"), ("RENT", "Rent"), ("OWN", "Own outright"), ("OTHER", "Other")]),
    _f("verification_status", "Income verification", "borrower", "select",
       "Whether LendingClub checked the stated income.",
       options=[("Not Verified", "Not verified"), ("Source Verified", "Income source verified"),
                ("Verified", "Income verified")]),
    _f("addr_state", "State", "borrower", "select", options=sorted(STATES.items(), key=lambda kv: kv[1])),
    # ---- Credit file highlights (the bureau fields with the most model weight) --------------------------------
    _f("acc_open_past_24mths", "Accounts opened, last 24 months", "activity", "count",
       "New credit lines in the last 2 years: the model's strongest credit-bureau signal."),
    _f("num_tl_op_past_12m", "Accounts opened, last 12 months", "activity", "count"),
    _f("inq_last_6mths", "Credit inquiries, last 6 months", "activity", "count",
       "Hard credit checks, excluding auto and mortgage."),
    _f("mths_since_recent_inq", "Months since latest inquiry", "activity", "months",
       "Tick Never if no inquiry is on file."),
    _f("pct_tl_nvr_dlq", "Accounts never late", "activity", "percent", "Share of all accounts never paid late.",
       max=100),
    _f("percent_bc_gt_75", "Bankcards over 75% of limit", "activity", "percent",
       "Share of the borrower's bankcards using more than 75% of their limit.", max=100),
    _f("revol_util", "Revolving utilization", "activity", "percent", "Revolving balance divided by revolving limit.",
       max=150),
    _f("num_actv_rev_tl", "Active revolving accounts", "activity", "count"),
    _f("total_il_high_credit_limit", "Installment credit limit", "activity", "money",
       "Combined original amount of installment loans, such as auto and student loans."),
    _f("mths_since_recent_bc", "Months since newest bankcard", "activity", "months"),
    _f("mo_sin_rcnt_rev_tl_op", "Months since newest revolving account", "activity", "months"),
    _f("credit_hist_years", "Length of credit history", "activity", "years",
       "Years since the borrower's first credit line.", columns=["credit_hist_months"]),
    # ---- Full credit file: delinquency & public records ------------------------------------------------------
    _f("delinq_2yrs", "Delinquencies, last 2 years", "full", "count", "Times 30+ days late.", group=D),
    _f("mths_since_last_delinq", "Months since last delinquency", "full", "months", group=D),
    _f("num_tl_30dpd", "Accounts 30 days late now", "full", "count", group=D),
    _f("num_tl_90g_dpd_24m", "Accounts 90+ days late, last 24 months", "full", "count", group=D),
    _f("num_tl_120dpd_2m", "Accounts 120+ days late, last 2 months", "full", "count", group=D),
    _f("num_accts_ever_120_pd", "Accounts ever 120+ days late", "full", "count", group=D),
    _f("mths_since_last_major_derog", "Months since last 90+ day rating", "full", "months", group=D),
    _f("mths_since_recent_bc_dlq", "Months since last bankcard delinquency", "full", "months", group=D),
    _f("mths_since_recent_revol_delinq", "Months since last revolving delinquency", "full", "months", group=D),
    _f("acc_now_delinq", "Accounts delinquent now", "full", "count", group=D),
    _f("delinq_amnt", "Past-due amount owed", "full", "money", group=D),
    _f("chargeoff_within_12_mths", "Charge-offs, last 12 months", "full", "count", group=D),
    _f("collections_12_mths_ex_med", "Collections, last 12 months (non-medical)", "full", "count", group=D),
    _f("tot_coll_amt", "Total collections owed", "full", "money", group=D),
    _f("pub_rec", "Derogatory public records", "full", "count", group=D),
    _f("mths_since_last_record", "Months since last public record", "full", "months", group=D),
    _f("pub_rec_bankruptcies", "Bankruptcies", "full", "count", group=D),
    _f("tax_liens", "Tax liens", "full", "count", group=D),
    # ---- Full credit file: balances & limits -------------------------------------------------------------------
    _f("revol_bal", "Revolving balance", "full", "money", group=B),
    _f("tot_cur_bal", "Total balance, all accounts", "full", "money", group=B),
    _f("total_bal_ex_mort", "Total balance excluding mortgage", "full", "money", group=B),
    _f("avg_cur_bal", "Average balance per account", "full", "money", group=B),
    _f("tot_hi_cred_lim", "Total credit limit", "full", "money", group=B),
    _f("total_rev_hi_lim", "Revolving credit limit", "full", "money", group=B),
    _f("total_bc_limit", "Bankcard credit limit", "full", "money", group=B),
    _f("bc_open_to_buy", "Unused bankcard credit", "full", "money", group=B),
    _f("bc_util", "Bankcard utilization", "full", "percent", group=B, max=150),
    # ---- Full credit file: accounts & account ages -------------------------------------------------------------
    _f("open_acc", "Open credit lines", "full", "count", group=A),
    _f("total_acc", "Total credit lines (ever)", "full", "count", group=A),
    _f("num_sats", "Accounts in good standing", "full", "count", group=A),
    _f("num_rev_accts", "Revolving accounts (ever)", "full", "count", group=A),
    _f("num_op_rev_tl", "Open revolving accounts", "full", "count", group=A),
    _f("num_rev_tl_bal_gt_0", "Revolving accounts with a balance", "full", "count", group=A),
    _f("num_bc_tl", "Bankcard accounts (ever)", "full", "count", group=A),
    _f("num_bc_sats", "Bankcards in good standing", "full", "count", group=A),
    _f("num_actv_bc_tl", "Active bankcards", "full", "count", group=A),
    _f("num_il_tl", "Installment accounts (ever)", "full", "count", group=A),
    _f("mort_acc", "Mortgage accounts", "full", "count", group=A),
    _f("mo_sin_rcnt_tl", "Months since newest account", "full", "months", group=A),
    _f("mo_sin_old_rev_tl_op", "Age of oldest revolving account", "full", "months", "In months.", group=A),
    _f("mo_sin_old_il_acct", "Age of oldest installment account", "full", "months", "In months.", group=A),
    # ---- Full credit file: listing details ---------------------------------------------------------------------
    _f("initial_list_status", "Initial listing", "full", "select", group=L,
       options=[("f", "Fractional (sold as notes)"), ("w", "Whole loan")]),
]

# Columns the page computes from other fields (column -> the form fields it depends on).
DERIVED = {
    "installment": ["loan_amnt", "int_rate", "term_months"],                      # annuity formula, to the cent
    "installment_to_income": ["loan_amnt", "int_rate", "term_months", "annual_inc"],  # 12 x installment / income
    "loan_to_income": ["loan_amnt", "annual_inc"],                                # loan amount / income
}

# Columns with a single value in the training data: always sent, never shown.
CONSTANTS = {"application_type": "INDIVIDUAL"}

# Factors for the "key drivers" panel. Columns not listed here are their own factor, named by their form field.
# display = the column whose value is shown next to the factor; kind = how that value is formatted.
FACTOR_GROUPS = {
    "fico": {"label": "FICO score", "columns": ["fico_range_low", "fico_range_high", "fico_avg"],
             "display": "fico_avg", "kind": "fico"},
    "sub_grade": {"label": "LendingClub sub-grade", "columns": ["sub_grade", "grade"], "display": "sub_grade",
                  "kind": "text"},
    "payment_burden": {"label": "Monthly payment vs income", "columns": ["installment", "installment_to_income"],
                       "display": "installment_to_income", "kind": "ratio_pct", "suffix": " of income"},
    "loan_to_income": {"label": "Loan amount vs income", "columns": ["loan_to_income"], "display": "loan_to_income",
                       "kind": "ratio_pct", "suffix": " of annual income"},
    "credit_hist": {"label": "Length of credit history", "columns": ["credit_hist_months"],
                    "display": "credit_hist_months", "kind": "months_as_years"},
    "application_type": {"label": "Application type", "columns": ["application_type"],
                         "display": "application_type", "kind": "text"},
}
