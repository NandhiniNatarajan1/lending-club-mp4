# Lending Club: predicting defaults (Mini-project 4)

Our angle: **risk manager / portfolio loan trader**. Which loans already on the books will default, how much
we'll lose, and which loans to hold or sell.

## Get the data

The data is too big for git, so it's attached to a GitHub release. The repo only holds the code.

1. Install the GitHub CLI (https://cli.github.com) and sign in once: `gh auth login`
2. From the repo folder:

```
gh release download data-v1 -D data
```

That gives you `data/loans_clean.parquet`. `data/sample.parquet` (50k rows) is already in the repo for
quick tests.

```python
import pandas as pd
df = pd.read_parquet("data/loans_clean.parquet")
```

**On Colab:** upload the parquet to your Drive and read it from there, or run
`!gh release download ...` after `!gh auth login --with-token` using your own token.

If the cleaning changes, there will be a new release (`data-v2`, ...). Always say which version your results use.

## What's in the cleaned file

887,382 loans issued 2007–2015, one row each, 94 columns, as of the data snapshot (Feb 2016). Built by
`src/clean.py` from the four `LoanStats3*` files.

| Split | Loans | Bad rate |
|---|---|---|
| train (issued 2007–2013) | 169,472 | 18.9% |
| test (issued 2014–2015) | 118,396 | 25.8% |
| live portfolio (no outcome yet) | 599,514 | — |

| Column | Meaning |
|---|---|
| `default` | **Target.** 1 = Charged Off, Default, Late 31–120 days. 0 = Fully Paid. Blank = still running |
| `split` | `train` (issued before 2014), `test` (issued 2014–2015), `none` (no outcome yet) |
| `portfolio` | True for live loans (Current, In Grace, Late 16–30). The book we score in Phase 4 |
| `credit_policy_fail` | Loan didn't meet LC's current credit policy (older loans) |

Train only on `split == "train"`, evaluate on `split == "test"`. Never train on `portfolio` loans.

### Feature groups: import them, don't retype them

```python
from src.features import model_a, model_b, TARGET
X_cols = model_a(with_fico=False, with_grade=True)    # the "no FICO" ablation
```

| Group | What | Use |
|---|---|---|
| `ORIGINATION` | Application data + engineered ratios | Always |
| `FICO` | FICO at origination | Removed in "no FICO" |
| `LC_GRADE` | `grade`, `sub_grade`, `int_rate`, `installment` | Removed together in "no grade" |
| `AGE` | `months_on_book`, `pct_term_elapsed` | Model A and B |
| `IN_LIFE` | Payments made, late fees, latest FICO, FICO drift | **Model B only**, with the leakage caveat |
| `LGD_ONLY` | `recoveries`, `collection_recovery_fee` | **Never a feature.** Only for estimating loss given default |

### Cleaning decisions (for the report)

- Dropped: IDs, URLs, free text (`desc`, `title`, `emp_title`), `zip_code`, constant columns, investor-share
  duplicates, and columns more than 95% missing (joint-application and recent-installment fields, mostly 2015 only).
- Dropped because they give away the outcome: `total_pymnt` (includes recoveries), `next_pymnt_d` (blank once
  charged off), raw payment and credit-pull dates.
- Converted: `int_rate`/`revol_util` from "%" text, `term` → `term_months`, `emp_length` → years,
  `earliest_cr_line` → `credit_hist_months`.
- Added: `fico_avg`, `last_fico_avg`, `fico_drift`, `loan_to_income`, `installment_to_income`, `months_on_book`,
  `pct_term_elapsed`, `prncp_paid_pct`, `late_fee_flag`.
- Missing values are **left as NaN** so each model can choose how to handle them (XGBoost handles NaN; the ANN
  and sklearn models need imputation).

### Known caveats

- **Snapshot leakage:** the file is the final state of every loan. For charged-off loans, in-life columns show
  the state after default. That's why `IN_LIFE` is Model B only.
- **Finished-loan bias:** 2014–2015 loans that already finished are mostly early payoffs and early defaults, so
  the test set's bad rate is not the long-run bad rate.
- **Survivorship:** only approved loans are in the data.

## Rebuild the data yourself

Put the raw `LoanStats3*_securev1.csv` files in `data/raw/`, then:

```
pip install -r requirements.txt
python src/clean.py
```

## Layout

```
src/clean.py      raw CSVs -> data/loans_clean.parquet
src/features.py   shared feature lists (Model A / B, ablations)
notebooks/        one notebook per person
data/             gitignored except sample.parquet
```
