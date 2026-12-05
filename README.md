# Lending Club: predicting defaults (Mini-project 4)

Our angle: **risk manager / portfolio loan trader**. Which loans already on the books will default, how much
we'll lose, and which loans to hold or sell.

## Get the data

The data is too big for git, so it's attached to a GitHub release. The repo only holds the code.

1. Install the GitHub CLI (https://cli.github.com) and sign in once: `gh auth login`
2. From the repo folder:

```
gh release download data-v2 -D data --clobber
```

That gives you `data/loans_clean.parquet`. `data/sample.parquet` (50k rows) is already in the repo for
quick tests.

```python
import pandas as pd
df = pd.read_parquet("data/loans_clean.parquet")
```

**On Colab:** upload the parquet to your Drive and read it from there, or run
`!gh release download ...` after `!gh auth login --with-token` using your own token.

If the cleaning changes, there will be a new release (`data-v3`, ...). Always say which version your results use.

| Version | Change |
|---|---|
| `data-v1` | First cleaned file. Train = 2007–2013. **Don't use:** bureau fields are blank for every pre-2013 loan |
| `data-v2` | **Current.** Train = 2013 only, tiny categories merged, shared `src/preprocess.py` |

## What's in the cleaned file

887,382 loans issued 2007–2015, one row each, 94 columns, as of the data snapshot (Feb 2016). Built by
`src/clean.py` from the four `LoanStats3*` files.

| Split | Loans | Bad rate |
|---|---|---|
| `train` (issued 2013) | 78,717 | 21.9% |
| `test` (issued 2014–2015) | 118,396 | 25.8% |
| `pre2013` (finished, issued 2007–2012) | 90,755 | 16.3% |
| `none` = live portfolio (no outcome yet) | 599,514 | — |

| Column | Meaning |
|---|---|
| `default` | **Target.** 1 = Charged Off, Default, Late 31–120 days. 0 = Fully Paid. Blank = still running |
| `split` | `train`, `test`, `pre2013`, `none` (see above) |
| `portfolio` | True for live loans (Current, In Grace, Late 16–30). The book we score in Phase 4 |
| `credit_policy_fail` | Loan didn't meet LC's current credit policy (pre-2013 only) |

Train only on `split == "train"`, evaluate on `split == "test"`. Never train on `portfolio` loans.

**Why train on 2013 only:** the credit-bureau columns (`tot_cur_bal`, `bc_util`, `num_*`, `mo_sin_*`...) were
not collected before 2013. Every pre-2013 loan has them blank, while 99.4% of the live portfolio has them. Training
on older loans would teach the models "blank = old loan", a pattern that never shows up in test or the portfolio.
`pre2013` is kept only for one extra experiment: train on 2007–2013 *without* the bureau columns, to measure how
much the bureau data adds.

## Preprocessing: everyone uses the same one

`src/preprocess.py` fills blanks, caps extreme values and encodes categories. It learns its numbers (medians,
percentiles, categories) **from train only**, so test data never leaks into training. Don't do your own cleaning
in your notebook.

```python
from src.features import model_a
from src.preprocess import Preprocessor, load_split

X_tr, y_tr, X_te, y_te = load_split("data/loans_clean.parquet", model_a())

pre = Preprocessor()                  # Random Forest, AdaBoost, XGBoost
pre = Preprocessor(scale=True)        # ANN (standardizes the numbers)
pre = Preprocessor(impute=False)      # optional extra row: XGBoost on raw blanks

Xtr = pre.fit_transform(X_tr)         # fit on train ONLY
Xte = pre.transform(X_te)             # then apply to test / portfolio
```

For the API, put it in a pipeline with the model so raw inputs go in: `Pipeline([("pre", Preprocessor()), ("model", xgb)])`
and save it with `joblib.dump`.

What it does, in order:

| Step | Rule |
|---|---|
| Cap | Every number capped at the 1st and 99th percentile of train (`annual_inc` up to $8.7M, `revol_util` up to 892%) |
| Blanks, "never happened" | `mths_since_*` → 999 (e.g. never delinquent) |
| Other blanks | Train median |
| Missing flags | `<col>_missing` = 1 for every column that had blanks in train, so models can still use "was blank" |
| Grades | Ordinal: `grade` A=1…G=7, `sub_grade` A1=1…G5=35 |
| Categories | One-hot, columns fixed from train; a category never seen in train becomes all zeros |
| Scale (ANN only) | Standardize the non-0/1 columns with train mean and std |

Output is a float32 DataFrame with the same columns every time.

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
- Merged tiny groups: `home_ownership` NONE/ANY → OTHER (228 loans), `purpose` educational → other (423 loans).
- Checked: no duplicate loans or rows, no infinite values, no negative ages. The only negatives are in
  `fico_drift`, which is expected (FICO went down).
- Blanks, extreme values and encoding are handled in `src/preprocess.py`, fitted on train only (see above).

### Known caveats

- **Snapshot leakage:** the file is the final state of every loan. For charged-off loans, in-life columns show
  the state after default. That's why `IN_LIFE` is Model B only.
- **Finished-loan bias:** only 58% of 2013 loans (and fewer from 2014–2015) have finished. The ones still running
  are mostly good loans, so finished loans look riskier than the whole vintage. Ranking metrics (AUC, KS) are still
  fair; predicted default probabilities run high, so recalibrate or call dollar losses conservative.
- **Survivorship:** only approved loans are in the data.

## Rebuild the data yourself

Put the raw `LoanStats3*_securev1.csv` files in `data/raw/`, then:

```
pip install -r requirements.txt
python src/clean.py
python -m pytest tests     # checks the preprocessing
```

## Layout

```
src/clean.py      raw CSVs -> data/loans_clean.parquet
src/features.py   shared feature lists (Model A / B, ablations)
src/preprocess.py shared preprocessing (fit on train only)
tests/            tests for the preprocessing
notebooks/        one notebook per person
data/             gitignored except sample.parquet
```
