# Lending Club: predicting defaults (Mini-project 4)

Our angle: **risk manager / portfolio loan trader**. Which loans already on the books will default, how much
we'll lose, and which loans to hold or sell.

## Get the data

The data is too big for git, so it's attached to a GitHub release. The repo only holds the code.

1. Install the GitHub CLI (https://cli.github.com) and sign in once: `gh auth login`
2. From the repo folder:

```
gh release download data-v3 -D data --clobber
```

That gives you `data/loans_clean.parquet`. `data/sample.parquet` (50k rows) is already in the repo for
quick tests.

**On Colab:** upload the parquet to your Drive and read it from there, or run
`!gh release download ...` after `!gh auth login --with-token` using your own token.

Always say which data version your results use.

| Version | Change |
|---|---|
| `data-v1` | **Don't use.** Train 2007–2013: bureau fields blank for every pre-2013 loan |
| `data-v2` | **Don't use.** Target counted finished loans only (selection bias); loan age and a price proxy leaked |
| `data-v3` | **Current.** 12-month target, no selection, leaks removed (see below) |

## What's in the cleaned file

887,382 loans issued 2007–2015, one row each, 94 columns, as of the data snapshot (Feb 2016). Built by
`src/clean.py` from the four `LoanStats3*` files.

### Target: default within 12 months

`default` = 1 if the loan ended badly (Charged Off, Default, Late 31–120 days) **and its last payment came within
12 months of issue**. Otherwise 0: paid off, still current, or went bad later. A loan is labelled only if it was
at least 16 months old at the snapshot (12 months + 4 for a missed payment to show up), so loans issued through
Oct 2014 are labelled and newer ones are `too_new`.

Every loan in a labelled cohort counts, finished or still running, so there is no selection on loans that happened
to finish by Feb 2016. A 12-month default probability is also the standard measure a bank's risk team uses.

| Split | Issued | Loans | Bad rate |
|---|---|---|---|
| `train` | Sep 2012 – Dec 2013 | 159,554 | 4.3% |
| `test` | Jan 2014 – Oct 2014 | 200,268 | 4.6% |
| `pre_bureau` | 2007 – Aug 2012 | 71,104 | 5.1% |
| `too_new` | after Oct 2014 | 456,456 | — (no label) |

Bad rate by issue year: 2012 5.0%, 2013 4.2%, 2014 4.6% (2007–2008 were 8.3–8.5%, during the financial crisis). It stays flat, which is the check that selection is gone.

| Column | Meaning |
|---|---|
| `default` | **Target**, 12-month default (above). Blank = `too_new` |
| `split` | `train`, `test`, `pre_bureau`, `too_new` |
| `portfolio` | True for loans still running in Feb 2016 (Current, In Grace, Late 16–30): the book we score. A portfolio loan can be in train/test too, with its 12-month outcome |
| `loan_status` | Final status in Feb 2016. Use it for LGD (charged-off loans), not as a feature |

Train only on `split == "train"`, evaluate on `split == "test"`.

**Why train starts Sep 2012:** LendingClub started recording the credit-bureau columns (`tot_cur_bal`, `bc_util`,
`num_*`, `mo_sin_*`...) with loans issued Sep 2012. Every earlier loan has them blank. `pre_bureau` is kept only
for the no-bureau experiment: train on `pre_bureau` + `train` with `no_bureau()` features, to measure what the
bureau data adds.

## Feature groups: import them, don't retype them

```python
from src.features import model_a, no_bureau, TARGET
cols = model_a(with_fico=False, with_grade=True)    # the "no FICO" ablation
```

| Group | What | Use |
|---|---|---|
| `ORIGINATION` | Application data, bureau fields, `credit_hist_months`, `loan_to_income` | Always |
| `FICO` | FICO at origination | Removed in "no FICO" |
| `LC_GRADE` | `grade`, `sub_grade`, `int_rate`, `installment`, `installment_to_income` | Removed together in "no grade" |
| `BUREAU` | The 37 fields recorded from Sep 2012 | Removed by `no_bureau()` |
| `AGE` | `months_on_book`, `pct_term_elapsed` (age at the snapshot) | **Not a feature.** Describes the live portfolio |
| `IN_LIFE` | Payments made, late fees, latest FICO | **Not a feature.** Shows Feb 2016, after the 12-month window |
| `LGD_ONLY` | `recoveries`, `collection_recovery_fee` | **Not a feature.** Only for loss given default |

The FICO/grade comparison is 4 models × 4 sets: `model_a()`, `model_a(with_fico=False)`,
`model_a(with_grade=False)`, `model_a(False, False)`.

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

| Step | Rule |
|---|---|
| Cap | Every number capped at the 1st and 99th percentile of train |
| Blanks, "never happened" | `mths_since_*` → 999 (e.g. never delinquent) |
| Other blanks | Train median |
| Missing flags | `<col>_missing` = 1 for every column that had blanks in train |
| Grades | Ordinal: `grade` A=1…G=7, `sub_grade` A1=1…G5=35 |
| Categories | One-hot, columns fixed from train; a category never seen in train becomes all zeros |
| Scale (ANN only) | Standardize the non-0/1 columns with train mean and std |

**Class imbalance:** about 4–5% of loans are bad. Use class weights (`scale_pos_weight` in XGBoost), and report
PR-AUC as well as ROC-AUC.

## Cleaning decisions (for the report)

- Dropped: IDs, URLs, free text (`desc`, `title`, `emp_title`), `zip_code`, constant columns, investor-share
  duplicates, and columns more than 95% missing (joint-application and recent-installment fields).
- Dropped because they give away the outcome: `total_pymnt` (includes recoveries), `next_pymnt_d` (blank once
  charged off), raw payment and credit-pull dates.
- Converted: `int_rate`/`revol_util` from "%" text, `term` → `term_months`, `emp_length` → years,
  `earliest_cr_line` → `credit_hist_months`.
- Merged tiny groups: `home_ownership` NONE/ANY → OTHER (228 loans), `purpose` educational → other (423 loans).
- Checked: no duplicate loans or rows, no infinite values.

### Fixed in data-v3 (found in a review of v2)

| Problem in v2 | Evidence | Fix |
|---|---|---|
| Loan-age leak: `months_on_book` ran to the last payment, so it recorded how loans ended | Train loans with 0 months: 95.7% bad; 35+ months: 1.7% | Age now measured to the snapshot for every loan, and not a feature |
| Price leak: `installment_to_income` ÷ `loan_to_income` = annuity factor = interest rate | Rank correlation with `int_rate`: 0.998 (36-month), 0.994 (60-month) | Moved to `LC_GRADE` |
| Selection: only loans finished by Feb 2016 were kept | 62% of 2013, 36% of 2014, 9% of 2015 36-month loans, mostly early payoffs and early defaults | 12-month target over every loan in a cohort |
| Late loans counted as bad | 31% of test bads | Under the 12-month target, late loans count only if they stopped paying in the first 12 months |

`tests/test_features.py` guards against all four: no outcome columns in any feature set, no price proxy in the
"no grade" set, no single feature with an AUC above 0.75, and a flat bad rate across years.

### Known caveats

- **12 months from issue:** the target is default in a loan's first 12 months. For older live loans, read it as
  an approximation of "the next 12 months".
- **Cured loans:** a loan that fell behind in its first year and then caught up counts as good; the file only shows
  the final status.
- **Survivorship:** only approved loans are in the data.

## Rebuild the data yourself

Put the raw `LoanStats3*_securev1.csv` files in `data/raw/`, then:

```
pip install -r requirements.txt
python src/clean.py
python -m pytest tests
```

## Layout

```
src/clean.py      raw CSVs -> data/loans_clean.parquet
src/features.py   shared feature lists (FICO / grade / bureau experiments)
src/preprocess.py shared preprocessing (fit on train only)
tests/            leak guards and preprocessing tests
notebooks/        one notebook per person
data/             gitignored except sample.parquet
```
