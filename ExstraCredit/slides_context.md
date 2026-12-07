# Slide content: Extra Credit (API + front end)

Two slides. Everything below was checked against the live site on 2026-12-07.

---

## Slide 1: Extra Credit #1, the model as a JSON API

**Title:** Deploying the model: a browser URL in, JSON out

**What we used**
- Model: the team's final **XGBoost** (all 73 features, data-v3, test AUC **0.712**), rebuilt with the tuned settings
- Saved for the web: weights with `model.save_model()` (`xgb_model.json`), plus the team's preprocessing as plain
  numbers (`preprocess.json`: caps, blank fills, categories, column order)
- Backend: **Flask** on **PythonAnywhere** (free tier), Python 3.12, xgboost / pandas / numpy

**How it works (one line)**
Browser URL → Flask reads the loan fields → same preprocessing as training → XGBoost → JSON answer

**The URL** (each loan field is a query parameter):
```
https://JadanB.pythonanywhere.com/predict?loan_amnt=5000&term_months=36&annual_inc=120000
  &dti=8&fico_avg=782&grade=A&sub_grade=A2&int_rate=6.5&purpose=credit_card&home_ownership=MORTGAGE ...
```
Fields left out are filled the same way blanks were filled in training.

**The output (real response for this safe borrower)**
```json
{
  "model": "XGBoost, all features (model_a), data-v3",
  "risk_score": 0.0638,
  "predicted_default": false,
  "cutoff": 0.5,
  "note": "class-weighted score: ranks loans, not a calibrated probability"
}
```
It also returns the inputs it used and the fields it filled in.

**Proof it works:** the API gives identical scores to the team's notebook model on all 200,268 test loans
(difference 0), and the live API matched the local model (`api_demo.ipynb`, 300 test loans, AUC 0.712).

---

## Slide 2: Extra Credit #2, the risk-manager web app

**Title:** Loan Risk Monitor: from a raw score to a hold / watch / sell decision

**Link:** **https://JadanB.pythonanywhere.com/**
(demo of a real 2014 loan that defaulted: https://JadanB.pythonanywhere.com/?sample=3)

**Who it's for:** a portfolio risk manager checking a loan already on the book.

**What's new and improved over the raw JSON**
- **A form in plain English** instead of 73 column names: 24 fields in 3 cards, with 42 more optional.
  We measured that the 24 visible fields keep ~97% of the model's power (AUC 0.706 vs 0.712 with all 73).
  Blank fields are filled with a typical borrower's values.
- **A business answer, not a 0.0638 score:**
  - Risk tier and decile, e.g. "Very high risk · decile 10 of 10"
  - How often similar loans actually defaulted: e.g. **12.9%** in 12 months, **2.8×** the 4.6% average
  - "Riskier than 91% of 2014 loans" + a decile bar chart
  - **Recommended action:** Hold / Hold and monitor / Add to watch list / Consider selling
  - **Key drivers:** the top 3 factors raising and lowering this loan's risk (TreeSHAP)
- Same backend: the page sends the inputs to the API (`/assess`) and draws the JSON it gets back.
  The team's raw score and 0.5 flag are still shown.
- Extras: sample loans with their real outcome, print / save as PDF, shareable links, works on phones.

**Suggested visual:** a screenshot of the page with `?sample=3` loaded (the risk card on the right).
