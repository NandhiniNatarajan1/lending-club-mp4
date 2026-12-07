# Upload folder: Lending Club default-risk API + risk-manager web page

The team's final XGBoost (all features, data-v3, test AUC 0.7122) as a GET API, plus a web page for portfolio risk
managers. Live at **https://JadanB.pythonanywhere.com** (files in `/home/JadanB/mysite/`).

| File | What |
|---|---|
| `xgb_model.json` | XGBoost weights (`save_model`) |
| `preprocess.json` | The team preprocessing learned from the training loans (caps, blank fills, categories, column order) |
| `predictor.py` | `model_inputs(url_params)` turns URL strings into model inputs; `predict(url_params)` runs the model |
| `assess.py` | Risk-manager layer on top of `predictor.py`: decile, tier, action, key drivers (TreeSHAP) |
| `frontend.html` | The web page (one file, no external libraries) |
| `frontend_config.json` | Field labels, typical values, book statistics and sample loans used by the page and `assess.py` |
| `flask_app.py` | Routes: `/` (page), `/api`, `/health`, `/features`, `/predict`, `/assess`, `/config` |
| `requirements.txt` | Libraries to install |

Built and checked by `../export_upload.py`: the scores equal the team pipeline's on all 200,268 test loans.
Do not upload the `Screenshot ….png` files that may sit in this folder; they are not part of the app.

## PythonAnywhere steps
1. **Files** tab: upload these files to `/home/JadanB/mysite/` (replace older copies).
2. **Consoles** → Bash (first time only):
   `mkvirtualenv --python=python3.12 lc-env` then `pip install -r ~/mysite/requirements.txt`
3. **Web** tab → Virtualenv `lc-env`. The WSGI configuration file contains only:
   ```python
   import sys
   sys.path.insert(0, "/home/JadanB/mysite")
   from flask_app import app as application
   ```
4. **Reload**, then open https://JadanB.pythonanywhere.com/ (the page) or `/health` (the API).

## Test URLs (verified)
- The page with a real 2014 loan already assessed: `/?sample=0` … `/?sample=3`
- The page with a few fields filled in: `/?loan_amnt=15000&term_months=60&sub_grade=D2&annual_inc=45000&fico=672&dti=28.5`
- The team model's raw output for a safe borrower (grade A, FICO 782) → `risk_score` 0.0638, `predicted_default` false:
  ```
  /predict?loan_amnt=5000&term_months=36&emp_length_yrs=10&home_ownership=MORTGAGE&annual_inc=120000&verification_status=Not%20Verified&purpose=credit_card&addr_state=CA&dti=8&revol_util=20&fico_range_low=780&fico_range_high=784&fico_avg=782&grade=A&sub_grade=A2&int_rate=6.5&installment=153&installment_to_income=0.0153&loan_to_income=0.0417&credit_hist_months=240
  ```
- The same inputs with the risk-manager view: replace `/predict` with `/assess`.

On `/predict` and `/assess`, fields left out are filled the way blanks were filled in training (and set the
missing-data flags). The web page instead sends typical values explicitly. `risk_score` is the team model's
raw class-weighted score: it ranks loans but is not a calibrated probability. `predicted_default` uses the
team's 0.5 cutoff.
