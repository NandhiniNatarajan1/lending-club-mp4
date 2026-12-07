"""Flask app for the team's XGBoost (12-month default risk): the risk-manager web page plus the JSON API.

  /                             the front end (frontend.html): a form for a loan -> risk card
  /api                          list of the API endpoints
  /health                       model info
  /features                     the 73 accepted query parameters and the allowed category values
  /predict?loan_amnt=...&...    the team model's output: risk score + default / no-default call
  /assess?loan_amnt=...&...     same inputs; adds the risk-manager view (decile, tier, action, key drivers)
  /config                       the form's field labels, typical values and book statistics (frontend_config.json)

Local test (from inside this folder):  python flask_app.py  ->  http://127.0.0.1:5055/
(port 5000 is taken by AirPlay on macOS)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from flask import Flask, jsonify, request, send_from_directory

import assess as risk
import predictor

app = Flask(__name__)
app.json.sort_keys = False   # keep the readable key order in the JSON responses
application = app            # for the PythonAnywhere WSGI file


@app.after_request
def allow_cross_origin(response):
    """Lets the page (or a notebook) call the API from another origin, e.g. frontend.html opened as a local file."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


@app.get("/")
def home():
    return send_from_directory(HERE, "frontend.html")


@app.get("/api")
def api_index():
    return jsonify(
        message="Lending Club 12-month default risk API (team XGBoost, test AUC 0.7122)",
        endpoints={
            "/": "web page for risk managers",
            "/health": "model info",
            "/features": "the 73 accepted query parameters and allowed text values",
            "/predict?loan_amnt=...&grade=...": "risk score + default / no-default call (team model output)",
            "/assess?loan_amnt=...&grade=...": "same inputs; adds decile, tier, action and key drivers",
            "/config": "field labels, typical values and book statistics used by the web page",
        },
        example="/assess?loan_amnt=5000&term_months=36&annual_inc=120000&dti=8&fico_avg=782&grade=A&sub_grade=A2&int_rate=6.5",
    )


@app.get("/config")
def config():
    return send_from_directory(HERE, "frontend_config.json")


@app.get("/health")
def health():
    return jsonify(status="ok", **predictor.P["info"], cutoff=predictor.CUTOFF)


@app.get("/features")
def features():
    return jsonify(features=predictor.FEATURES, text_fields=sorted(predictor.TEXT_COLS),
                   categories=predictor.CATEGORIES | {k: list(v) for k, v in predictor.ORDINAL.items()})


@app.get("/predict")
def predict():
    out = predictor.predict(request.args)
    return jsonify(out), (400 if "error" in out else 200)


@app.get("/assess")
def assess():
    out = risk.assess(request.args)
    return jsonify(out), (400 if "error" in out else 200)


if __name__ == "__main__":
    app.run(port=5055, debug=False)
