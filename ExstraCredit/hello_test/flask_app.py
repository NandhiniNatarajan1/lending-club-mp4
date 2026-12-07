"""Smallest possible Flask app, to check the PythonAnywhere setup works before deploying the model.

No pandas, no xgboost: if this times out, the problem is the web-app setup, not the model.

  /                 hello message
  /add?a=2&b=3      {"a": 2.0, "b": 3.0, "sum": 5.0}

PythonAnywhere WSGI file:
    import sys
    sys.path.insert(0, "/home/<username>/hello")
    from flask_app import app as application
"""
from flask import Flask, jsonify, request

app = Flask(__name__)
application = app


@app.get("/")
def home():
    return "Hello, the API is running. Try /add?a=2&b=3"


@app.get("/add")
def add():
    try:
        a = float(request.args.get("a", ""))
        b = float(request.args.get("b", ""))
    except ValueError:
        return jsonify(error="give two numbers, e.g. /add?a=2&b=3"), 400
    return jsonify(a=a, b=b, sum=a + b)


if __name__ == "__main__":
    app.run(port=5055)
