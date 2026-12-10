"""Scoring API: raw job measurements in, failure probability out."""
import os
from flask import Flask, jsonify, request
import joblib
from inference import load_artifacts, prepare

PRE_PATH = os.environ.get("PREPROCESSOR_PATH", "models/preprocessor.joblib")
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
THRESHOLD = float(os.environ.get("THRESHOLD", "0.5"))

app = Flask(__name__)
ART = load_artifacts(PRE_PATH)
BUNDLE = joblib.load(MODEL_PATH)
MODEL = BUNDLE["model"]


@app.get("/health")
def health():
    return jsonify(status="ok", model_version=BUNDLE.get("version", "unknown"))


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if body is None:
        return jsonify(error="body must be JSON"), 400
    records = body if isinstance(body, list) else [body]
    if not records or not all(isinstance(r, dict) for r in records):
        return jsonify(error="send one job object or a list of job objects"), 400
    X = prepare(records, ART)
    probs = MODEL.predict_proba(X[BUNDLE["features"]])[:, 1]
    out = [{"failure_probability": round(float(p), 4), "predicted_failure": bool(p >= THRESHOLD)} for p in probs]
    return jsonify(out[0] if not isinstance(body, list) else out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
