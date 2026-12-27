"""
Flask API for the Fuel Economy (comb08) prediction service.

Endpoints:
  GET  /health   -> {"status": "ok"}
  POST /predict  -> {"comb08_prediction": <float>, "unit": "MPG"}

Example:
  curl -X POST http://localhost:9696/predict \
       -H "Content-Type: application/json" \
       -d '{
             "make": "Toyota",
             "year": 2020,
             "VClass": "Midsize Cars",
             "drive": "Front-Wheel Drive",
             "trany": "Automatic (S6)",
             "displ": 2.5,
             "cylinders": 4.0,
             "fuelType1": "Regular Gasoline",
             "mpgData": "N",
             "is_hybrid": true,
             "is_manual": false,
             "is_turbo": false
           }'
"""

import os
import joblib
from flask import Flask, request, jsonify
from sklearn.feature_extraction import DictVectorizer

MODELS_DIR = "models"
DV_PATH = os.path.join(MODELS_DIR, "dv.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "xgb_model.joblib")

# Load artifacts once at startup
dv: DictVectorizer = joblib.load(DV_PATH)
model = joblib.load(MODEL_PATH)

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    # Basic field validation: all 12 raw features required
    required = [
        "make", "year", "VClass", "drive", "trany",
        "displ", "cylinders", "fuelType1", "mpgData",
        "is_hybrid", "is_manual", "is_turbo",
    ]
    missing = [f for f in required if f not in payload]
    if missing:
        return jsonify({"error": f"missing fields: {missing}"}), 400

    try:
        X = dv.transform([payload])
        pred = float(model.predict(X)[0])
    except Exception as e:
        return jsonify({"error": f"prediction failed: {str(e)}"}), 500

    return jsonify({"comb08_prediction": round(pred, 2), "unit": "MPG"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9696, debug=False)