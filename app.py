from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

FEATURES = [
    "cycle", "voltage", "current", "temperature",
    "capacity", "charge_time", "discharge_time", "internal_resistance",
]

app = Flask(__name__)

soh_model = joblib.load(MODEL_DIR / "soh_model.pkl")
rul_model = joblib.load(MODEL_DIR / "rul_model.pkl")
risk_model = joblib.load(MODEL_DIR / "risk_model.pkl")


def recommend(soh, rul, risk, temperature, internal_resistance):
    tips = []
    if soh < 60:
        tips.append("Battery is weak. Schedule a service inspection or replacement check.")
    elif soh < 80:
        tips.append("Battery health is moderate. Monitor regularly and avoid aggressive fast charging.")
    else:
        tips.append("Battery health is good. Continue normal usage.")
    if temperature > 42:
        tips.append("High temperature detected. Improve cooling and avoid heavy load operation.")
    if internal_resistance > 0.08:
        tips.append("Internal resistance is high. Cell imbalance or aging may be present.")
    if rul < 150:
        tips.append("Remaining useful life is low. Plan preventive maintenance.")
    if risk == "High":
        tips.append("High failure risk. Immediate maintenance alert recommended.")
    return tips


def predict_battery(data):
    row = pd.DataFrame([data], columns=FEATURES)
    soh = float(soh_model.predict(row)[0])
    soh = max(0.0, min(100.0, soh))
    rul = max(0, int(rul_model.predict(row)[0]))
    risk_class = int(risk_model.predict(row)[0])
    risk = "High" if risk_class == 1 or soh < 65 else "Medium" if soh < 80 else "Low"
    status = "Good" if soh >= 80 else "Moderate" if soh >= 60 else "Poor"
    return {
        "soh": round(soh, 1),
        "rul": rul,
        "risk": risk,
        "status": status,
        "recommendation": recommend(soh, rul, risk, data["temperature"], data["internal_resistance"]),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True) or {}
    try:
        data = {key: float(payload[key]) for key in FEATURES}
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please fill in every field with a valid number."}), 400

    result = predict_battery(data)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
