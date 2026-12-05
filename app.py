import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from predict import predict_battery, FEATURES

app = Flask(__name__)

DEFAULTS = {
    "cycle": "",
    "voltage": "",
    "current": "",
    "temperature": "",
    "capacity": "",
    "charge_time": "",
    "discharge_time": "",
    "internal_resistance": "",
}

@app.route("/")
def index():
    return render_template(
        "index.html",
        values=DEFAULTS,
        result=None
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    inputs = {k: float(data[k]) for k in FEATURES}
    result = predict_battery(inputs)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
