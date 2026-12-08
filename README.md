# VoltPulse – Smart EV Battery Health Predictor

VoltPulse is a responsive, machine-learning-based web application for Electric Vehicle (EV) battery health diagnostics. Users manually enter eight battery operating parameters through a clean White & Olive Green automotive dashboard and receive real-time estimates for **State of Health (SOH)**, **Remaining Useful Life (RUL)**, **Battery Failure Risk**, **Battery Condition**, visualizations, and **Intelligent Maintenance Recommendations**.

> **Zero External Dataset Dependency:** Per project requirements, VoltPulse does **not** load, store, or execute any external CSV/MAT datasets. Instead, its three Scikit-learn Random Forest models are trained on an in-memory physics-based lithium-ion battery degradation calibration pipeline (`in_memory_physics_calibrated`) and run live inference directly on manual user inputs.

---

## Features

- **Live Manual Telemetry Assessment:** Clean 8-field input form (`Cycle Count`, `Voltage`, `Current`, `Temperature`, `Capacity`, `Charge Time`, `Usage Time (min)`, and `Internal Resistance`) with zero pre-loaded preset data, plus a **Live Session Assessment Log** that records only your submitted live readings during the session.
- **Feature Compatibility Mapping:** Displays `Usage Time (min)` in the frontend (with an explanatory tooltip) and maps it internally to `discharge_time` in exact `FEATURE_ORDER`.
- **Three Trained Random Forest Models:**
  - `RandomForestRegressor` for State of Health (`SOH %`)
  - `RandomForestRegressor` for Remaining Useful Life (`RUL` in cycles to 70% SOH EOL)
  - `RandomForestClassifier` for Failure Risk (`Low Risk`, `Medium Risk`, `High Risk`) with uncalibrated model class confidence
- **Strict Validation (Frontend + Backend):** Rejects missing values, non-numeric strings, booleans, `NaN`/`Infinity`, non-integer cycle counts, and out-of-range inputs without silent modification.
- **White & Olive Green Responsive UI:** Mobile-first CSS Grid/Flexbox dashboard (`#F8F9F5`, `#FFFFFF`, `#65733B`, `#414C27`) with interactive Chart.js visualizations (SOH Gauge, Operating Parameter Scale Chart, and Model Performance Chart).
- **Prioritized Maintenance Recommendations:** Dynamic guidance generated from both predicted diagnostics and submitted operating inputs.

---

## Technology Stack

- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API), Chart.js 4, Font Awesome 6
- **Backend:** Python 3.10+ (tested on Python 3.14.2), Flask 3.1+
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `RandomForestClassifier`), Pandas, NumPy, Joblib
- **Testing:** Pytest

---

## Project Structure

```text
Antigravity_VoltPlus/
├── app.py                        # Flask application and REST API (/api/predict, /api/metrics, /api/health)
├── requirements.txt              # Python package dependencies
├── README.md                     # Project documentation and setup guide
├── .gitignore
├── models/
│   ├── soh_model.pkl             # Trained SOH RandomForestRegressor
│   ├── rul_model.pkl             # Trained RUL RandomForestRegressor
│   ├── risk_model.pkl            # Trained Failure Risk RandomForestClassifier
│   ├── model_metadata.json       # Model version, feature order, training config
│   └── evaluation_metrics.json   # Train/test/CV evaluation metrics
├── src/
│   ├── __init__.py
│   ├── validation.py             # Configurable input bounds & usage_time -> discharge_time mapping
│   ├── preprocessing.py          # DataFrame builder, SOH classification, in-memory physics calibration
│   ├── train.py                  # GroupShuffleSplit training, baseline comparison, metric export
│   ├── predict.py                # Model loading, schema verification, inference pipeline
│   └── recommendations.py        # Prioritized battery maintenance recommendation engine
├── templates/
│   └── index.html                # Single-page responsive dashboard
├── static/
│   ├── css/style.css             # White & Olive Green automotive styling
│   └── js/script.js              # Client validation, Fetch integration, Chart.js rendering
└── tests/
    ├── test_validation.py
    ├── test_prediction.py
    └── test_api.py
```

---

## Dataset & Model Calibration Methodology

- **External Dataset Used:** None (`external_dataset_used: false`). No dataset files exist in or are executed by the application.
- **Data Type:** **In-memory physics-calibrated data** (`in_memory_physics_calibrated`, NOT real-world laboratory cell logs).
- **Physics Model:** `src/preprocessing.py` generates 7,144 calibration samples across 76 virtual Li-ion units spanning single-cell (1.8–5.0 Ah, 3.2–3.8 V), 12–24V auxiliary/light-EV (20–80 Ah), module-scale (48–96 V), 400V EV pack (320–420 V), and 800V high-voltage EV pack (650–820 V) profiles. It models SEI square-root and linear cycle capacity fade, Arrhenius-style thermal stress, C-rate load stress, nonlinear internal resistance growth, IR voltage drop, and cycle-to-70%-SOH end-of-life (RUL).
- **Leakage Prevention:** `src/train.py` uses `GroupShuffleSplit(test_size=0.20)` and 5-fold `GroupKFold` grouped by `battery_id` so cycles from the same virtual battery never appear in both training and test sets.

---

## Actual Model Evaluation Metrics

Recorded on the held-out test set (1,504 samples across 16 unseen calibration units; 5,640 training samples across 60 units) vs. linear baselines:

| Model | Algorithm | Test Metrics | Baseline Comparison |
| :--- | :--- | :--- | :--- |
| **SOH Regressor** | `RandomForestRegressor` | MAE: `3.7333%`, RMSE: `5.3311%`, R²: `0.9200` | Ridge Test R²: `0.8830` |
| **RUL Regressor** | `RandomForestRegressor` | MAE: `51.5512` cycles, RMSE: `88.9263` cycles, R²: `0.8098` | Ridge Test R²: `0.5719` |
| **Failure Risk Classifier** | `RandomForestClassifier` | Accuracy: `90.36%`, Weighted F1: `90.30%` | Logistic Regression Acc: `86.10%` |

---

## Installation & Execution (Windows PowerShell)

### Step 1: Open the project directory
```powershell
cd "D:\Projects CLG\Antigravity_VoltPlus"
```

### Step 2: Create a virtual environment
```powershell
python -m venv venv
```

### Step 3: Activate the virtual environment
```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies
```powershell
python -m pip install -r requirements.txt
```

### Step 5: Train the models (generates `.pkl` and JSON artifacts in `models/`)
```powershell
python -m src.train
```

### Step 6: Run the automated test suite
```powershell
python -m pytest -v
```

### Step 7: Start the Flask web application
```powershell
python app.py
```

### Step 8: Open in your browser
Navigate to `http://127.0.0.1:5000`.

---

## API Documentation

### `POST /api/predict`
Validates all eight inputs, maps `usage_time` to `discharge_time`, and returns ML predictions and maintenance advice.

**Request Body (`application/json`):**
```json
{
  "cycle_count": 300,
  "voltage": 3.90,
  "current": 1.70,
  "temperature": 36,
  "capacity": 1.75,
  "charge_time": 120,
  "usage_time": 40,
  "internal_resistance": 0.065
}
```

**Success Response (`200 OK`):**
Returns `"success": true`, `"predictions"` (`soh`, `rul`, `risk`, `risk_label`, `risk_model_confidence`, `condition`, etc.), `"recommendations"`, and `"model_information"`.

### `GET /api/metrics`
Returns saved model metadata and train/test/cross-validation evaluation metrics.

### `GET /api/health`
Returns server and model readiness (`200` when loaded, `503` if models are missing).

---

## Known Limitations & Scientific Disclaimers

1. **Physics-Calibrated Training Space:** Because no external battery aging dataset is used, model metrics reflect generalization on in-memory electrochemical calibration profiles rather than real-world vehicle fleet telemetry.
2. **Pack vs. Cell Ambiguity:** Without knowing a battery's factory rated nominal capacity as a 9th input, SOH and RUL estimates rely on learned associations across standard Li-ion cell, module, and pack regimes.
3. **Uncalibrated Class Confidence:** `RandomForestClassifier.predict_proba` percentages reflect tree-vote proportions, not calibrated real-world failure probabilities.
4. **Indicative Diagnostics Only:** Condition labels (`Good`, `Moderate`, `Poor`, `Critical`) and Risk levels (`Low`, `Medium`, `High`) are project-defined academic indicators and **not** a certified automotive safety assessment.
5. **Single-Point Assessment:** Without historical time-series logs for a specific battery, VoltPulse provides an individual point-in-time assessment rather than a live degradation history curve.
