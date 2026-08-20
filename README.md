# VoltPulse — Battery Vitals for Every Ride

A small, responsive web app that reads a battery pack's live sensor values
and returns its State of Health (SOH), Remaining Useful Life (RUL), and
failure risk, using your existing trained models. Works for any vehicle
with a battery pack — car, bike, or scooter — since the reading is the
same eight electrical values regardless of what it's bolted to.

This replaces the Streamlit prototype with a single, focused page: one form,
one reading. No dashboard, no CSV batch upload, no PDF export — just the
core prediction, built to look and work well on a phone.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Then open **http://localhost:5000** in a browser.

## Structure

```
voltpulse/
├── app.py                # Flask server + /api/predict endpoint
├── models/                # your three trained .pkl models (copied in)
├── templates/index.html   # single-page UI
├── static/css/style.css   # responsive styling
├── static/js/script.js    # form handling + live gauge
└── requirements.txt
```

## How it works

- The form collects the same 8 inputs the models were trained on (cycle,
  voltage, current, temperature, capacity, charge time, discharge time,
  internal resistance).
- On submit, the browser sends them to `POST /api/predict`.
- The server loads `soh_model.pkl`, `rul_model.pkl`, and `risk_model.pkl`
  with joblib (same logic as the original `predict.py`) and returns SOH,
  RUL, risk level, status, and maintenance tips as JSON.
- The page updates a battery-shaped fill gauge and stat cells with the
  result — no page reload.

## Notes

- The layout is a single CSS grid: form and result side by side on wider
  screens, stacked on mobile, with no fixed pixel widths.
- If you want the CSV batch upload or PDF report back from the original
  prototype, they can be added as a second page without touching this one.
