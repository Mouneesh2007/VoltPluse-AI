"""Tests for VoltPulse Flask routes and /api/predict error handling."""

from __future__ import annotations

from pathlib import Path

from app import create_app


def _sample_request() -> dict:
    return {
        "cycle_count": 300,
        "voltage": 3.90,
        "current": 1.70,
        "temperature": 36,
        "capacity": 1.75,
        "charge_time": 120,
        "usage_time": 40,
        "internal_resistance": 0.065,
    }


def test_home_page_renders_expected_ui_elements() -> None:
    app = create_app()
    client = app.test_client()

    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "VoltPulse" in html
    assert "Usage Time (min)" in html
    assert "Live Session Assessment Log" in html
    assert "Quick Fill Preset" not in html
    assert 'id="cycle_count"' in html
    assert 'id="internal_resistance"' in html


def test_health_and_metrics_endpoints() -> None:
    app = create_app()
    client = app.test_client()

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["models_loaded"] is True

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics_data = metrics_resp.get_json()
    assert metrics_data["success"] is True
    assert "soh_model" in metrics_data["metrics"]


def test_predict_api_valid_input() -> None:
    app = create_app()
    client = app.test_client()

    response = client.post("/api/predict", json=_sample_request())
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert set(["soh", "rul", "risk", "condition"]).issubset(data["predictions"].keys())
    assert isinstance(data["recommendations"], list)
    assert data["model_information"]["external_dataset_used"] is False


def test_predict_api_rejects_invalid_and_missing_inputs() -> None:
    app = create_app()
    client = app.test_client()

    bad_payload = _sample_request()
    bad_payload["voltage"] = -5
    bad_payload["cycle_count"] = "not_a_number"
    del bad_payload["usage_time"]

    response = client.post("/api/predict", json=bad_payload)
    assert response.status_code == 400
    data = response.get_json()
    assert data["success"] is False
    assert "voltage" in data["errors"]
    assert "cycle_count" in data["errors"]
    assert "usage_time" in data["errors"]


def test_predict_api_rejects_malformed_json_and_non_json() -> None:
    app = create_app()
    client = app.test_client()

    non_json = client.post("/api/predict", data="plain text", content_type="text/plain")
    assert non_json.status_code == 400

    malformed = client.post("/api/predict", data="{bad json", content_type="application/json")
    assert malformed.status_code == 400
    assert "Malformed JSON" in malformed.get_json()["error"]


def test_predict_api_handles_missing_models_gracefully(tmp_path: Path) -> None:
    app = create_app(models_dir=tmp_path)
    client = app.test_client()

    response = client.post("/api/predict", json=_sample_request())
    assert response.status_code == 503
    data = response.get_json()
    assert data["success"] is False
    assert "python -m src.train" in data["error"]
    assert "Traceback" not in data["error"]
