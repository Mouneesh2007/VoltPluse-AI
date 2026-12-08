"""Tests for VoltPulse ML model loading, compatibility, and prediction logic."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.predict import (
    BatteryPredictor,
    ModelCompatibilityError,
    ModelCorruptError,
    ModelNotFoundError,
)
from src.preprocessing import classify_soh_condition
from src.validation import FEATURE_ORDER, validate_prediction_input


def _predict_for(predictor: BatteryPredictor, raw_inputs: dict) -> dict:
    validated = validate_prediction_input(raw_inputs)
    assert validated["is_valid"] is True
    return predictor.predict(validated["model_features"], validated["cleaned_inputs"])


def test_models_load_and_match_feature_order() -> None:
    predictor = BatteryPredictor()
    predictor.load()

    assert predictor.metadata["feature_order"] == FEATURE_ORDER
    assert predictor.metadata["external_dataset_used"] is False
    assert predictor.evaluation_metrics["soh_model"]["test"]["r2"] > 0.8
    assert predictor.evaluation_metrics["risk_model"]["test"]["accuracy"] > 0.8


def test_predictions_are_meaningful_and_not_hardcoded() -> None:
    predictor = BatteryPredictor()
    predictor.load()

    healthy = _predict_for(
        predictor,
        {
            "cycle_count": 20,
            "voltage": 4.12,
            "current": 1.4,
            "temperature": 25.0,
            "capacity": 2.05,
            "charge_time": 90.0,
            "usage_time": 60.0,
            "internal_resistance": 0.032,
        },
    )
    degraded = _predict_for(
        predictor,
        {
            "cycle_count": 780,
            "voltage": 3.15,
            "current": 3.1,
            "temperature": 51.0,
            "capacity": 1.05,
            "charge_time": 200.0,
            "usage_time": 20.0,
            "internal_resistance": 0.165,
        },
    )

    h_pred = healthy["predictions"]
    d_pred = degraded["predictions"]

    assert math.isfinite(h_pred["soh"]) and math.isfinite(d_pred["soh"])
    assert h_pred["soh"] > d_pred["soh"]
    assert h_pred["rul"] >= 0 and d_pred["rul"] >= 0
    assert h_pred["rul"] > d_pred["rul"]
    assert h_pred["risk"] in {"Low", "Medium", "High"}
    assert d_pred["risk"] == "High"
    assert h_pred["condition"] in {"Good", "Moderate"}
    assert d_pred["condition"] in {"Poor", "Critical"}
    assert len(healthy["recommendations"]) >= 1
    assert len(degraded["recommendations"]) >= 1


def test_missing_models_raises_model_not_found(tmp_path: Path) -> None:
    predictor = BatteryPredictor(models_dir=tmp_path)
    with pytest.raises(ModelNotFoundError):
        predictor.load()


def test_corrupt_model_raises_model_corrupt(tmp_path: Path) -> None:
    for fname in ["soh_model.pkl", "rul_model.pkl", "risk_model.pkl"]:
        (tmp_path / fname).write_text("not a pickle", encoding="utf-8")
    (tmp_path / "model_metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "evaluation_metrics.json").write_text("{}", encoding="utf-8")

    predictor = BatteryPredictor(models_dir=tmp_path)
    with pytest.raises(ModelCorruptError):
        predictor.load()


def test_incompatible_metadata_raises_compatibility_error(tmp_path: Path) -> None:
    real_models = Path(__file__).resolve().parent.parent / "models"
    for fname in ["soh_model.pkl", "rul_model.pkl", "risk_model.pkl", "evaluation_metrics.json"]:
        (tmp_path / fname).write_bytes((real_models / fname).read_bytes())

    bad_meta = {"feature_order": ["wrong_feature"]}
    (tmp_path / "model_metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")

    predictor = BatteryPredictor(models_dir=tmp_path)
    with pytest.raises(ModelCompatibilityError):
        predictor.load()


def test_soh_out_of_range_is_flagged_not_clipped() -> None:
    res_high = classify_soh_condition(112.5)
    assert res_high["is_out_of_range"] is True
    res_normal = classify_soh_condition(82.4)
    assert res_normal["is_out_of_range"] is False
    assert res_normal["condition"] == "Moderate"
