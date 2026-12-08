"""Tests for VoltPulse centralized input validation and feature mapping."""

from __future__ import annotations

import math

import pytest

from src.validation import FEATURE_ORDER, validate_prediction_input


def _valid_payload() -> dict:
    return {
        "cycle_count": 300,
        "voltage": 3.90,
        "current": 1.70,
        "temperature": 36.0,
        "capacity": 1.75,
        "charge_time": 120.0,
        "usage_time": 45.0,
        "internal_resistance": 0.065,
    }


def test_valid_payload_maps_usage_time_and_preserves_feature_order() -> None:
    result = validate_prediction_input(_valid_payload())
    assert result["is_valid"] is True
    assert result["errors"] == {}
    assert list(result["model_features"].keys()) == FEATURE_ORDER
    assert result["model_features"]["discharge_time"] == 45.0
    assert result["cleaned_inputs"]["usage_time"] == 45.0
    assert isinstance(result["cleaned_inputs"]["cycle_count"], int)


def test_rejects_non_dict_payload() -> None:
    result = validate_prediction_input(["invalid"])
    assert result["is_valid"] is False
    assert "_request" in result["errors"]


@pytest.mark.parametrize("missing_field", list(_valid_payload().keys()))
def test_rejects_missing_and_empty_fields(missing_field: str) -> None:
    payload = _valid_payload()
    del payload[missing_field]
    res_missing = validate_prediction_input(payload)
    assert res_missing["is_valid"] is False
    assert missing_field in res_missing["errors"]

    payload_empty = _valid_payload()
    payload_empty[missing_field] = "   "
    res_empty = validate_prediction_input(payload_empty)
    assert res_empty["is_valid"] is False
    assert missing_field in res_empty["errors"]


@pytest.mark.parametrize(
    "bad_value",
    ["abc", None, True, False, "NaN", "Infinity", "-inf", float("nan"), float("inf")],
)
def test_rejects_non_numeric_boolean_and_non_finite_values(bad_value: object) -> None:
    payload = _valid_payload()
    payload["voltage"] = bad_value
    result = validate_prediction_input(payload)
    assert result["is_valid"] is False
    assert "voltage" in result["errors"]


@pytest.mark.parametrize("bad_cycle", [12.5, "12.5", "12.0", -1, 100001])
def test_rejects_invalid_cycle_count(bad_cycle: object) -> None:
    payload = _valid_payload()
    payload["cycle_count"] = bad_cycle
    result = validate_prediction_input(payload)
    assert result["is_valid"] is False
    assert "cycle_count" in result["errors"]


def test_allows_valid_negative_temperature_within_bounds() -> None:
    payload = _valid_payload()
    payload["temperature"] = -15.5
    result = validate_prediction_input(payload)
    assert result["is_valid"] is True
    assert result["cleaned_inputs"]["temperature"] == -15.5


def test_rejects_out_of_range_without_silent_clamping() -> None:
    payload = _valid_payload()
    payload["charge_time"] = 2000.0
    payload["internal_resistance"] = 0.0
    result = validate_prediction_input(payload)
    assert result["is_valid"] is False
    assert "charge_time" in result["errors"]
    assert "internal_resistance" in result["errors"]
    assert result["cleaned_inputs"] is None
    assert math.isfinite(payload["charge_time"])
