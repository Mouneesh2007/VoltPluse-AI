"""Centralized input validation and feature mapping for VoltPulse."""

from __future__ import annotations

import math
from typing import Any

# Exact model feature order expected by all trained ML models.
FEATURE_ORDER: list[str] = [
    "cycle_count",
    "voltage",
    "current",
    "temperature",
    "capacity",
    "charge_time",
    "discharge_time",
    "internal_resistance",
]

# Configurable preliminary operating validation limits.
# Keys reflect API/frontend input field names (`usage_time` maps to `discharge_time`).
VALIDATION_RULES: dict[str, dict[str, Any]] = {
    "cycle_count": {
        "label": "Cycle Count",
        "unit": "Cycles",
        "min": 0,
        "max": 100000,
        "integer": True,
        "model_feature": "cycle_count",
    },
    "voltage": {
        "label": "Voltage",
        "unit": "V",
        "min": 0.1,
        "max": 1000.0,
        "integer": False,
        "model_feature": "voltage",
    },
    "current": {
        "label": "Current",
        "unit": "A",
        "min": 0.01,
        "max": 1000.0,
        "integer": False,
        "model_feature": "current",
    },
    "temperature": {
        "label": "Temperature",
        "unit": "°C",
        "min": -30.0,
        "max": 100.0,
        "integer": False,
        "model_feature": "temperature",
    },
    "capacity": {
        "label": "Capacity",
        "unit": "Ah",
        "min": 0.01,
        "max": 10000.0,
        "integer": False,
        "model_feature": "capacity",
    },
    "charge_time": {
        "label": "Charge Time",
        "unit": "Minutes",
        "min": 0.1,
        "max": 1440.0,
        "integer": False,
        "model_feature": "charge_time",
    },
    "usage_time": {
        "label": "Usage Time",
        "unit": "Minutes",
        "min": 0.0,
        "max": 1440.0,
        "integer": False,
        "model_feature": "discharge_time",
    },
    "internal_resistance": {
        "label": "Internal Resistance",
        "unit": "Ω",
        "min": 0.000001,
        "max": 100.0,
        "integer": False,
        "model_feature": "internal_resistance",
    },
}

INPUT_FIELD_ORDER: list[str] = list(VALIDATION_RULES.keys())


def _parse_strict_number(raw_value: Any, require_integer: bool, label: str) -> tuple[float | int | None, str | None]:
    """Parse a raw value into a finite int or float without silent clamping or modification."""
    if raw_value is None or isinstance(raw_value, bool):
        return None, f"{label} must be a valid numerical value."

    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None, f"{label} is required."
        lowered = stripped.lower()
        if lowered in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
            return None, f"{label} must be a finite numerical value."
        try:
            numeric_val = float(stripped)
        except ValueError:
            return None, f"{label} must be a valid numerical value."
    elif isinstance(raw_value, (int, float)):
        numeric_val = float(raw_value)
    else:
        return None, f"{label} must be a valid numerical value."

    if not math.isfinite(numeric_val):
        return None, f"{label} must be a finite numerical value."

    if require_integer:
        if isinstance(raw_value, str) and "." in raw_value.strip():
            # Reject decimal syntax such as "10.5" or "10.0" for integer cycle count
            return None, f"{label} must be a whole integer."
        if not numeric_val.is_integer():
            return None, f"{label} must be a whole integer."
        return int(numeric_val), None

    return numeric_val, None


def validate_prediction_input(payload: Any) -> dict[str, Any]:
    """
    Validate all eight battery input parameters and map frontend names to backend model features.

    Returns a dictionary with:
        - is_valid (bool)
        - errors (dict[str, str]): field -> error message
        - cleaned_inputs (dict[str, float | int] | None): validated API input values
        - model_features (dict[str, float] | None): values ordered & named for ML models
    """
    if not isinstance(payload, dict):
        return {
            "is_valid": False,
            "errors": {"_request": "Request body must be a JSON object containing all eight battery parameters."},
            "cleaned_inputs": None,
            "model_features": None,
        }

    errors: dict[str, str] = {}
    cleaned_inputs: dict[str, float | int] = {}

    for field_name, rules in VALIDATION_RULES.items():
        label = rules["label"]
        unit = rules["unit"]
        min_val = rules["min"]
        max_val = rules["max"]
        require_integer = bool(rules["integer"])

        if field_name not in payload:
            errors[field_name] = f"{label} is required."
            continue

        raw_value = payload[field_name]
        if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
            errors[field_name] = f"{label} is required."
            continue

        parsed_val, parse_error = _parse_strict_number(raw_value, require_integer, label)
        if parse_error is not None or parsed_val is None:
            errors[field_name] = parse_error or f"{label} is invalid."
            continue

        if parsed_val < 0 and min_val >= 0:
            errors[field_name] = f"{label} cannot be negative (minimum allowed is {min_val} {unit})."
            continue

        if parsed_val < min_val or parsed_val > max_val:
            errors[field_name] = (
                f"{label} must be between {min_val} and {max_val} {unit}."
            )
            continue

        cleaned_inputs[field_name] = parsed_val

    if errors:
        return {
            "is_valid": False,
            "errors": errors,
            "cleaned_inputs": None,
            "model_features": None,
        }

    # Map frontend `usage_time` -> internal model feature `discharge_time` in exact FEATURE_ORDER
    mapped_dict: dict[str, float] = {}
    for field_name, rules in VALIDATION_RULES.items():
        model_feature = rules["model_feature"]
        mapped_dict[model_feature] = float(cleaned_inputs[field_name])

    ordered_model_features = {feat: mapped_dict[feat] for feat in FEATURE_ORDER}

    return {
        "is_valid": True,
        "errors": {},
        "cleaned_inputs": cleaned_inputs,
        "model_features": ordered_model_features,
    }


def get_validation_schema() -> dict[str, dict[str, Any]]:
    """Return a JSON-serializable copy of validation ranges for frontend alignment."""
    return {
        field: {
            "label": rules["label"],
            "unit": rules["unit"],
            "min": rules["min"],
            "max": rules["max"],
            "integer": rules["integer"],
        }
        for field, rules in VALIDATION_RULES.items()
    }
