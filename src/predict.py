"""Prediction service for VoltPulse ML models."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.preprocessing import (
    EOL_SOH_THRESHOLD,
    RISK_EXPLANATIONS,
    build_feature_dataframe,
    classify_soh_condition,
)
from src.recommendations import generate_recommendations
from src.validation import FEATURE_ORDER

logger = logging.getLogger("voltpulse.predict")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


class ModelNotFoundError(FileNotFoundError):
    """Raised when one or more required trained model files are missing."""


class ModelCorruptError(RuntimeError):
    """Raised when a model or metadata artifact cannot be deserialized."""


class ModelCompatibilityError(ValueError):
    """Raised when a loaded model's expected features do not match FEATURE_ORDER."""


class PredictionExecutionError(RuntimeError):
    """Raised when model inference fails or produces non-finite outputs."""


class BatteryPredictor:
    """Encapsulates loading and running the three VoltPulse Random Forest models."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self.soh_model: Any = None
        self.rul_model: Any = None
        self.risk_model: Any = None
        self.metadata: dict[str, Any] = {}
        self.evaluation_metrics: dict[str, Any] = {}
        self._loaded = False

    def load(self) -> None:
        """Load trained models, metadata, and evaluation metrics from disk."""
        required_files = {
            "soh_model": self.models_dir / "soh_model.pkl",
            "rul_model": self.models_dir / "rul_model.pkl",
            "risk_model": self.models_dir / "risk_model.pkl",
            "metadata": self.models_dir / "model_metadata.json",
            "evaluation_metrics": self.models_dir / "evaluation_metrics.json",
        }

        missing = [name for name, path in required_files.items() if not path.exists()]
        if missing:
            raise ModelNotFoundError(
                f"Required model artifact(s) missing ({', '.join(missing)}). "
                "Run 'python -m src.train' to train and save the models."
            )

        try:
            self.soh_model = joblib.load(required_files["soh_model"])
            self.rul_model = joblib.load(required_files["rul_model"])
            self.risk_model = joblib.load(required_files["risk_model"])
        except Exception as exc:
            logger.exception("Failed to deserialize model pickle file.")
            raise ModelCorruptError(
                "One or more model files are unreadable or corrupted. "
                "Please retrain using 'python -m src.train'."
            ) from exc

        try:
            self.metadata = json.loads(required_files["metadata"].read_text(encoding="utf-8"))
            self.evaluation_metrics = json.loads(
                required_files["evaluation_metrics"].read_text(encoding="utf-8")
            )
        except Exception as exc:
            logger.exception("Failed to parse model metadata or evaluation metrics JSON.")
            raise ModelCorruptError(
                "Model metadata or evaluation metrics file is corrupted."
            ) from exc

        self._verify_feature_compatibility()
        self._loaded = True
        logger.info("Loaded VoltPulse models (version=%s)", self.metadata.get("model_version", "unknown"))

    def _verify_feature_compatibility(self) -> None:
        """Ensure all three models match FEATURE_ORDER exactly."""
        meta_features = self.metadata.get("feature_order")
        if meta_features != FEATURE_ORDER:
            raise ModelCompatibilityError(
                f"Metadata feature order {meta_features} does not match expected {FEATURE_ORDER}."
            )

        for name, model in [
            ("soh_model", self.soh_model),
            ("rul_model", self.rul_model),
            ("risk_model", self.risk_model),
        ]:
            if not hasattr(model, "predict"):
                raise ModelCorruptError(f"Loaded {name} does not implement a predict() method.")
            if hasattr(model, "feature_names_in_"):
                model_feats = list(model.feature_names_in_)
                if model_feats != FEATURE_ORDER:
                    raise ModelCompatibilityError(
                        f"{name} expects features {model_feats}, incompatible with {FEATURE_ORDER}."
                    )

    def ensure_loaded(self) -> None:
        """Lazy-load models if not already loaded."""
        if not self._loaded:
            self.load()

    def predict(
        self,
        model_features: dict[str, float],
        cleaned_inputs: dict[str, float | int],
    ) -> dict[str, Any]:
        """Run SOH, RUL, and Failure Risk inference on validated inputs."""
        self.ensure_loaded()
        features_df = build_feature_dataframe(model_features)

        try:
            raw_soh = float(self.soh_model.predict(features_df)[0])
            raw_rul = float(self.rul_model.predict(features_df)[0])
            raw_risk_label = str(self.risk_model.predict(features_df)[0])

            risk_probabilities: dict[str, float] = {}
            predicted_confidence: float | None = None
            if hasattr(self.risk_model, "predict_proba") and hasattr(self.risk_model, "classes_"):
                probs = self.risk_model.predict_proba(features_df)[0]
                classes = [str(c) for c in self.risk_model.classes_]
                risk_probabilities = {
                    cls: round(float(prob) * 100.0, 2) for cls, prob in zip(classes, probs)
                }
                predicted_confidence = risk_probabilities.get(raw_risk_label)
        except Exception as exc:
            logger.exception("Prediction inference failed.")
            raise PredictionExecutionError("Model inference failed on provided parameters.") from exc

        if not (math.isfinite(raw_soh) and math.isfinite(raw_rul)):
            raise PredictionExecutionError("Model produced a non-finite prediction output.")

        soh_rounded = round(raw_soh, 2)
        soh_info = classify_soh_condition(soh_rounded)

        # Ensure RUL is reported as non-negative while recording if raw prediction was negative
        rul_was_negative = raw_rul < 0.0
        rul_rounded = round(max(0.0, raw_rul), 1)

        # Normalize short risk label ("Low", "Medium", "High") alongside full label ("Low Risk", etc.)
        if raw_risk_label.lower().startswith("low"):
            risk_short = "Low"
            risk_full = "Low Risk"
        elif raw_risk_label.lower().startswith("medium"):
            risk_short = "Medium"
            risk_full = "Medium Risk"
        else:
            risk_short = "High"
            risk_full = "High Risk"

        predictions_payload: dict[str, Any] = {
            "soh": soh_rounded,
            "soh_out_of_range": soh_info["is_out_of_range"],
            "rul": rul_rounded,
            "rul_unit": "cycles",
            "rul_eol_threshold_soh": EOL_SOH_THRESHOLD,
            "rul_note": (
                f"Estimated cycles before SOH reaches the {EOL_SOH_THRESHOLD:.0f}% end-of-life "
                "threshold; depends on calibration assumptions and operating conditions."
            ),
            "rul_negative_raw_flagged": rul_was_negative,
            "risk": risk_short,
            "risk_label": risk_full,
            "risk_explanation": RISK_EXPLANATIONS.get(
                risk_full,
                "ML-based failure risk classification; not a certified safety assessment.",
            ),
            "risk_safety_disclaimer": "ML-based estimate only; not a certified safety assessment.",
            "risk_model_confidence": predicted_confidence,
            "risk_class_probabilities": risk_probabilities,
            "risk_probabilities_calibrated": False,
            "condition": soh_info["condition"],
            "condition_description": soh_info["description"],
            "condition_disclaimer": soh_info["standard_disclaimer"],
        }

        recommendations = generate_recommendations(cleaned_inputs, predictions_payload)

        return {
            "success": True,
            "inputs": cleaned_inputs,
            "predictions": predictions_payload,
            "recommendations": recommendations,
            "model_information": {
                "dataset_type": self.metadata.get("dataset_type", "in_memory_physics_calibrated"),
                "external_dataset_used": bool(self.metadata.get("external_dataset_used", False)),
                "model_version": self.metadata.get("model_version", "1.0.0"),
                "training_date": self.metadata.get("training_date"),
                "feature_order": FEATURE_ORDER,
            },
        }
