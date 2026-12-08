"""Flask web application and prediction API for VoltPulse – Smart EV Battery Health Predictor."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest

from src.predict import (
    BatteryPredictor,
    ModelCompatibilityError,
    ModelCorruptError,
    ModelNotFoundError,
    PredictionExecutionError,
)
from src.validation import get_validation_schema, validate_prediction_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("voltpulse.app")


def create_app(models_dir: Path | None = None) -> Flask:
    """Create and configure the VoltPulse Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["JSON_SORT_KEYS"] = False

    predictor = BatteryPredictor(models_dir=models_dir)
    app.extensions["predictor"] = predictor

    # Attempt initial model load so startup status is visible in logs without crashing app boot
    startup_error: str | None = None
    try:
        predictor.load()
    except (ModelNotFoundError, ModelCorruptError, ModelCompatibilityError) as exc:
        startup_error = str(exc)
        logger.warning("Startup model load notice: %s", startup_error)

    @app.route("/", methods=["GET"])
    def index() -> str:
        """Render the main VoltPulse single-page dashboard."""
        model_ready = True
        setup_message: str | None = None
        metrics: dict[str, Any] = {}
        metadata: dict[str, Any] = {}

        try:
            predictor.ensure_loaded()
            metrics = predictor.evaluation_metrics
            metadata = predictor.metadata
        except (ModelNotFoundError, ModelCorruptError, ModelCompatibilityError) as exc:
            model_ready = False
            setup_message = str(exc)

        return render_template(
            "index.html",
            validation_schema=get_validation_schema(),
            model_ready=model_ready,
            setup_message=setup_message,
            metrics=metrics,
            metadata=metadata,
        )

    @app.route("/api/health", methods=["GET"])
    def api_health() -> tuple[Any, int]:
        """Return application and model readiness status."""
        try:
            predictor.ensure_loaded()
            return (
                jsonify(
                    {
                        "success": True,
                        "status": "ok",
                        "models_loaded": True,
                        "model_version": predictor.metadata.get("model_version"),
                        "dataset_type": predictor.metadata.get("dataset_type"),
                    }
                ),
                200,
            )
        except (ModelNotFoundError, ModelCorruptError, ModelCompatibilityError) as exc:
            return (
                jsonify(
                    {
                        "success": False,
                        "status": "models_unavailable",
                        "models_loaded": False,
                        "error": str(exc),
                    }
                ),
                503,
            )

    @app.route("/api/metrics", methods=["GET"])
    def api_metrics() -> tuple[Any, int]:
        """Return saved model evaluation metrics and metadata."""
        try:
            predictor.ensure_loaded()
            return (
                jsonify(
                    {
                        "success": True,
                        "metadata": predictor.metadata,
                        "metrics": predictor.evaluation_metrics,
                    }
                ),
                200,
            )
        except ModelNotFoundError as exc:
            return jsonify({"success": False, "error": str(exc)}), 503
        except (ModelCorruptError, ModelCompatibilityError) as exc:
            return jsonify({"success": False, "error": str(exc)}), 500

    @app.route("/api/predict", methods=["POST"])
    def api_predict() -> tuple[Any, int]:
        """Validate all eight manual inputs and return ML predictions + recommendations."""
        if not request.is_json:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Content-Type must be application/json with a valid JSON payload.",
                    }
                ),
                400,
            )

        try:
            payload = request.get_json(silent=False)
        except BadRequest:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Malformed JSON request body. Please check numeric formatting.",
                    }
                ),
                400,
            )

        validation = validate_prediction_input(payload)
        if not validation["is_valid"]:
            first_error = next(iter(validation["errors"].values()), "Invalid input values.")
            return (
                jsonify(
                    {
                        "success": False,
                        "error": first_error,
                        "errors": validation["errors"],
                    }
                ),
                400,
            )

        try:
            result = predictor.predict(
                model_features=validation["model_features"],
                cleaned_inputs=validation["cleaned_inputs"],
            )
            return jsonify(result), 200
        except ModelNotFoundError as exc:
            return jsonify({"success": False, "error": str(exc)}), 503
        except (ModelCorruptError, ModelCompatibilityError, PredictionExecutionError) as exc:
            return jsonify({"success": False, "error": str(exc)}), 500
        except Exception:
            logger.exception("Unexpected error during /api/predict.")
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "An unexpected server error occurred while processing the prediction.",
                    }
                ),
                500,
            )

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug_mode)
