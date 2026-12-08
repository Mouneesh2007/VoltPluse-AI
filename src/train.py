"""Training and evaluation pipeline for VoltPulse ML models.

Trains three Scikit-learn Random Forest models (SOH Regressor, RUL Regressor, and Failure Risk
Classifier) using in-memory physics-based lithium-ion battery degradation trajectories.
No external dataset files are loaded, written, or required.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
    EOL_SOH_THRESHOLD,
    RISK_LABELS,
    generate_in_memory_calibration_data,
    preprocess_dataframe,
)
from src.validation import FEATURE_ORDER

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("voltpulse.train")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_VERSION = "1.0.0"


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def _compute_classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    """Compute accuracy, weighted precision/recall/F1, confusion matrix, and classification report."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def train_and_save_models(models_dir: Path | None = None, seed: int = 42) -> dict[str, Any]:
    """Run the full in-memory training, baseline comparison, evaluation, and artifact persistence."""
    target_dir = models_dir or MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating in-memory physics-calibrated battery degradation profiles (no external datasets)...")
    raw_df = generate_in_memory_calibration_data(seed=seed)

    required_cols = FEATURE_ORDER + ["soh", "rul", "risk_label", "battery_id"]
    missing_cols = [c for c in required_cols if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Calibration data missing required columns: {missing_cols}")

    df = preprocess_dataframe(raw_df)
    logger.info("Prepared %d calibration samples across %d virtual battery units.", len(df), df["battery_id"].nunique())

    # Group-based train/test split by battery_id to prevent leakage across cycles of the same unit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(gss.split(df[FEATURE_ORDER], df["soh"], groups=df["battery_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    X_train = train_df[FEATURE_ORDER]
    X_test = test_df[FEATURE_ORDER]
    groups_train = train_df["battery_id"]

    y_soh_train, y_soh_test = train_df["soh"].to_numpy(), test_df["soh"].to_numpy()
    y_rul_train, y_rul_test = train_df["rul"].to_numpy(), test_df["rul"].to_numpy()
    y_risk_train, y_risk_test = train_df["risk_label"], test_df["risk_label"]

    gkf = GroupKFold(n_splits=5)

    # 1. SOH Regression Model (RandomForestRegressor vs Ridge Baseline)
    logger.info("Training SOH Regression Model (RandomForestRegressor)...")
    soh_rf = RandomForestRegressor(
        n_estimators=220,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    soh_rf.fit(X_train, y_soh_train)
    soh_cv_r2 = cross_val_score(
        RandomForestRegressor(n_estimators=120, max_depth=18, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        X_train,
        y_soh_train,
        cv=gkf,
        groups=groups_train,
        scoring="r2",
    )

    soh_baseline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    soh_baseline.fit(X_train, y_soh_train)

    soh_train_metrics = _compute_regression_metrics(y_soh_train, soh_rf.predict(X_train))
    soh_test_metrics = _compute_regression_metrics(y_soh_test, soh_rf.predict(X_test))
    soh_baseline_test = _compute_regression_metrics(y_soh_test, soh_baseline.predict(X_test))

    # 2. RUL Regression Model (RandomForestRegressor vs Ridge Baseline)
    logger.info("Training RUL Regression Model (RandomForestRegressor)...")
    rul_rf = RandomForestRegressor(
        n_estimators=220,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    rul_rf.fit(X_train, y_rul_train)
    rul_cv_r2 = cross_val_score(
        RandomForestRegressor(n_estimators=120, max_depth=18, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        X_train,
        y_rul_train,
        cv=gkf,
        groups=groups_train,
        scoring="r2",
    )

    rul_baseline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    rul_baseline.fit(X_train, y_rul_train)

    rul_train_metrics = _compute_regression_metrics(y_rul_train, rul_rf.predict(X_train))
    rul_test_metrics = _compute_regression_metrics(y_rul_test, rul_rf.predict(X_test))
    rul_baseline_test = _compute_regression_metrics(y_rul_test, rul_baseline.predict(X_test))

    # 3. Battery Failure Risk Classifier (RandomForestClassifier vs LogisticRegression Baseline)
    logger.info("Training Failure Risk Classifier (RandomForestClassifier)...")
    risk_rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    risk_rf.fit(X_train, y_risk_train)
    risk_cv_acc = cross_val_score(
        RandomForestClassifier(
            n_estimators=120,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        X_train,
        y_risk_train,
        cv=gkf,
        groups=groups_train,
        scoring="accuracy",
    )

    risk_baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
    ])
    risk_baseline.fit(X_train, y_risk_train)

    risk_train_metrics = _compute_classification_metrics(y_risk_train, risk_rf.predict(X_train), RISK_LABELS)
    risk_test_metrics = _compute_classification_metrics(y_risk_test, risk_rf.predict(X_test), RISK_LABELS)
    risk_baseline_test = _compute_classification_metrics(y_risk_test, risk_baseline.predict(X_test), RISK_LABELS)

    # Persist trained models
    joblib.dump(soh_rf, target_dir / "soh_model.pkl", compress=3)
    joblib.dump(rul_rf, target_dir / "rul_model.pkl", compress=3)
    joblib.dump(risk_rf, target_dir / "risk_model.pkl", compress=3)

    trained_at = datetime.now(timezone.utc).isoformat()

    evaluation_metrics = {
        "evaluated_at": trained_at,
        "dataset_type": "in_memory_physics_calibrated",
        "external_dataset_used": False,
        "split_strategy": "GroupShuffleSplit(test_size=0.20, group=battery_id)",
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_batteries": int(train_df["battery_id"].nunique()),
        "test_batteries": int(test_df["battery_id"].nunique()),
        "soh_model": {
            "algorithm": "RandomForestRegressor",
            "train": soh_train_metrics,
            "test": soh_test_metrics,
            "cv_group_5fold_r2_mean": round(float(np.mean(soh_cv_r2)), 4),
            "cv_group_5fold_r2_std": round(float(np.std(soh_cv_r2)), 4),
            "baseline_ridge_test": soh_baseline_test,
        },
        "rul_model": {
            "algorithm": "RandomForestRegressor",
            "eol_threshold_soh": EOL_SOH_THRESHOLD,
            "train": rul_train_metrics,
            "test": rul_test_metrics,
            "cv_group_5fold_r2_mean": round(float(np.mean(rul_cv_r2)), 4),
            "cv_group_5fold_r2_std": round(float(np.std(rul_cv_r2)), 4),
            "baseline_ridge_test": rul_baseline_test,
        },
        "risk_model": {
            "algorithm": "RandomForestClassifier",
            "train": risk_train_metrics,
            "test": risk_test_metrics,
            "cv_group_5fold_accuracy_mean": round(float(np.mean(risk_cv_acc)), 4),
            "cv_group_5fold_accuracy_std": round(float(np.std(risk_cv_acc)), 4),
            "baseline_logreg_test": risk_baseline_test,
        },
    }

    model_metadata = {
        "model_version": MODEL_VERSION,
        "training_date": trained_at,
        "dataset_source": "In-memory electrochemical Li-ion degradation calibration (no external dataset files)",
        "dataset_type": "in_memory_physics_calibrated",
        "external_dataset_used": False,
        "is_real_measured_data": False,
        "feature_names": FEATURE_ORDER,
        "feature_order": FEATURE_ORDER,
        "frontend_field_mapping": {"usage_time": "discharge_time"},
        "target_definitions": {
            "soh": "State of Health percentage (0-100%, ratio of degraded capacity to baseline nominal capacity)",
            "rul": f"Remaining Useful Life in estimated cycles until SOH reaches EOL threshold ({EOL_SOH_THRESHOLD}%)",
            "risk": "Failure risk category (Low Risk, Medium Risk, High Risk) from SOH, RUL, thermal stress, and resistance growth",
        },
        "training_configuration": {
            "random_seed": seed,
            "split_method": "GroupShuffleSplit by battery_id (80/20)",
            "soh_regressor": {
                "type": "RandomForestRegressor",
                "n_estimators": 220,
                "max_depth": 18,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
            },
            "rul_regressor": {
                "type": "RandomForestRegressor",
                "n_estimators": 220,
                "max_depth": 18,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
            },
            "risk_classifier": {
                "type": "RandomForestClassifier",
                "n_estimators": 220,
                "max_depth": 18,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
            },
        },
        "evaluation_summary": {
            "soh_test_mae": soh_test_metrics["mae"],
            "soh_test_rmse": soh_test_metrics["rmse"],
            "soh_test_r2": soh_test_metrics["r2"],
            "rul_test_mae": rul_test_metrics["mae"],
            "rul_test_rmse": rul_test_metrics["rmse"],
            "rul_test_r2": rul_test_metrics["r2"],
            "risk_test_accuracy": risk_test_metrics["accuracy"],
            "risk_test_f1_weighted": risk_test_metrics["f1_weighted"],
        },
    }

    (target_dir / "evaluation_metrics.json").write_text(
        json.dumps(evaluation_metrics, indent=2), encoding="utf-8"
    )
    (target_dir / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )

    logger.info("SOH Test  -> MAE: %.3f | RMSE: %.3f | R2: %.4f (Baseline Ridge R2: %.4f)",
                soh_test_metrics["mae"], soh_test_metrics["rmse"], soh_test_metrics["r2"], soh_baseline_test["r2"])
    logger.info("RUL Test  -> MAE: %.3f | RMSE: %.3f | R2: %.4f (Baseline Ridge R2: %.4f)",
                rul_test_metrics["mae"], rul_test_metrics["rmse"], rul_test_metrics["r2"], rul_baseline_test["r2"])
    logger.info("Risk Test -> Accuracy: %.4f | F1: %.4f (Baseline LogReg Acc: %.4f)",
                risk_test_metrics["accuracy"], risk_test_metrics["f1_weighted"], risk_baseline_test["accuracy"])
    logger.info("Saved models, metadata, and evaluation metrics to %s", target_dir)

    return evaluation_metrics


if __name__ == "__main__":
    train_and_save_models()
