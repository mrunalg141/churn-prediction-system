import json
import math
import pickle
from numbers import Real
from typing import TYPE_CHECKING, Any

import joblib
import pandas as pd

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

from src.config import (
    ALLOWED_CATEGORIES,
    BINARY_COLS,
    CATEGORICAL_COLS,
    MODEL_PARAMS_PATH,
    PIPELINE_PATH,
    PREDICTION_INPUT_RANGES,
    RISK_BAND_THRESHOLDS,
    NUMERIC_COLS,
)


class PredictionError(RuntimeError):
    """Raised when a saved model cannot produce a valid prediction."""


def load_pipeline() -> "Pipeline":
    """Load and check the trained pipeline artifact."""
    if not PIPELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Trained pipeline not found at {PIPELINE_PATH}. Run src.train first."
        )
    if PIPELINE_PATH.stat().st_size == 0:
        raise ValueError(
            f"Trained pipeline at {PIPELINE_PATH} is empty. Run src.train first."
        )
    try:
        pipeline = joblib.load(PIPELINE_PATH)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
        ValueError,
        KeyError,
    ) as error:
        raise PredictionError(f"Could not load the trained pipeline: {error}") from error

    classes = getattr(pipeline, "classes_", None)
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise PredictionError("The saved pipeline does not support probability output.")
    if classes is None or 1 not in classes:
        raise PredictionError("The saved pipeline has no churn class labelled 1.")
    return pipeline


def _load_threshold() -> float:
    if not MODEL_PARAMS_PATH.is_file():
        raise FileNotFoundError(
            f"Model parameters not found at {MODEL_PARAMS_PATH}. Run src.train first."
        )
    if MODEL_PARAMS_PATH.stat().st_size == 0:
        raise ValueError(
            f"Model parameters at {MODEL_PARAMS_PATH} are empty. Run src.train first."
        )
    with MODEL_PARAMS_PATH.open(encoding="utf-8") as file:
        parameters = json.load(file)
    if not isinstance(parameters, dict):
        raise ValueError("Model parameters must contain a JSON object.")

    threshold = parameters.get("selected_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not 0 <= threshold <= 1
        or not math.isfinite(float(threshold))
    ):
        raise ValueError("Model parameters must contain a threshold between 0 and 1.")
    return float(threshold)


def _normalize_category(field: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text.")
    normalized = value.strip().lower()
    allowed = ALLOWED_CATEGORIES[field]
    if normalized not in allowed:
        choices = ", ".join(allowed)
        raise ValueError(
            f"{field} must be one of: {choices}. Received {value!r}."
        )
    return normalized


def validate_input(input_data: dict[str, Any]) -> dict[str, Any]:
    """Validate prediction fields and normalize text to the cleaned-data format."""
    if not isinstance(input_data, dict):
        raise TypeError("Prediction input must be a dictionary.")

    required_fields = set(NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS)
    missing_fields = required_fields.difference(input_data)
    extra_fields = set(input_data).difference(required_fields)
    if missing_fields:
        raise ValueError(f"Missing required input fields: {sorted(missing_fields)}")
    if extra_fields:
        raise ValueError(f"Unexpected input fields: {sorted(extra_fields)}")

    normalized: dict[str, Any] = {}
    for field in NUMERIC_COLS:
        value = input_data[field]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{field} must be a number.")
        try:
            numeric_value = float(value)
        except OverflowError as error:
            raise ValueError(f"{field} must be a finite number.") from error
        if not math.isfinite(numeric_value):
            raise ValueError(f"{field} must be a finite number.")
        minimum, maximum = PREDICTION_INPUT_RANGES[field]
        if not minimum <= numeric_value <= maximum:
            raise ValueError(
                f"{field} must be between {minimum} and {maximum} inclusive."
            )
        if field == "tenure":
            if not numeric_value.is_integer():
                raise ValueError("tenure must be a whole number of months.")
            normalized[field] = int(numeric_value)
        else:
            normalized[field] = numeric_value

    for field in BINARY_COLS:
        value = input_data[field]
        if field == "SeniorCitizen":
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("SeniorCitizen must be 0 or 1.")
            if value not in (0, 1):
                raise ValueError("SeniorCitizen must be 0 or 1.")
            normalized[field] = int(value)
        else:
            normalized[field] = _normalize_category(field, value)

    for field in CATEGORICAL_COLS:
        normalized[field] = _normalize_category(field, input_data[field])

    return normalized


def predict_churn(input_data: dict[str, Any]) -> dict[str, int | float | str]:
    """Return the predicted class, churn probability, and probability risk band."""
    normalized = validate_input(input_data)
    pipeline = load_pipeline()
    threshold = _load_threshold()
    feature_columns = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS
    features = pd.DataFrame([normalized], columns=feature_columns)

    try:
        probabilities = pipeline.predict_proba(features)
        positive_index = list(pipeline.classes_).index(1)
        churn_probability = float(probabilities[0][positive_index])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise PredictionError(f"The saved pipeline could not score this input: {error}") from error

    if not math.isfinite(churn_probability) or not 0 <= churn_probability <= 1:
        raise PredictionError("The saved pipeline returned an invalid churn probability.")

    low_threshold, high_threshold = RISK_BAND_THRESHOLDS
    if churn_probability < low_threshold:
        risk_band = "Low"
    elif churn_probability < high_threshold:
        risk_band = "Moderate"
    else:
        risk_band = "High"

    return {
        "predicted_class": int(churn_probability >= threshold),
        "churn_probability": churn_probability,
        "risk_band": risk_band,
    }