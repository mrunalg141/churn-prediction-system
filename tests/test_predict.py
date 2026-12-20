import pytest

import src.predict as predict_module


@pytest.fixture
def valid_customer():
    return {
        "tenure": 12,
        "MonthlyCharges": 50.0,
        "TotalCharges": 600.0,
        "gender": " Female ",
        "SeniorCitizen": 0,
        "Partner": "no",
        "Dependents": "no",
        "PhoneService": "yes",
        "PaperlessBilling": "yes",
        "MultipleLines": "no",
        "InternetService": "DSL",
        "OnlineSecurity": "no",
        "OnlineBackup": "no",
        "DeviceProtection": "no",
        "TechSupport": "no",
        "StreamingTV": "no",
        "StreamingMovies": "no",
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
    }


class FakePipeline:
    classes_ = [0, 1]

    def predict_proba(self, features):
        self.features = features
        return [[0.25, 0.75]]


def test_valid_input_returns_class_probability_and_risk_band(
    monkeypatch, valid_customer
):
    pipeline = FakePipeline()
    monkeypatch.setattr(predict_module, "load_pipeline", lambda: pipeline)
    monkeypatch.setattr(predict_module, "_load_threshold", lambda: 0.6)

    result = predict_module.predict_churn(valid_customer)

    assert result == {
        "predicted_class": 1,
        "churn_probability": 0.75,
        "risk_band": "High",
    }
    assert pipeline.features.loc[0, "gender"] == "female"
    assert pipeline.features.loc[0, "InternetService"] == "dsl"


def test_missing_fields_have_a_clear_error(valid_customer):
    del valid_customer["Contract"]

    with pytest.raises(ValueError, match="Missing required input fields:.*Contract"):
        predict_module.validate_input(valid_customer)


def test_invalid_category_has_a_clear_error(valid_customer):
    valid_customer["InternetService"] = "satellite"

    with pytest.raises(ValueError, match="InternetService must be one of"):
        predict_module.validate_input(valid_customer)


def test_out_of_range_value_has_a_clear_error(valid_customer):
    valid_customer["MonthlyCharges"] = 200.01

    with pytest.raises(ValueError, match="MonthlyCharges must be between 0.0 and 200.0"):
        predict_module.validate_input(valid_customer)


def test_non_numeric_value_has_a_clear_error(valid_customer):
    valid_customer["tenure"] = "twelve"

    with pytest.raises(TypeError, match="tenure must be a number"):
        predict_module.validate_input(valid_customer)