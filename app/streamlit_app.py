import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.config import (
    ALLOWED_CATEGORIES,
    BINARY_COLS,
    CATEGORICAL_COLS,
    PREDICTION_INPUT_RANGES,
)
from src.predict import PredictionError, predict_churn


st.set_page_config(page_title="Customer Churn Prediction")
st.title("Intelligent Customer Churn Prediction")
st.write(
    "Enter the customer's current service details to receive a model-based "
    "churn estimate."
)
st.info(
    "This score comes from a model trained with class weighting, so it ranks "
    "customers by relative risk and is not an exact percentage chance of "
    "leaving. It is not a guarantee. Use human judgment before making "
    "customer decisions."
)

input_data = {}
with st.sidebar:
    st.header("Customer details")
    with st.form("churn_prediction_form"):
        tenure_min, tenure_max = PREDICTION_INPUT_RANGES["tenure"]
        input_data["tenure"] = st.number_input(
            "Tenure (months)",
            min_value=tenure_min,
            max_value=tenure_max,
            value=12,
            step=1,
        )

        monthly_min, monthly_max = PREDICTION_INPUT_RANGES["MonthlyCharges"]
        input_data["MonthlyCharges"] = st.number_input(
            "Monthly charges",
            min_value=float(monthly_min),
            max_value=float(monthly_max),
            value=50.0,
            step=0.01,
        )

        total_min, total_max = PREDICTION_INPUT_RANGES["TotalCharges"]
        input_data["TotalCharges"] = st.number_input(
            "Total charges",
            min_value=float(total_min),
            max_value=float(total_max),
            value=600.0,
            step=0.01,
        )

        for field in BINARY_COLS:
            if field == "SeniorCitizen":
                input_data[field] = st.selectbox(
                    "Senior citizen",
                    options=[0, 1],
                    format_func=lambda value: "Yes" if value == 1 else "No",
                )
            else:
                label = field.replace("_", " ")
                input_data[field] = st.selectbox(
                    label,
                    options=ALLOWED_CATEGORIES[field],
                )

        for field in CATEGORICAL_COLS:
            label = field.replace("_", " ")
            input_data[field] = st.selectbox(
                label,
                options=ALLOWED_CATEGORIES[field],
            )

        submitted = st.form_submit_button("Estimate churn risk")

if submitted:
    try:
        prediction = predict_churn(input_data)
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        PredictionError,
        ImportError,
        EOFError,
    ) as error:
        st.error(f"Prediction could not be completed: {error}")
    else:
        probability = prediction["churn_probability"]
        if prediction["predicted_class"] == 1:
            st.subheader("Predicted class: Churn")
        else:
            st.subheader("Predicted class: No churn")
        st.metric("Churn risk score", f"{probability:.1%}")
        st.progress(probability, text=f"Risk band: {prediction['risk_band']}")
        st.caption(
            "Risk bands: Low < 0.33, Moderate < 0.67, High >= 0.67. "
            "The class decision uses the threshold selected during training."
        )