from pathlib import Path

import pandas as pd

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    NUMERIC_COLS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COL,
)


def clean_data(raw_path: str | Path, out_path: str | Path) -> pd.DataFrame:
    """Inspect, standardize, validate, and save the raw churn data."""
    data = pd.read_csv(raw_path)

    required_columns = {
        ID_COL,
        TARGET_COL,
        *NUMERIC_COLS,
        *BINARY_COLS,
        *CATEGORICAL_COLS,
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    print(f"Raw shape: {data.shape}")
    print("Raw dtypes:")
    print(data.dtypes.to_string())
    print("Raw class distribution:")
    print(data[TARGET_COL].value_counts(dropna=False).to_string())

    total_charges_source = data["TotalCharges"].copy()
    blank_total_charges = total_charges_source.isna() | total_charges_source.eq("")
    data["tenure"] = pd.to_numeric(data["tenure"], errors="coerce")
    data["MonthlyCharges"] = pd.to_numeric(
        data["MonthlyCharges"], errors="coerce"
    )
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    missing_total_charges = data["TotalCharges"].isna()
    invalid_total_charges = missing_total_charges & ~blank_total_charges
    zero_tenure_missing = blank_total_charges & data["tenure"].eq(0)
    other_missing = blank_total_charges & ~data["tenure"].eq(0)
    print(f"TotalCharges missing after numeric conversion: {missing_total_charges.sum()}")
    print(f"Nonblank TotalCharges values that could not be parsed: {invalid_total_charges.sum()}")
    print(f"Missing TotalCharges with tenure = 0: {zero_tenure_missing.sum()}")
    print(f"Missing TotalCharges with tenure != 0 or unknown: {other_missing.sum()}")
    if zero_tenure_missing.any():
        # A customer with no tenure has not accumulated any charges.
        data.loc[zero_tenure_missing, "TotalCharges"] = 0
        print("Decision: filled missing TotalCharges with 0 only when tenure = 0.")
    if other_missing.any():
        print("Decision: did not impute TotalCharges when tenure is nonzero or unknown.")

    category_columns = [*BINARY_COLS, *CATEGORICAL_COLS]
    for column in category_columns:
        if column != "SeniorCitizen":
            data[column] = data[column].astype("string").str.lower()

    exact_duplicates = int(data.duplicated().sum())
    duplicate_ids = int(data[ID_COL].duplicated().sum())
    print(f"Exact duplicate rows (not removed): {exact_duplicates}")
    print(f"Duplicate customer IDs (not removed): {duplicate_ids}")

    print("Standardized category values:")
    for column in category_columns:
        print(f"{column}: {data[column].value_counts(dropna=False).to_dict()}")
    print(
        "Service labels such as 'no internet service' and 'no phone service' "
        "remain distinct from 'no' because they describe different situations."
    )

    invalid_numeric = {}
    for column in NUMERIC_COLS:
        invalid_numeric[column] = int(data[column].isna().sum())
    negative_charges = {
        column: int(data[column].lt(0).sum())
        for column in ("MonthlyCharges", "TotalCharges")
    }
    invalid_tenure = int((~data["tenure"].between(0, 72)).sum())

    senior_citizen = pd.to_numeric(data["SeniorCitizen"], errors="coerce")
    invalid_senior_citizen = int((~senior_citizen.isin([0, 1])).sum())
    normalized_churn = data[TARGET_COL].astype("string").str.lower()
    invalid_churn = int((~normalized_churn.isin(["yes", "no"])).sum())
    print(f"Missing or nonnumeric values in numeric columns: {invalid_numeric}")
    print(f"Negative charge values: {negative_charges}")
    print(f"Tenure values outside 0-72 months: {invalid_tenure}")
    print(f"SeniorCitizen values outside 0/1: {invalid_senior_citizen}")
    print(f"Churn values outside Yes/No: {invalid_churn}")

    print("IQR outlier report (no rows are removed):")
    for column in NUMERIC_COLS:
        values = data[column].dropna()
        if values.empty:
            print(f"{column}: no numeric values available")
            continue
        lower_quartile = values.quantile(0.25)
        upper_quartile = values.quantile(0.75)
        interquartile_range = upper_quartile - lower_quartile
        lower_fence = lower_quartile - 1.5 * interquartile_range
        upper_fence = upper_quartile + 1.5 * interquartile_range
        outlier_count = int(
            ((values < lower_fence) | (values > upper_fence)).sum()
        )
        print(
            f"{column}: {outlier_count} values outside "
            f"[{lower_fence:.2f}, {upper_fence:.2f}]"
        )

    has_invalid_data = (
        any(count > 0 for count in invalid_numeric.values())
        or invalid_total_charges.any()
        or any(count > 0 for count in negative_charges.values())
        or invalid_tenure > 0
        or invalid_senior_citizen > 0
        or invalid_churn > 0
    )
    if has_invalid_data:
        raise ValueError("Invalid values remain; see the reports above.")

    data["SeniorCitizen"] = senior_citizen.astype("int64")
    data[TARGET_COL] = normalized_churn.map({"no": 0, "yes": 1}).astype("int64")

    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    print(f"Cleaned data saved to: {output_path}")
    print(f"Cleaned shape: {data.shape}")
    return data


if __name__ == "__main__":
    raw_data = pd.read_csv(RAW_DATA_PATH)
    blank_total_charges = (
        raw_data["TotalCharges"].isna()
        | raw_data["TotalCharges"].astype("string").str.strip().eq("")
    )
    zero_tenure = pd.to_numeric(raw_data["tenure"], errors="coerce").eq(0)
    missing_values_handled = int((blank_total_charges & zero_tenure).sum())
    cleaned_data = clean_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)

    print("Cleaning summary:")
    print(
        f"Rows before/after: {len(raw_data)} / {len(cleaned_data)}; "
        f"columns before/after: {raw_data.shape[1]} / {cleaned_data.shape[1]}"
    )
    print(
        "Duplicates removed: 0 "
        f"(duplicate rows remaining: {cleaned_data.duplicated().sum()})"
    )
    print(
        f"Missing TotalCharges handled at tenure 0: {missing_values_handled}"
    )
    print(f"Saved file: {PROCESSED_DATA_PATH}")