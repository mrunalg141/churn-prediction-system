import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    NUMERIC_COLS,
    RANDOM_STATE,
    TARGET_COL,
)


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps that are fitted only on each training fold."""
    numeric_pipeline = Pipeline(
        steps=[
            # Median imputation is less sensitive to skewed charge values than a mean.
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            # Impute missing labels using training-fold values, not the full dataset.
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Dense output keeps the preprocessing compatible with HistGradientBoosting.
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("categorical", categorical_pipeline, BINARY_COLS + CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def split_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the reproducible, stratified holdout before any estimator is fitted."""
    features = data.drop(columns=[ID_COL, TARGET_COL])
    target = data[TARGET_COL].astype("int64")
    return train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )