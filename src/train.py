import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    METRICS_PATH,
    MODELS_DIR,
    NUMERIC_COLS,
    MODEL_PARAMS_PATH,
    PIPELINE_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COL,
)
from src.features import build_preprocessor, split_features_target


SCORING = {
    "roc_auc": "roc_auc",
    "f1": "f1",
    "recall": "recall",
    "precision": "precision",
}


def _build_model_pipelines() -> dict[str, Pipeline]:
    """Build comparable models with identical fold-fitted preprocessing."""
    # Balanced class weights address the minority churn class without resampling rows.
    # These models compare a linear baseline, bagged trees, and boosted trees.
    classifiers = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=150,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            learning_rate=0.1,
            max_iter=150,
            max_leaf_nodes=31,
            random_state=RANDOM_STATE,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def _measure_performance(
    actual: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Calculate threshold and probability-based binary classification metrics."""
    predicted = (probabilities >= threshold).astype("int64")
    return {
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).tolist(),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "pr_auc_average_precision": float(
            average_precision_score(actual, probabilities)
        ),
    }


def train_models(data_path: str | Path = PROCESSED_DATA_PATH) -> dict[str, Any]:
    """Compare, tune, evaluate, and persist the churn classification pipeline."""
    data = pd.read_csv(data_path)
    required_columns = {
        ID_COL,
        TARGET_COL,
        *NUMERIC_COLS,
        *BINARY_COLS,
        *CATEGORICAL_COLS,
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Cleaned CSV is missing columns: {sorted(missing_columns)}")
    if not data[TARGET_COL].isin([0, 1]).all():
        raise ValueError("Churn must contain only 0 and 1 in the cleaned CSV.")

    # Split before fitting any imputer, scaler, encoder, or model.
    # Keep one stratified 20% holdout for final evaluation and preserve class shares.
    X_train, X_test, y_train, y_test = split_features_target(data)
    if y_train.value_counts().min() < 5:
        raise ValueError("Each training class needs at least five rows for 5-fold CV.")

    # Shuffling makes folds representative; the seed makes the comparison reproducible.
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    model_pipelines = _build_model_pipelines()
    cv_summary: dict[str, dict[str, Any]] = {}

    for model_name, pipeline in model_pipelines.items():
        # Fold-local fitting keeps preprocessing statistics out of validation folds.
        # A single outer job avoids competing with the forest's internal parallelism.
        fold_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=1,
        )
        cv_summary[model_name] = {
            "validation": {
                metric: {
                    "mean": float(np.mean(fold_scores[f"test_{metric}"])),
                    "std": float(np.std(fold_scores[f"test_{metric}"])),
                }
                for metric in SCORING
            },
            "training_means": {
                metric: float(np.mean(fold_scores[f"train_{metric}"]))
                for metric in SCORING
            },
        }

    # ROC-AUC compares ranking quality without choosing a classification threshold.
    selected_model_name = max(
        cv_summary,
        key=lambda name: cv_summary[name]["validation"]["roc_auc"]["mean"],
    )
    tuning_grids = {
        "LogisticRegression": {"classifier__C": [0.1, 1.0, 10.0]},
        "RandomForest": {"classifier__max_depth": [None, 12]},
        "HistGradientBoosting": {
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_leaf_nodes": [15, 31],
        },
    }
    # Small grids reduce tuning cost while testing a few meaningful alternatives.
    search = GridSearchCV(
        estimator=model_pipelines[selected_model_name],
        param_grid=tuning_grids[selected_model_name],
        scoring="roc_auc",
        cv=cross_validation,
        refit=True,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    best_pipeline = search.best_estimator_

    # Pick a threshold from out-of-fold training probabilities, never from test results.
    oof_probabilities = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cross_validation,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    threshold_rows = []
    for threshold in np.linspace(0.1, 0.9, 17):
        labels = (oof_probabilities >= threshold).astype("int64")
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "precision": float(
                    precision_score(y_train, labels, zero_division=0)
                ),
                "recall": float(recall_score(y_train, labels, zero_division=0)),
                "f1": float(f1_score(y_train, labels, zero_division=0)),
            }
        )
    # Optimize F1 on training-only out-of-fold scores to balance precision and recall.
    selected_threshold = max(threshold_rows, key=lambda row: row["f1"])["threshold"]

    # The final model is already refit on training data; use test data only here.
    train_probabilities = best_pipeline.predict_proba(X_train)[:, 1]
    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    train_performance = _measure_performance(
        y_train, train_probabilities, selected_threshold
    )
    test_performance = _measure_performance(
        y_test, test_probabilities, selected_threshold
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, PIPELINE_PATH)

    model_params = {
        "selected_model": selected_model_name,
        "selected_threshold": selected_threshold,
        "selection_metric": "roc_auc",
        "random_state": RANDOM_STATE,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "candidate_hyperparameters": {
            name: pipeline.named_steps["classifier"].get_params(deep=False)
            for name, pipeline in model_pipelines.items()
        },
        "tuning": {
            "method": "GridSearchCV",
            "scoring": "roc_auc",
            "best_cv_roc_auc": float(search.best_score_),
            "best_params": search.best_params_,
        },
    }
    with MODEL_PARAMS_PATH.open("w", encoding="utf-8") as file:
        json.dump(model_params, file, indent=2)

    metrics = {
        "random_state": RANDOM_STATE,
        "split": {"test_size": 0.2, "stratified": True},
        "cross_validation": {
            "n_splits": 5,
            "scoring": list(SCORING),
            "models": cv_summary,
        },
        "selected_model": selected_model_name,
        "threshold_analysis": {
            "selection_data": "training out-of-fold probabilities",
            "selection_metric": "f1",
            "selected_threshold": selected_threshold,
            "thresholds": threshold_rows,
        },
        "training_performance": train_performance,
        "test_performance": test_performance,
        "generalization_gap": {
            "roc_auc_train_minus_test": (
                train_performance["roc_auc"] - test_performance["roc_auc"]
            ),
            "roc_auc_cv_training_minus_validation": (
                cv_summary[selected_model_name]["training_means"]["roc_auc"]
                - cv_summary[selected_model_name]["validation"]["roc_auc"]["mean"]
            ),
        },
    }
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"Selected model: {selected_model_name}")
    print(f"Selected threshold (training OOF F1): {selected_threshold:.2f}")
    print("Model comparison (stratified 5-fold CV means):")
    print(
        f"{'Model':<24} {'ROC-AUC mean +/- SD':>23} "
        f"{'F1':>8} {'Recall':>8} {'Precision':>11}"
    )
    print("-" * 78)
    for model_name, summary in cv_summary.items():
        validation = summary["validation"]
        roc_auc = validation["roc_auc"]
        print(
            f"{model_name:<24} "
            f"{roc_auc['mean']:.4f} +/- {roc_auc['std']:.4f} "
            f"{validation['f1']['mean']:>8.4f} "
            f"{validation['recall']['mean']:>8.4f} "
            f"{validation['precision']['mean']:>11.4f}"
        )
    print(f"Final test metrics: {test_performance}")
    print("Saved artifact paths:")
    print(f"  Pipeline: {PIPELINE_PATH}")
    print(f"  Parameters: {MODEL_PARAMS_PATH}")
    print(f"  Metrics: {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train_models()