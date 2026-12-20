from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    FIGURES_DIR,
    ID_COL,
    NUMERIC_COLS,
    PIPELINE_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COL,
)
from src.features import split_features_target


def interpret_model(
    data_path: str | Path = PROCESSED_DATA_PATH,
    pipeline_path: str | Path = PIPELINE_PATH,
    figures_dir: str | Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Calculate test permutation importance and a model-specific explanation."""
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

    X_train, X_test, _, y_test = split_features_target(data)
    pipeline = joblib.load(pipeline_path)
    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Permuting raw inputs measures their contribution through the complete pipeline.
    permutation = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    permutation_table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    top_permutation = permutation_table.head(15).sort_values(
        "importance_mean", ascending=True
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.barplot(
        data=top_permutation,
        x="importance_mean",
        y="feature",
        color="steelblue",
        ax=ax,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        title="Test-set permutation importance (ROC-AUC decrease)",
        xlabel="Mean decrease in ROC-AUC",
        ylabel="Input feature",
    )
    fig.tight_layout()
    fig.savefig(
        output_dir / "10_permutation_importance.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, LogisticRegression):
        preprocessor = pipeline.named_steps["preprocessor"]
        coefficients = pd.DataFrame(
            {
                "feature": preprocessor.get_feature_names_out(),
                "coefficient": classifier.coef_[0],
            }
        )
        coefficients["absolute_coefficient"] = coefficients["coefficient"].abs()
        coefficients = coefficients.sort_values(
            "absolute_coefficient", ascending=False
        )
        top_coefficients = coefficients.head(20).sort_values("coefficient")
        colors = [
            "firebrick" if value < 0 else "steelblue"
            for value in top_coefficients["coefficient"]
        ]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(
            top_coefficients["feature"],
            top_coefficients["coefficient"],
            color=colors,
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(
            title="Largest logistic-regression coefficients",
            xlabel="Coefficient (positive values favor churn class)",
            ylabel="Transformed feature",
        )
        fig.tight_layout()
        fig.savefig(
            output_dir / "11_model_explanation.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)
        explanation_table = coefficients
        explanation_method = "logistic_regression_coefficients"
    else:
        background = X_train.sample(
            n=min(50, len(X_train)),
            random_state=RANDOM_STATE,
        )
        explanation_data = X_test.sample(
            n=min(100, len(X_test)),
            random_state=RANDOM_STATE,
        )
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        background_transformed = preprocessor.transform(background)
        explanation_transformed = preprocessor.transform(explanation_data)
        feature_names = preprocessor.get_feature_names_out()

        def churn_probability(rows: np.ndarray) -> np.ndarray:
            return classifier.predict_proba(rows)[:, 1]

        # A bounded background and explanation sample keep model-agnostic SHAP tractable.
        explainer = shap.Explainer(
            churn_probability,
            background_transformed,
            algorithm="permutation",
        )
        shap_values = explainer(
            explanation_transformed,
            max_evals=2 * len(feature_names) + 1,
        )
        shap_importance = np.abs(shap_values.values).mean(axis=0)
        explanation_table = pd.DataFrame(
            {
                "feature": feature_names,
                "mean_absolute_shap_value": shap_importance,
            }
        ).sort_values("mean_absolute_shap_value", ascending=False)
        shap.summary_plot(
            shap_values.values,
            feature_names=feature_names,
            plot_type="bar",
            show=False,
            max_display=15,
        )
        fig = plt.gcf()
        fig.savefig(
            output_dir / "11_model_explanation.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)
        explanation_method = "shap_permutation"

    print("Top test-set permutation importance:")
    print(permutation_table.head(10).to_string(index=False))
    print(f"Explanation method: {explanation_method}")
    print(f"Saved interpretation figures to: {output_dir}")
    return {
        "permutation_importance": permutation_table,
        "explanation_method": explanation_method,
        "explanation": explanation_table,
        "figure_paths": [
            output_dir / "10_permutation_importance.png",
            output_dir / "11_model_explanation.png",
        ],
    }


if __name__ == "__main__":
    interpret_model()