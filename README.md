# Intelligent Customer Churn Prediction & Business Decision Support System

An end-to-end, reproducible machine-learning workflow for exploring customer churn, training and evaluating classifiers, interpreting model behavior, and estimating churn risk from customer service details.

The project is designed as a learning and decision-support tool. It does not establish why a customer churns or guarantee that a retention action will prevent churn.

## Dataset source and licence

- Dataset: IBM Telco Customer Churn sample data, redistributed on Kaggle.
- Source page: <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
- Licence: **Unverified.** The dataset licence has not been confirmed. This project is for educational/assessment use only; check the Kaggle dataset page and applicable IBM terms before submission or redistribution. The raw CSV is not included in this repository.
- Place the downloaded CSV at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Do not modify the raw file.

## Project structure

```text
churn-prediction-system/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   ├── DATA_SOURCE.md
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       └── telco_churn_clean.csv
├── notebooks/
│   ├── 01_data_inspection_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_modeling_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_cleaning.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── interpret.py
│   └── predict.py
├── models/
│   ├── churn_pipeline.joblib
│   ├── model_params.json
│   └── metrics.json
├── app/
│   └── streamlit_app.py
├── reports/
│   ├── figures/
│   ├── model_evaluation_summary.md
│   └── business_insights.md
├── tests/
│   └── test_predict.py
└── video/
    └── VIDEO_LINK.md
```

Generated datasets, model artifacts, evaluation figures, and reports are created when their respective workflow steps run.

## Environment setup

Use Python 3.10 or later. From the project root, create and activate a virtual environment in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run commands using `.\.venv\Scripts\python.exe` instead.

## Workflow

Run commands from the `churn-prediction-system` project root.

### Clean and inspect the data

After placing the raw CSV at the path above:

```powershell
python -c "from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH; from src.data_cleaning import clean_data; clean_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)"
```

The raw CSV is read without modification. The cleaned output is written to `data/processed/telco_churn_clean.csv`. The cleaning step reports data types, class distribution, duplicate/category checks, invalid values, and IQR outlier counts.

You can also open and run `notebooks/01_data_inspection_cleaning.ipynb` in VS Code with the project environment selected.

### Explore the data

Run `notebooks/02_eda.ipynb` after cleaning. It examines churn rates by customer and service segments, numeric distributions, feature correlations, and two-way segment comparisons. It saves figures in `reports/figures/`; its numerical observations are computed from the cleaned dataset when run.

### Train and evaluate

```powershell
python -m src.train
python -m src.evaluate
python -m src.interpret
```

Training splits the data before fitting preprocessing, compares Logistic Regression, Random Forest, and HistGradientBoosting with stratified cross-validation, lightly tunes the top candidate, and evaluates the selected model on the held-out split. The model pipeline, parameters, and metrics are saved under `models/`. Evaluation and interpretation figures are saved under `reports/figures/`; the evaluation report is generated at `reports/model_evaluation_summary.md`.

Run `notebooks/03_modeling_evaluation.ipynb` after training to view the comparison, held-out results, threshold analysis, and interpretation figures.

### Run the Streamlit app

Train the pipeline first, then run:

```powershell
python -m streamlit run app/streamlit_app.py
```

The form validates customer fields and displays the model's predicted class, churn probability, and risk band. Predictions are estimates, not guarantees.

### Run tests

```powershell
python -m pytest
```

## Results summary

**Selected model:** Logistic Regression (class_weight="balanced"), chosen for the highest cross-validation ROC-AUC and no sign of overfitting. Decision threshold: 0.60, chosen from training out-of-fold predictions only (not the test set).

**Model comparison (stratified 5-fold CV on the training set, validation means):**

| Model | ROC-AUC | F1 | Recall | Precision | Train ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.846 | 0.628 | 0.801 | 0.517 | 0.849 |
| Random Forest | 0.821 | 0.536 | 0.466 | 0.632 | 0.9999 |
| HistGradientBoosting | 0.833 | 0.620 | 0.708 | 0.552 | 0.976 |

Random Forest and HistGradientBoosting overfit (much higher training than validation scores). Logistic Regression does not.

**Held-out test set (1,409 customers, threshold 0.60):**

| Metric | Value |
|---|---|
| ROC-AUC | 0.841 |
| PR-AUC | 0.627 |
| Precision | 0.542 |
| Recall | 0.709 |
| F1 | 0.614 |

Confusion matrix: 811 true negatives, 224 false positives, 109 false negatives, 265 true positives.

Train vs test ROC-AUC: 0.849 vs 0.841 (gap 0.009), so no overfitting. Accuracy is about 76%, only slightly above the 73.5% baseline of predicting "stays" for everyone, so recall, precision, F1 and ROC-AUC are used instead.

## Limitations

- The dataset is historical and may not represent current customers or future behavior.
- Class weighting and a selected decision threshold do not remove uncertainty or guarantee calibrated probabilities.
- A false positive may consume contact or offer budget; a false negative may miss a customer who churns. The appropriate threshold depends on campaign costs and should be reviewed by business owners.
- Subgroup metrics can highlight differences but do not, on their own, establish whether a model is fair. Review sample sizes, data quality, policy context, and applicable governance requirements.
- EDA associations, model coefficients, and feature importance do not prove causation. The impact of a retention campaign requires separate evaluation.
- The dataset's licence remains unverified; confirm the terms before submission or redistribution.

## AI assistance disclosure

GitHub Copilot was used to assist with code, and all code was reviewed and understood by me.

## Project links

- GitHub: `https://github.com/mrunalg141/churn-prediction-system.git`
- Video: `ADD_VIDEO_URL`