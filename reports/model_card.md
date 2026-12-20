# NestWorth — Model Card

## 1. Project Overview

- **Project Name:** NestWorth
- **Domain:** Real Estate Analytics
- **Objective:** Pune Housing Price and Quick-Sale Prediction
- **Prediction Tasks:** Regression and Binary Classification

## 2. Problem Statement

NestWorth predicts:
1. Residential property selling price in lakh (`price_lakh`).
2. Probability of a property being sold within 30 days (`sold_30d`).

## 3. Dataset

| Attribute | Value |
|---|---|
| Training records | 4,000 |
| Test records | 1,500 |
| Original input features | 15 |
| Regression target | price_lakh |
| Classification target | sold_30d |
| Random state | 42 |
| Cross-validation | 5-fold |

The identifier and both target columns are excluded from model inputs.

## 4. Regression Model

| Attribute | Details |
|---|---|
| Model | Ridge Regression V2 |
| Algorithm | Ridge Regression |
| Alpha | 100.0 |
| Feature Engineering | M3 V2 |
| Mean CV R² | 0.872048 |
| Overall OOF R² | 0.872107 |
| Mean CV RMSE | 14.692223 lakh |
| MAE | 10.306328 lakh |
| MAPE | 10.916366% |

## 5. Classification Model

| Attribute | Details |
|---|---|
| Model | Gradient Boosting Classifier |
| Algorithm | Gradient Boosting |
| Number of estimators | 150 |
| Learning rate | 0.05 |
| Maximum depth | 3 |
| Mean CV ROC-AUC | 0.741825 |
| Accuracy | 0.674500 |
| Precision | 0.666434 |
| Recall | 0.681372 |
| F1-score | 0.673711 |

## 6. Preprocessing

**Numerical features**
- Median imputation.
- Standard scaling for linear and ANN models.
- No scaling for tree-based models.

**Categorical features**
- Most-frequent-value imputation.
- One-hot encoding.
- Unknown-category handling.

**Leakage prevention**
- Identifier and target columns excluded from predictors.
- Preprocessing fitted inside cross-validation pipelines.
- Five-fold KFold for regression.
- Five-fold StratifiedKFold for classification.

## 7. Feature Engineering

The regression pipeline uses M3 V2 feature engineering, including:

- Logarithmic and squared area.
- Area per BHK and bathroom.
- Relative floor position.
- Property-age transformations.
- Metro accessibility.
- Area and locality interactions.
- Area and builder-grade interactions.
- Area and property-configuration interactions.
- Cyclical listing-month features.

## 8. Intended Use

The models are intended to provide:
- Indicative property price estimates.
- Estimated probability of sale within 30 days.
- Decision-support information for property listing and evaluation.

Predictions should be treated as estimates, not guaranteed market outcomes.

## 9. Limitations and Risks

- Reported performance is based on development cross-validation and OOF estimates.
- Independent hidden test-set accuracy has not been established.
- Model selection on repeated validation folds may introduce optimism.
- Unusual properties may have larger prediction errors.
- Classification probabilities may require calibration.
- Model outputs should not replace professional property valuation or market assessment.

## 10. Deployment Status

- Final regression and classification prediction pipelines: implemented in the submission-generation script.
- Final submission: `submissions/nestworth_final_submission.csv`.
- Submission records: 1,500.
- Submission integrity checks: passed.
- Streamlit interface: prototype; final model integration is pending.

## 11. Reproducibility

Final prediction generation:

```bash
python -m src.evaluation.generate_submission
```

The project uses random state 42 and the documented five-fold validation workflows.

## 12. Model Monitoring and Future Improvements

- Integrate the trained models into Streamlit.
- Monitor prediction errors as new property data becomes available.
- Evaluate classification probability calibration.
- Conduct independent model validation.
- Reassess model performance when market conditions change.

---

**NestWorth — Pune Housing Price and Quick-Sale Prediction**