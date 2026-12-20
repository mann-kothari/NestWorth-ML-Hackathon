# M5 — Boosting Models

## 1. Objective

Checkpoint 5 evaluates boosting algorithms for both NestWorth prediction tasks:

- Regression: predict `price_lakh`.
- Classification: predict `sold_30d`.

The models evaluated are AdaBoost and XGBoost.

## 2. Dataset and preprocessing

- Training observations: 4,000
- Original predictor features: 15
- Regression target: `price_lakh`
- Classification target: `sold_30d`
- Missing target values: None

Preprocessing uses the shared tree preprocessor:
- Numerical features: median imputation.
- Categorical features: most-frequent imputation and one-hot encoding.
- Preprocessing is included inside sklearn pipelines during cross-validation.

## 3. Model evaluation

A five-fold cross-validation strategy is used with the project's shared split configuration.

Primary metrics:
- Regression: R².
- Classification: ROC-AUC.

### Regression results

| Model | Mean CV R² | CV standard deviation |
|---|---:|---:|
| AdaBoost | 0.636419 | 0.025880 |
| XGBoost | **0.879303** | 0.006834 |

Best XGBoost parameters:

- Learning rate: 0.07
- Maximum depth: 4
- Estimators: 350

### Classification results

| Model | Mean CV ROC-AUC | CV standard deviation |
|---|---:|---:|
| AdaBoost | 0.732764 | 0.018823 |
| XGBoost | **0.755798** | 0.019851 |

Best XGBoost parameters:

- Learning rate: 0.07
- Maximum depth: 2
- Estimators: 350

## 4. XGBoost early stopping

A separate 80:20 holdout experiment was used for early stopping. The validation set was not used in fitting the preprocessing transformer.

### Regression

- Best iteration: 227
- Validation R²: 0.878554
- Validation RMSE: 14.099105
- Validation MAE: 9.919830
- Validation MAPE: 10.192516%

### Classification

- Best iteration: 192
- Validation ROC-AUC: 0.737747
- Validation accuracy: 0.666250
- Validation precision: 0.663265
- Validation recall: 0.658228
- Validation F1: 0.660737

Holdout metrics are reported separately from five-fold CV metrics.

## 5. Feature importance

### Regression

The leading XGBoost features include:
1. area_sqft
2. locality_Pimpri
3. locality_Katraj
4. locality_Undri
5. locality_Hadapsar
6. bathrooms
7. builder_grade_C
8. locality_Viman Nagar
9. amenities_score
10. builder_grade_A

### Classification

The leading XGBoost features include:
1. bhk
2. builder_grade_A
3. furnishing_Furnished
4. amenities_score
5. locality_Baner
6. age_years
7. locality_Hadapsar
8. locality_Wakad
9. locality_Undri
10. listing_month

Feature importance represents model usage and should not be interpreted as causation.

## 6. Comparison with previous checkpoints

Previous reported regression benchmark:
- Ridge V2: CV R² 0.872048.

Previous reported classification benchmark:
- Gradient Boosting: CV ROC-AUC 0.741825.

M5 XGBoost has higher reported scores on both tasks. However, these historical comparisons are preliminary because the experiments were conducted in separate evaluation workflows. A common-fold unified comparison is needed before replacing the previous selected models.

## 7. Generated outputs

### Scripts
- `src/models/boosting.py`
- `src/experiments/m5_boosting_analysis.py`

### Reports
- `m5_regression_cv_summary.csv`
- `m5_classification_cv_summary.csv`
- `m5_regression_fold_results.csv`
- `m5_classification_fold_results.csv`
- `m5_regression_adaboost_tuning.csv`
- `m5_regression_xgboost_tuning.csv`
- `m5_classification_adaboost_tuning.csv`
- `m5_classification_xgboost_tuning.csv`
- `m5_regression_early_stopping.csv`
- `m5_classification_early_stopping.csv`
- `m5_early_stopping_summary.csv`
- `m5_regression_xgboost_feature_importance.csv`
- `m5_classification_xgboost_feature_importance.csv`

### Saved models
- `artifacts/m5_xgboost_regression_early_stopping.joblib`
- `artifacts/m5_xgboost_classification_early_stopping.joblib`

## 8. Conclusion

XGBoost achieved the strongest five-fold CV score among the two boosting algorithms for both regression and classification. Early stopping also produced competitive holdout results.

The M5 findings are promising, but final model selection should follow a unified comparison using identical folds and evaluation procedures across the previous and new models.