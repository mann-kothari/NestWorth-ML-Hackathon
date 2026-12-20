# M7 Final Model Evaluation and Selection

## Evaluation protocol

- Regression: independent 20% holdout.
- Classification: 70% training, 10% threshold validation,
  and 20% untouched test.
- Classification threshold selected by validation F1.
- Previous five-fold CV scores are reported separately.

## Selected regression model: XGBoost

- R2: 0.8791
- RMSE: 14.0662
- MAE: 9.9135
- MAPE: 10.18%

## Selected classification model: XGBoost

- Threshold: 0.38
- Validation F1: 0.7184
- Validation precision: 0.6378
- Validation recall: 0.8223
- Validation accuracy: 0.6825
- ROC-AUC: 0.7513
- Accuracy: 0.6725
- Precision: 0.6267
- Recall: 0.8329
- F1: 0.7152

## Selection rationale

M5 tuned XGBoost recorded the strongest available five-fold
CV score for both regression and classification.

The M7 holdout metrics provide a separate evaluation of
freshly trained XGBoost models. They must not be directly
mixed with earlier cross-validation scores.

Classification threshold was selected using validation data,
not the final test set.

See the M7 comparison CSV, confusion matrix, threshold analysis,
and regression residual plot for supporting evidence.
