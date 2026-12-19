# NestWorth — M4: Trees and Bagging Regression

## Objective

Develop and optimize tree-based regression models for predicting property prices (`price_lakh`).

## Dataset

- Training records: 4,000
- Test records: 1,500
- Input features: 15
- Holdout split: 80:20
- Random seed: 42
- Cross-validation: 5-fold KFold

## Preprocessing

- Numerical missing values: Median imputation
- Categorical encoding: One-hot encoding
- Feature scaling: Not required
- Excluded columns: id, price_lakh, sold_30d

## Models Evaluated

| Model                       | Validation R² |
| --------------------------- | ------------: |
| Decision Tree               |      0.628514 |
| Baseline Random Forest      |      0.824597 |
| Baseline Extra Trees        |      0.800308 |
| Baseline Bagging            |      0.823523 |
| Tuned Random Forest         |      0.819362 |
| Tuned Extra Trees           |      0.804473 |
| Tuned Bagging               |      0.831700 |
| Selected Ensemble           |      0.835737 |
| Feature Engineered Ensemble |      0.830909 |

## Selected Model

VotingRegressor:

- Extra Trees Regressor: 50%
- Bagging Regressor: 50%

### Extra Trees Parameters

- n_estimators: 200
- max_depth: 24
- min_samples_split: 5
- min_samples_leaf: 2
- max_features: 0.9

### Bagging Parameters

- n_estimators: 300
- max_samples: 0.8
- max_features: 1.0
- Base estimator: DecisionTreeRegressor
- Base estimator max_depth: 24
- Base estimator min_samples_split: 5
- Base estimator min_samples_leaf: 1

## Evaluation Results

- OOF R²: 0.823519
- Validation R²: 0.835737
- RMSE: 16.397207
- MAE: 11.277033
- MAPE: 11.873678%
- Estimated regression leaderboard contribution: 41.7868/50

## Feature Engineering

Eleven additional features were evaluated. The engineered ensemble achieved validation R² of 0.830909, below the original ensemble. Therefore, the original 15 features were retained.

## Reproduction Commands

```bash
python train_m4.py
python tune_m4.py
python ensemble_m4.py
python experiment_m4_features.py
python importance_m4.py
python finalize_m4.py
```

## Final Deliverables

- artifacts/m4_final_model.joblib
- submissions/m4_regression_predictions.csv
- reports/m4_baseline_results.csv
- reports/m4_tuning_results.csv
- reports/m4_ensemble_results.csv
- reports/m4_ensemble_validation_predictions.csv
- reports/m4_feature_results.csv
- reports/m4_feature_importance.csv
- reports/m4_feature_importance.png

## Limitations

The reported metrics are based on local validation and cross-validation. Test-set performance is unknown. Repeated experimentation and prior hyperparameter selection may introduce optimistic evaluation estimates.

## Development Branch

m4-trees-bagging

Final integration is handled by the team leader through a Pull Request.
