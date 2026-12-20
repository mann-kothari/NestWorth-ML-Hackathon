# NestWorth â€” M4: Trees and Bagging Regression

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

| Model                       | Validation RÂ² |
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

- OOF RÂ²: 0.823519
- Validation RÂ²: 0.835737
- RMSE: 16.397207
- MAE: 11.277033
- MAPE: 11.873678%
- Estimated regression leaderboard contribution: 41.7868/50

## Feature Engineering

Eleven additional features were evaluated. The engineered ensemble achieved validation RÂ² of 0.830909, below the original ensemble. Therefore, the original 15 features were retained.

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

## Checkpoint 4: Decision Trees, Bagging, Random Forest, OOB and Feature Importance

### 1. Depth-tuned Decision Trees

GridSearchCV was used to tune Decision Tree models separately for regression and classification.

| Task | Best max_depth | min_samples_leaf | min_samples_split | Best CV score |
|---|---:|---:|---:|---:|
| Regression | 12 | 10 | 2 | R²: 0.684493 |
| Classification | 5 | 2 | 2 | ROC-AUC: 0.647381 |

Tree visualisations are saved in:
- `reports/m4_decision_tree_regression.png`
- `reports/m4_decision_tree_classification.png`

The plotted trees show the top levels for readability.

### 2. Bagging and Random Forest — Regression

Five-fold cross-validation results from the regression experiments:

| Model | Mean CV R² |
|---|---:|
| Random Forest | 0.813311 |
| Bagging | 0.808196 |
| Decision Tree | Approximately 0.653924 |

Random Forest and Bagging both performed better than the standalone Decision Tree in these experiments.

### 3. Bagging and Random Forest — Classification

Five-fold cross-validation results:

| Model | Mean ROC-AUC | Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|
| Random Forest | 0.726099 | 0.663000 | 0.660275 | 0.652995 |
| Bagging | 0.714721 | 0.656000 | 0.645470 | 0.672753 |
| Decision Tree | 0.622152 | 0.609500 | 0.604718 | 0.606381 |

Random Forest achieved the highest ROC-AUC among these three models.

### 4. Out-of-Bag (OOB) Evaluation

OOB estimates were calculated for Bagging and Random Forest models.

**Regression**

| Model | OOB R² | OOB RMSE | OOB MAE |
|---|---:|---:|---:|
| Bagging | 0.828803 | 17.044693 | 12.087562 |
| Random Forest | 0.828009 | 17.084199 | 12.115146 |

**Classification**

| Model | OOB Accuracy | OOB ROC-AUC | OOB F1 |
|---|---:|---:|---:|
| Bagging | 0.658250 | 0.722307 | 0.661717 |
| Random Forest | 0.666000 | 0.725823 | 0.661601 |

**OOB evaluation note:** These OOB values are model-level estimates. The preprocessing pipeline was fitted before the bootstrap-based OOB evaluation, so preprocessing was not independently refitted within each bootstrap sample. Five-fold cross-validation remains the primary basis for model comparison.

### 5. Feature Importance Analysis

Permutation importance was calculated on held-out data for both tasks.

**Regression — leading features**

| Feature | Mean importance |
|---|---:|
| area_sqft | 1.091289 |
| locality | 0.289803 |
| amenities_score | 0.092769 |
| floor | 0.052323 |
| builder_grade | 0.025414 |

**Classification — leading features**

| Feature | Mean importance |
|---|---:|
| locality | 0.058451 |
| bhk | 0.035576 |
| age_years | 0.028238 |
| furnishing | 0.017731 |
| amenities_score | 0.017355 |

These values represent predictive importance in the evaluated models, not causal effects.

Feature-importance outputs:
- `reports/m4_regression_feature_importance.csv`
- `reports/m4_classification_feature_importance.csv`
- `reports/m4_regression_feature_importance.png`
- `reports/m4_classification_feature_importance.png`

### 6. Checkpoint 4 Deliverables

- Depth-tuned Decision Tree models for regression and classification.
- Decision Tree visualisations for both tasks.
- Bagging and Random Forest models for regression and classification.
- OOB evaluation for Bagging and Random Forest.
- Regression and classification permutation feature-importance analysis.

