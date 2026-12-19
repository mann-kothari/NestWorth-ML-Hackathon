# NestWorth ML Hackathon — M3 Regression

## 1. Objective

Develop, optimize and evaluate regression models for predicting residential property prices (`price_lakh`), using the common NestWorth evaluation framework.

## 2. Dataset

| Attribute | Value |
|---|---|
| Training samples | 4,000 |
| Test samples | 1,500 |
| Original input features | 15 |
| Regression target | price_lakh |
| Cross-validation | 5-fold KFold |
| Random state | 42 |
| Primary evaluation metric | R² |

The property identifier and both target columns were excluded from the model inputs.

## 3. Models Evaluated

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet
- Huber Regressor
- Bayesian Ridge
- Weighted Voting Regression Ensembles

## 4. Preprocessing

Numerical features:
- Median imputation
- StandardScaler

Categorical features:
- Most frequent imputation
- OneHotEncoder with unknown category handling

Preprocessing was performed within cross-validation pipelines to prevent validation-fold information from entering fitted preprocessing parameters.

## 5. Feature Engineering

### Version 1

Expanded the original 15 features to 33 features.

Engineered features included:
- Logarithmic and squared area
- Area per bedroom and bathroom
- Relative floor position
- Ground and top floor indicators
- Property age transformations
- Metro proximity transformations
- Area and amenity interactions
- Area and school rating interactions
- Area and age interactions
- Cyclical listing month encoding

### Version 2

Expanded the feature set to 73 features before categorical encoding on the full training dataset.

Additional features included:
- Area × Locality
- Area × Builder Grade
- Area × Furnishing
- Area × Facing
- Age × Locality
- Area × Metro Proximity
- Area × Relative Floor
- Area × Parking
- Area × Bathrooms
- Area × BHK

Categorical interaction definitions were learned separately within each training fold.

## 6. Experimental Performance

| Experiment | Best Model | Mean CV R² |
|---|---|---:|
| Baseline | Ridge | 0.769834 |
| V1 Feature Engineering | Huber Regressor | 0.848068 |
| V1 Hyperparameter Tuning | Lasso | 0.867561 |
| Ensemble Experiments | Lasso + Huber | 0.867374 |
| V2 Optimization | Ridge | 0.872048 |

Hyperparameter optimization evaluated 103 V1 configurations and 61 V2 configurations, corresponding to 820 cross-validation fits in total.

Six weighted regression ensembles were also evaluated. None outperformed the best V1 individual model.

## 7. Final Selected Model

**Ridge Regression with V2 Feature Engineering**

- Alpha: 100.0
- Original input features: 15
- Engineered feature count: 73 before categorical encoding on full training data
- Training samples: 4,000

### Final Evaluation Metrics

| Metric | Value |
|---|---:|
| Mean 5-fold CV R² | 0.872048 |
| Overall OOF R² | 0.872107 |
| CV R² Standard Deviation | 0.012942 |
| Mean CV RMSE | 14.692223 |
| Overall OOF RMSE | 14.732122 |
| MAE | 10.306328 |
| MAPE | 10.916366% |
| Mean Training R² | 0.894013 |
| Generalization Gap | 0.021965 |

### Improvement Over Baseline

- Absolute R² improvement: +0.102214
- R² improvement: 10.22 percentage points
- Mean CV RMSE reduction: approximately 25.49%
- MAE reduction: approximately 26.51%

## 8. Fold-wise Evaluation

| Fold | R² | RMSE |
|---|---:|---:|
| 1 | 0.853393 | 15.4909 |
| 2 | 0.891490 | 13.0186 |
| 3 | 0.864439 | 14.3674 |
| 4 | 0.879353 | 14.3960 |
| 5 | 0.871566 | 16.1881 |

## 9. Feature Importance

Cross-validated permutation importance identified the following leading predictors:

| Feature | Mean R² Decrease |
|---|---:|
| area_sqft | 1.110663 |
| locality | 0.420352 |
| floor | 0.130650 |
| amenities_score | 0.130516 |
| builder_grade | 0.061563 |

Property size and locality were the dominant predictors.

Permutation importance values represent changes in validation R², not percentage contributions or causal effects.

### Permutation Importance

![Permutation Importance](m3_permutation_importance.png)

### Ridge Coefficient Magnitudes

![Coefficient Importance](m3_coefficient_importance.png)

### Actual vs Predicted Prices

![Actual vs Predicted](m3_actual_vs_predicted.png)

### Residual Distribution

![Residual Distribution](m3_residual_distribution.png)

## 10. Residual Analysis

- Mean residual: -0.074861 lakh
- Median residual: -1.034339 lakh
- Residual standard deviation: 14.733773 lakh
- Minimum residual: -170.618986 lakh
- Maximum residual: 107.531405 lakh

The model exhibits little aggregate signed prediction bias on the development data, although substantial errors remain for some individual properties.

## 11. Test Predictions

| Statistic | Value |
|---|---:|
| Predictions generated | 1,500 |
| Mean predicted price | 96.871949 lakh |
| Median predicted price | 93.561609 lakh |
| Minimum predicted price | 15.097095 lakh |
| Maximum predicted price | 266.274936 lakh |
| Negative or zero predictions | 0 |

All generated predictions were finite. Model serialization and reload verification passed.

## 12. Source Files

| File | Purpose |
|---|---|
| src/models/regression.py | Regression model registry and evaluation |
| src/features/m3_preprocessing.py | Dataset loading and preprocessing |
| src/features/m3_features.py | V1 feature engineering |
| src/features/m3_features_v2.py | V2 feature engineering |
| train_m3.py | Baseline training |
| experiment_m3_features.py | V1 feature experiments |
| tune_m3.py | V1 hyperparameter optimization |
| ensemble_m3.py | Weighted ensemble experiments |
| experiment_m3_v2.py | V2 feature optimization |
| finalize_m3.py | Final model training and predictions |
| importance_m3.py | Model interpretation |

## 13. Generated Deliverables

- artifacts/m3_ridge_v2.joblib
- reports/m3_oof_predictions.csv
- reports/m3_final_fold_results.csv
- reports/m3_final_metadata.json
- submissions/m3_regression_predictions.csv
- reports/m3_coefficient_importance.csv
- reports/m3_permutation_importance.csv

Generated CSV files and serialized models are local artifacts subject to the repository's gitignore policy.

## 14. Reproduction Instructions

Run the following commands from the repository root with the project environment activated and the required datasets available:

```bash
python train_m3.py
python experiment_m3_features.py
python tune_m3.py
python ensemble_m3.py
python experiment_m3_v2.py
python finalize_m3.py
python importance_m3.py
```

To regenerate only the frozen final model and interpretation outputs:

```bash
python finalize_m3.py
python importance_m3.py
```

## 15. Limitations

- Reported CV and OOF metrics are development estimates after model selection.
- Repeated hyperparameter optimization on the same folds may introduce selection optimism.
- Independent test-set accuracy has not been established.
- One V2 Lasso candidate produced a convergence warning. Ridge was selected as the final model.
- Correlated features can influence coefficient and permutation importance rankings.
- Numeric features and categorical indicators have different scaling, limiting direct coefficient comparisons.
- Some individual properties have substantial prediction errors.
- Regression-only predictions require integration with the classification component for the final hackathon submission.

## 16. Conclusion

Ridge Regression with advanced categorical and numerical interaction features achieved the strongest observed regression development performance, with a mean cross-validation R² of 0.872048.

The final model is reproducible, serialized and ready for team-level blending using aligned OOF and test predictions.