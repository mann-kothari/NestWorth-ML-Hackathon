
# NestWorth – Model Card

## 1. Project Overview

NestWorth is a machine learning-based real estate prediction system designed to:
- Estimate residential property market prices.
- Estimate the probability that a property will sell within 30 days.

The system provides predictions through a Streamlit application using the final models selected during Milestone 7 (M7).

## 2. Final Selected Models

| Prediction Task | Selected Model | Selection Basis |
|---|---|---|
| Property Price Prediction | XGBoost Regressor | Strong regression performance |
| 30-Day Sale Prediction | XGBoost Classifier | Strong classification performance |

Both final models use their saved preprocessing pipelines.

## 3. Dataset and Features

- Training dataset: 4,000 records
- Test dataset: 1,500 records
- Input features: 15
- Cross-validation: 5-fold
- Random state: 42

The input features include:
- Property area, BHK and bathrooms
- Floor and total floors
- Property age and parking availability
- Distance to metro
- School rating and amenities score
- Listing month
- Locality, furnishing, facing and builder grade

## 4. Regression Model Performance

**Selected model: XGBoost Regressor**

Final holdout test performance:

| Metric | Result |
|---|---:|
| R² Score | 0.8791 |
| RMSE | 14.0662 |
| MAE | 9.9135 |
| MAPE | 10.1757% |

The model explains approximately 87.91% of the variance in the test-set target.

M5 cross-validation reference:
- Mean R²: 0.8793
- Standard deviation: 0.0068

## 5. Classification Model Performance

**Selected model: XGBoost Classifier**

Final holdout test performance:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7513 |
| Accuracy | 0.6725 |
| Precision | 0.6267 |
| Recall | 0.8329 |
| F1 Score | 0.7152 |

The classification threshold was selected using the validation dataset rather than the final test dataset.

- Selected threshold: 0.38
- Validation F1: 0.7184
- Validation precision: 0.6378
- Validation recall: 0.8223
- Validation accuracy: 0.6825

The final test metrics were calculated using this selected threshold.

M5 cross-validation reference:
- Mean ROC-AUC: 0.7558
- Standard deviation: 0.0199

## 6. Model Usage

The Streamlit application accepts one property input containing all 15 features.

It produces:
1. Estimated market price.
2. Estimated probability of sale within 30 days.
3. Classification based on the saved threshold of 0.38.
4. A property summary.

The application loads the saved M7 model artifacts:
- `artifacts/m7_final_regression_model.joblib`
- `artifacts/m7_final_classification_model.joblib`

The saved preprocessing objects are applied before model inference.

## 7. Intended Use

NestWorth is intended for:
- Exploratory residential property valuation.
- Supporting property listing decisions.
- Understanding estimated sale likelihood.
- Demonstrating an end-to-end machine learning prediction workflow.

Predictions should be treated as decision-support estimates, not guaranteed outcomes or professional property valuations.

## 8. Limitations

- Model performance depends on the quality and representativeness of the training data.
- Market prices and buyer demand can change over time.
- Unobserved factors such as property condition, legal status, negotiation and local market conditions may affect actual outcomes.
- Predictions may be less reliable for locations or property types poorly represented in the training data.
- Classification probabilities should not automatically be interpreted as perfectly calibrated real-world probabilities.
- The 30-day sale prediction does not guarantee that a property will sell within that period.
- Model performance on future data may differ from the reported holdout results.

## 9. Fairness and Responsible Use

Potential fairness concerns include:
- Locality and location-related features may indirectly reflect socioeconomic differences.
- Predictions may be less reliable for underrepresented localities or property categories.
- Historical market data may contain existing pricing or representation biases.

Recommended safeguards:
- Evaluate model errors across localities and property categories.
- Monitor prediction quality as new market data becomes available.
- Avoid using predictions as the sole basis for lending, housing access or other high-impact decisions.
- Communicate uncertainty and limitations to users.
- Review data quality and representation before future retraining.

**Fairness audit status:** A comprehensive subgroup fairness audit has not yet been established. The concerns above are identified risks, not claims that fairness has been demonstrated.

## 10. Deployment Status

- Final M7 regression model saved.
- Final M7 classification model saved.
- Model loader updated to use M7 artifacts.
- Prediction module integrated with both models.
- Streamlit application successfully tested.
- Both predictions displayed from a single property input.

## 11. Conclusion

The final NestWorth system integrates the selected M7 XGBoost regression and classification models into a working Streamlit prediction application.

The models provide property price estimates and 30-day sale likelihood estimates, supported by holdout evaluation and documented limitations.
