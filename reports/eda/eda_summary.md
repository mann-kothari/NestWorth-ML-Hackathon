# NestWorth — Exploratory Data Analysis Report

**Author:** Sumit Borade  
**Role:** EDA Analyst

## 1. Dataset Overview

- Total records: 4,000
- Total columns: 18
- Numerical columns: 14
- Categorical columns: 4
- Potential regression target: price_lakh
- Potential classification target: sold_30d

## 2. Data Quality

- No duplicate records or duplicate IDs were identified.
- School rating contains missing values requiring treatment.
- Extreme values were identified in property area, price, age and metro distance.
- Original data has been preserved without modification.

## 3. Univariate Analysis

- Property prices exhibit a right-skewed distribution.
- The classification target is approximately balanced.
- Class balancing is not initially required based on target proportions.

## 4. Bivariate Analysis

- BHK, property area and bathrooms show notable positive relationships with property price.
- Locality is associated with differences in property prices and sale rates.
- Amenities should be evaluated as a classification feature.

## 5. Multivariate Analysis

The following feature interactions were investigated:

- Property area, BHK and price.
- Locality, BHK and price.
- Locality, furnishing and sale probability.
- Metro distance, amenities and sale status.

## 6. Feature Engineering Recommendations

- Log-transformed property area.
- Area per BHK.
- Relative floor position.
- Bathrooms per BHK.
- Metro accessibility.
- Missing school rating indicator.
- Cyclical listing month encoding.

All engineered features should be evaluated through cross-validation.

## 7. Target Leakage Prevention

- Exclude identifiers from model inputs.
- Exclude sale outcomes from listing-time price prediction.
- Use actual property price for classification only if available at inference time.
- Fit preprocessing transformations on training data only.
- Calculate target-derived encodings within training folds.

## 8. Conclusion

The EDA identifies data quality concerns, potential predictive features and feature engineering opportunities. The findings support the development of regression and classification models.

Final preprocessing decisions should be validated against the official problem statement, test dataset and model validation performance.