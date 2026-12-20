# 🏠 NestWorth
### Pune Housing Price & Quick-Sale Prediction

NestWorth is a machine learning project that predicts residential property prices and estimates the probability of a property being sold within 30 days.

The project implements an end-to-end machine learning workflow covering exploratory data analysis, feature engineering, regression, classification, ensemble learning, neural networks, model evaluation and deployment through Streamlit.

---

## 1. Project Objectives

NestWorth addresses two prediction tasks:

- **Regression:** Estimate residential property prices in lakhs.
- **Classification:** Estimate the likelihood of a property being sold within 30 days.

The final models are integrated into an interactive Streamlit application.

## 2. Final Model Selection

After evaluating multiple machine learning approaches, the following models were selected during Milestone 7.

| Prediction Task | Selected Model | Evaluation Metric | Final Result |
|---|---|---|---:|
| Property Price | XGBoost Regressor | R² | 0.8791 |
| Property Price | XGBoost Regressor | RMSE | 14.0662 |
| Property Price | XGBoost Regressor | MAE | 9.9135 |
| Property Price | XGBoost Regressor | MAPE | 10.1757% |
| 30-Day Sale | XGBoost Classifier | ROC-AUC | 0.7513 |
| 30-Day Sale | XGBoost Classifier | Accuracy | 0.6725 |
| 30-Day Sale | XGBoost Classifier | Precision | 0.6267 |
| 30-Day Sale | XGBoost Classifier | Recall | 0.8329 |
| 30-Day Sale | XGBoost Classifier | F1 Score | 0.7152 |

These are final holdout test results.

### Classification Threshold

The classification threshold was selected using a separate validation dataset.

- Selected threshold: **0.38**
- Validation F1 Score: 0.7184
- Validation Precision: 0.6378
- Validation Recall: 0.8223
- Validation Accuracy: 0.6825

The final test metrics were calculated using the selected threshold without tuning it on the test set.

## 3. Model Comparison Across Milestones

The project evaluated multiple model families and progressively improved the prediction pipeline.

| Milestone | Model Family / Approach | Purpose |
|---|---|---|
| M1 | Exploratory Data Analysis | Understand data quality, distributions and relationships |
| M2 | Feature Engineering and Preprocessing | Build leakage-aware feature pipelines |
| M3 | Regression Models | Evaluate regression approaches for property price prediction |
| M4 | Decision Trees, Bagging and Random Forest | Evaluate tree-based and ensemble approaches |
| M5 | AdaBoost and XGBoost | Evaluate boosting approaches and tune model performance |
| M6 | Artificial Neural Network | Evaluate neural-network-based predictions |
| M7 | Model Evaluation and Selection | Compare candidates and select final models |

### Available Comparison Results

**M5 – Cross-validation**

| Model | Metric | Mean | Standard Deviation |
|---|---|---:|---:|
| Tuned XGBoost Regressor | R² | 0.8793 | 0.0068 |
| Tuned XGBoost Classifier | ROC-AUC | 0.7558 | 0.0199 |

**M6 – ANN holdout evaluation**

| Task | Metric | Result |
|---|---|---:|
| Regression | R² | 0.8294 |
| Regression | RMSE | 16.7106 |
| Regression | MAE | 11.4248 |
| Regression | MAPE | 12.5006% |
| Classification | ROC-AUC | 0.6993 |
| Classification | Accuracy | 0.6525 |
| Classification | F1 Score | 0.6371 |

**M7 – Final XGBoost holdout evaluation**

The selected XGBoost models achieved an R² of 0.8791 for regression and ROC-AUC of 0.7513 for classification.

*Note: M5 cross-validation metrics and M6/M7 holdout metrics use different evaluation procedures. They should not be interpreted as a direct like-for-like benchmark. Detailed M3 and M4 results are available in the corresponding experiment reports and artifacts.*

## 4. Dataset and Features

- Training records: 4,000
- Test records: 1,500
- Input features: 15
- Cross-validation: 5-fold
- Random state: 42

Dataset files may not be included in the public repository. Users must provide the required dataset files in the documented locations before running the application.

### Input Features

- Area in square feet
- Number of bedrooms (BHK)
- Bathrooms
- Floor and total building floors
- Property age
- Parking slots
- Distance to metro
- Nearby school rating
- Amenities score
- Listing month
- Locality
- Furnishing
- Property facing
- Builder grade

## 5. Application Features

The Streamlit application provides:

- Interactive property input form.
- Estimated residential property price.
- Estimated probability of sale within 30 days.
- Quick-sale classification using the saved threshold.
- Property information summary.
- Integrated predictions from both final models.

## 6. Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- TensorFlow
- Joblib
- Streamlit
- Matplotlib, Seaborn and Plotly

## 7. Project Structure

```text
NestWorth/
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
│   ├── m7_final_regression_model.joblib
│   └── m7_final_classification_model.joblib
│
├── data/
│   └── raw/
│
├── reports/
│   └── model_card.md
│
├── src/
│   ├── evaluation/
│   ├── experiments/
│   ├── features/
│   ├── models/
│   └── predict.py
│
├── tests/
├── requirements.txt
└── README.md
```

## 8. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/mann-kothari/NestWorth-ML-Hackathon.git
cd NestWorth-ML-Hackathon
```

### Create a virtual environment

```powershell
python -m venv .venv
```

### Activate the environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Launch the application

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal to access NestWorth.

## 9. NestWorth – Team Ownership

| Team Member | Role | Responsibility |
|---|---|---|
| Mann Kothari | Team Lead | Overall project coordination, technical direction and team integration |
| Sumit Borade | EDA | Exploratory Data Analysis and data quality assessment |
| Shravani Mhatre | Regression Family | Regression model development and evaluation |
| Anoop Mishra | Tree, Bagging & Boosting | Decision Trees, Bagging, Random Forest, AdaBoost and XGBoost |
| Nitin Jain | ANN / Deep Learning | Artificial Neural Network development and evaluation |
| Niket Anavkar | MLOps | Model integration, deployment workflow and operational support |



## 10. Model Documentation and Responsible Use

Refer to [`reports/model_card.md`](reports/model_card.md) for:

- Model selection and evaluation details.
- Intended use.
- Limitations and risks.
- Fairness considerations.
- Responsible-use recommendations.
- Deployment status.

Predictions are estimates for informational and decision-support purposes. They are not guaranteed property valuations or guarantees of an actual sale.

## 11. Repository

**GitHub:** https://github.com/mann-kothari/NestWorth-ML-Hackathon

**Final M7 checkpoint commit:** `2c33bae`

---

**NestWorth – Intelligent Property Price Estimation and Quick-Sale Prediction**
