# Customer Churn Prediction – Project Notes

## 1. Data Findings
- Original dataset contained 404 records and 13 columns.
- Identified 4 duplicate records and removed them, leaving 400 unique customer records.
- Handled missing values in internet service, monthly charges, and total charges.
- Corrected inconsistent churn labels and standardized contract categories.
- Invalid values in tenure and support calls were treated as missing.
- Excluded customer ID and retention call outcome from model features. Retention call outcome was excluded to avoid target leakage.

## 2. Model Decisions
- Compared Logistic Regression and Random Forest using a stratified train-validation split with random_state=42.
- Selected Logistic Regression based on its better Precision@20%.
- Used a preprocessing pipeline with median imputation and standard scaling for numerical features, and missing-value imputation and one-hot encoding for categorical features.
- Packaged preprocessing and the trained model together.

## 3. Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision@20% | 0.55 | 0.45 |
| Recall@20% | 0.4583 | 0.3750 |
| Average Precision | 0.5756 | 0.5116 |
| ROC-AUC | 0.8032 | 0.7522 |

Precision@20% was the primary selection metric because the objective is to identify high-risk customers within the top 20% of customers.

## 4. Implementation
- Developed REST APIs using FastAPI.
- Implemented health, prediction, training, model information, and prediction history endpoints.
- Stored prediction inputs and outputs in SQLite.
- Developed a React frontend using Vite.
- Added input validation, error handling, CORS configuration, and basic logging.
- Added automated tests for API functionality and input validation.

## 5. Assumptions and Limitations
- Missing numerical values are imputed using the median.
- Missing categorical values are represented using a Missing category.
- Unknown categorical values are handled through OneHotEncoder with handle_unknown="ignore".
- Model predictions are estimates based on the available dataset and are not guarantees of customer churn.
- The dataset is relatively small, so performance should be validated using more customer data before production deployment.

## 6. Future Improvements
- Evaluate additional models and tune hyperparameters.
- Validate model performance on a larger, independent dataset.
- Add model monitoring and prediction drift detection.
- Improve frontend reporting and visualization.
- Add authentication and role-based access control.
