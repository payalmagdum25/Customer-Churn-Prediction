
#### 1. **Install dependencies:** `python -m venv venv; .\venv\Scripts\python.exe -m pip install -r requirements.txt; npm --prefix frontend install`
#### 2. **Start backend:** `Set-Location backend; ..\venv\Scripts\python.exe -m uvicorn app.main:app --reload` — API documentation: http://127.0.0.1:8000/docs
#### 3. **Start frontend:** `npm --prefix frontend run dev` — Application: http://localhost:5173

# Customer Churn Prediction Service

A full-stack machine learning application that predicts the probability of a telecom customer churning (leaving the service). It helps retention teams identify high-risk customers so they can prioritize customer retention activities.

The application uses a Scikit-learn machine learning pipeline, FastAPI backend, SQLite database, and React frontend.

## Technology Stack

### Backend
- Python 3.11
- FastAPI
- Scikit-learn
- Pandas and NumPy
- SQLAlchemy
- SQLite
- Joblib
- Pydantic

### Frontend
- React
- Vite
- JavaScript
- HTML and CSS

## Project Structure

```text
Customer_Chrun_Prediction/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   │       ├── health.py
│   │   │       ├── predict.py
│   │   │       ├── train.py
│   │   │       ├── history.py
│   │   │       └── model_info.py
│   │   ├── core/
│   │   ├── database/
│   │   ├── ml/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   │
│   ├── artifacts/
│   │   ├── churn_model.joblib
│   │   ├── model_metadata.json
│   │   └── eda/
│   ├── data/
│   │   ├── churn_train.csv
│   │   └── churn_cleaned.csv
│   ├── scripts/
│   └── tests/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── CustomerForm.jsx
│   │   │   └── PredictionHistory.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── package-lock.json
│
├── requirements.txt
├── NOTES.md
├── README.md
└── .gitignore
```

## Machine Learning Approach

Two classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest

A stratified train-validation split with a fixed random seed (`random_state=42`) was used for model comparison.

**Selected model: Logistic Regression**

It was selected because it achieved better Precision@20%, which is important because the retention team can contact only approximately 20% of the riskiest customers.

### Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision@20% | 0.55 | 0.45 |
| Recall@20% | 0.4583 | 0.3750 |
| Average Precision | 0.5756 | 0.5116 |
| ROC-AUC | 0.8032 | 0.7522 |

### Preprocessing

- Missing numerical values are handled using median imputation.
- Missing categorical values are handled using a dedicated missing-value category.
- Numerical features are standardized.
- Categorical features are transformed using One-Hot Encoding.
- Unknown categorical values are handled using `handle_unknown="ignore"`.
- The preprocessing and model are packaged together in a Scikit-learn pipeline.

The model is saved as `backend/artifacts/churn_model.joblib`, with training information and validation metrics stored in `model_metadata.json`.

## Dataset

The provided dataset contains 404 customer records and 13 columns.

Data preparation included:
- Removing duplicate records.
- Handling missing values.
- Standardizing inconsistent target labels and categorical values.
- Handling invalid numerical values.
- Excluding customer identifiers and retention call outcomes from model training to avoid target leakage.

After cleaning, 400 unique customer records were retained.

## Backend API Endpoints

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API and model status |
| POST | `/predict` | Predicts customer churn probability |
| POST | `/train` | Retrains and reloads the model |
| GET | `/model/info` | Returns model details and validation metrics |
| GET | `/predictions?limit=10` | Retrieves recent prediction history |

### Prediction Response

The prediction endpoint returns:

```json
{
  "churn_probability": 0.85,
  "churn_prediction": "Yes",
  "model_version": "logistic-regression-version"
}
```

The probability is a model-generated estimate between 0 and 1.

Every successful prediction is stored in the SQLite database along with its input details, prediction result, and model version.

## Frontend Features

- Customer details input form.
- Churn probability display.
- Low, medium, and high risk classification.
- Recent prediction history table.
- Loading indicators.
- Error handling and API integration.

## Automated Testing

The backend includes automated tests for:

- API health check.
- Successful customer prediction.
- Invalid input validation.
- Prediction history.
- Model information.
- Customer input schema validation.

Run tests from the project root:

```powershell
Set-Location backend
..\venv\Scripts\python.exe -m pytest -v
```

**Current test result:** 10 passed.

## Configuration

Backend configuration is managed through environment variables.

The example configuration is available in `backend/.env.example`.

Create `backend/.env` using the example file when setting up the application. Do not commit `.env` or any files containing secrets.

## Future Improvements

- Evaluate additional machine learning algorithms.
- Improve model performance using a larger dataset.
- Add model monitoring and data drift detection.
- Add authentication and role-based access.
- Improve analytics and prediction visualizations.
- Deploy the application to a cloud platform.

