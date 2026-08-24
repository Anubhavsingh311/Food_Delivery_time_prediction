# Food Delivery Time Prediction
 
A full-stack machine learning application that predicts food delivery time in minutes based on order context, delivery conditions, and real-time logistics inputs.
 
**Live Demo:** [anubhavsingh311.github.io/Food_Delivery_time_prediction](https://anubhavsingh311.github.io/Food_Delivery_time_prediction/)

**API Base URL:** `https://food-delivery-time-api.onrender.com`
 
---
 
## Overview
 
The model takes inputs like delivery person attributes, restaurant and delivery coordinates, weather, traffic, and order timing, then returns an estimated delivery time. The backend computes haversine distance and pickup delay from raw coordinates and timestamps before passing engineered features to the model, so the frontend only needs to collect what the user actually knows.
 
## Architecture
 
```
frontend/          → Static HTML/CSS/JS — deployed via GitHub Pages
backend/
├── main.py        → FastAPI app with /predict endpoint
├── model_utils.py → Feature engineering + prediction logic
└── model/
    ├── best_lgbm.pkl      → Trained LightGBM model
    └── preprocessor.pkl   → Fitted scikit-learn preprocessor
notebook/          → EDA, feature engineering, and model training (Kaggle)
.github/workflows/ → CI/CD pipeline for GitHub Pages deployment
```

## Model
 
Four regressors were benchmarked: Linear Regression, Decision Tree, XGBoost, and LightGBM. Tuned LightGBM was selected as the final model based on evaluation metrics (MAE, RMSE, R²).
 
Hyperparameters were found via `RandomizedSearchCV` and the best configuration was trained directly:
 
```python
LGBMRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=10,
    num_leaves=50,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=1.0,
    reg_alpha=1,
    reg_lambda=0.01,
    random_state=42
)
```
 
### Feature Engineering
 
Raw inputs are transformed before prediction:
 
| Engineered Feature | Source |
|---|---|
| `distance_km` | Haversine distance from restaurant to delivery coordinates |
| `Pickup_Delay_Min` | Minutes between order time and pickup time (midnight-safe) |
| `Time_Period` | Morning / Afternoon / Evening / Night from order hour |
| `Pickup_Time_Period` | Same, from pickup hour |
| `Order_Day`, `Order_Month`, `Order_DayOfWeek` | Parsed from `order_date` |
| `Is_Weekend` | 1 if day-of-week is Saturday or Sunday |
 
## API
 
### `POST /predict`
 
**Request body:**
 
```json
{
  "age": 30,
  "rating": 4.5,
  "restaurant_lat": 12.9716,
  "restaurant_lon": 77.5946,
  "delivery_lat": 12.9352,
  "delivery_lon": 77.6245,
  "vehicle_condition": 2,
  "multiple_deliveries": 1,
  "order_date": "15-08-2024",
  "order_hour": 13,
  "order_minute": 30,
  "pickup_hour": 13,
  "pickup_minute": 45,
  "weather": "Sunny",
  "traffic": "Medium",
  "order_type": "Snack",
  "vehicle": "motorcycle",
  "festival": "No",
  "city": "Metropolitian"
}
```
 
**Response:**
 
```json
{
  "prediction": 28.47,
  "unit": "minutes"
}
```
 
### `GET /`
 
Health check — returns `{"message": "Food Delivery Time Prediction API is running"}`.
 
## Tech Stack
 
| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JS |
| Backend | FastAPI, Uvicorn, Python 3.12 |
| ML | LightGBM, scikit-learn 1.6.1, pandas, numpy, joblib |
| Hosting | GitHub Pages (frontend), Render (backend) |
| CI/CD | GitHub Actions |
 
## Local Setup
 
### Backend
 
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```
 
API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.
 
### Frontend
 
Point `script.js` to your local API:
 
```js
// Change this line in script.js
const response = await fetch("http://localhost:8000/predict", { ... });
```
 
Then open `frontend/index.html` in a browser directly, or serve it:
 
```bash
cd frontend
python -m http.server 3000
```
 
## Repository Structure
 
```
.
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── backend/
│   ├── main.py
│   ├── model_utils.py
│   ├── requirements.txt
│   ├── .python-version
│   └── model/
│       ├── best_lgbm.pkl
│       └── preprocessor.pkl
├── notebook/
│   ├── train.csv
│   └── food-delivery-time-prediction-model.ipynb
└── .github/
    └── workflows/
        └── deploy-pages.yml
```
 
## Deployment
 
The frontend deploys automatically to GitHub Pages on every push to `main` via the `deploy-pages.yml` workflow. The backend is hosted on Render and must be deployed separately.
 
If the backend is cold-started on Render's free tier, the first prediction request may take 30-60 seconds.
