# ⚡ EV Charging Demand Predictor

An end-to-end Machine Learning application that predicts **Electric Vehicle (EV) Charging Demand** using a trained **XGBoost regression model**.

The project combines time-related, environmental, pricing, occupancy, and historical demand features to estimate future EV charging demand through an interactive **Streamlit web application**.

---

## 🚀 Live Project Overview

The application provides two prediction modes:

- **Demo Dataset** – Predict demand using pre-defined sample data.
- **Manual Input** – Enter custom input values and get a real-time prediction.

It also provides a **Smart Charging Recommendation** based on the predicted demand level.

---

## 🚀 Live Demo

👉 [EV Charging Demand Predictor · Streamlit](https://evision-sctuxv5qrg7bawo66k5w56.streamlit.app/)

## ✨ Features

### 🔹 Demand Prediction
- Predicts EV charging demand using XGBoost.
- Supports numerical and categorical/time-based features.
- Uses the same feature order expected by the trained model.

### 🔹 Demo Prediction
Users can select predefined samples and view:

- Actual Demand
- Predicted Demand
- Absolute Error

### 🔹 Manual Prediction
Users can enter custom values for:

- Hour
- Day of Week
- Month
- Day
- TAZID
- Occupancy
- Electricity Price
- Service Price
- Demand Lag 1
- Demand Lag 24
- Temperature
- Sea Level Pressure
- Humidity
- Rainfall
- Dew Point

### 🔹 Smart Charging Recommendation

The application categorizes predicted demand into three levels:

| Predicted Demand | Category | Recommendation |
|---|---|---|
| `< 300` | LOW DEMAND | Good time to charge EVs |
| `300 – 699` | MODERATE DEMAND | Prefer staggered charging |
| `>= 700` | HIGH DEMAND | Delay non-critical charging |

---

## 🧠 Machine Learning

### Algorithm

**XGBoost Regressor**

XGBoost was selected because it works well with:

- Non-linear relationships
- Tabular datasets
- Feature interactions
- Numerical and categorical/time-related features
- Regression problems

The trained model is saved and loaded during application startup for prediction.

---

## 📊 Input Features

The model uses the following features:

```text
hour
day_of_week
month
day
TAZID
occupancy
duration
electricity_price
service_price
demand_lag_1
demand_lag_24
temperature
sea_level_pressure
humidity
rainfall
dew_point

🛠️ Tech Stack

Programming Language
Python
Machine Learning
XGBoost
Scikit-learn
Pandas
NumPy
Web Application
Streamlit
Model Persistence
Joblib
Development
Jupyter Notebook
VS Code
Git & GitHub


🔮 Prediction Workflow

The prediction pipeline follows these steps:

User Input
    ↓
Input Validation
    ↓
Feature Selection
    ↓
Feature Ordering
    ↓
XGBoost Model
    ↓
Predicted Charging Demand
    ↓
Demand Classification
    ↓
Smart Charging Recommendation


🏗️ Project Architecture
                    ┌─────────────────────┐
                    │    User Input       │
                    └──────────┬──────────┘
                               │
                  ┌────────────▼────────────┐
                  │    Streamlit App        │
                  │       (app.py)          │
                  └────────────┬────────────┘
                               │
                       Input Validation
                               │
                  ┌────────────▼────────────┐
                  │   Feature Preparation   │
                  │  Correct Feature Order  │
                  └────────────┬────────────┘
                               │
                  ┌────────────▼────────────┐
                  │   Trained XGBoost Model │
                  │      (.pkl file)        │
                  └────────────┬────────────┘
                               │
                       Demand Prediction
                               │
             ┌─────────────────┴─────────────────┐
             │                                   │
    ┌────────▼────────┐                ┌─────────▼────────┐
    │ Predicted Demand│                │ Charging Advice  │
    └─────────────────┘                └──────────────────┘
📁 Project Structure
EVision/
│
├── app.py
│
├── Model/
│   └── xgboost_ev_demand.pkl
│
├── Data/
│   └── demo_dataset.csv
│
├── notebooks/
│   └── model_training.ipynb
│
├── requirements.txt
│
├── README.md
│
└── .gitignore



🖥️ Application Interface

The Streamlit interface contains:

EV Charging Demand Predictor
│
├── Demo Dataset
│   ├── Select Sample
│   ├── Predict Demand
│   ├── Actual Demand
│   ├── Predicted Demand
│   └── Absolute Error
│
├── Manual Input
│   ├── Feature Inputs
│   ├── Predict Charging Demand
│   └── Prediction Result
│
└── Smart Charging Recommendation

🎯 Use Cases

This project can be used for:

EV charging station demand forecasting
Charging infrastructure planning
Peak-demand management
Smart charging scheduling
EV energy management
Charging congestion reduction



🚧 Future Improvements

Potential improvements include:

Real-time EV charging station data
Weather API integration
Real-time electricity pricing
Interactive demand forecasting graphs
Historical demand visualization
Peak-demand alerts
Database integration
REST API using FastAPI
Cloud deployment
Advanced charging schedule optimization


👨‍💻 Author

Shivendra Pratap Singh

Machine Learning • XGBoost • Time-Series Forecasting