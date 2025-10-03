# api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import pandas as pd
import numpy as np
import os, sys, joblib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logger import setup_logger
logger = setup_logger("fastapi_app")

MODEL_PATH = "src/model/final_model.pkl"
RFM_DATA_PATH = "data/processed/rfm_features.csv"
RAW_DATA_PATH = "data/raw/customer_shopping_data.csv"

class PredictionInput(BaseModel):
    R_Score: int
    F_Score: int
    M_Score: int

app = FastAPI(title="Retail Customer High-Value Predictor", version="1.0")

# Load model & RFM on startup
model = None
rfm_df = None
STATIC_KPIS = {}

def calculate_kpis(raw_path: str) -> Dict[str, Any]:
    try:
        df = pd.read_csv(raw_path)
        df['invoice_date'] = pd.to_datetime(df['invoice_date'], errors='coerce')
        df.dropna(subset=['invoice_date'], inplace=True)
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(0).astype(int)
        df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0.0).astype(float)
        df['total_sales'] = df['quantity'] * df['price']
        df['profit'] = df['total_sales'] * 0.3
        df['month'] = df['invoice_date'].dt.month
        df['day_of_week'] = df['invoice_date'].dt.day_name()

        store_kpis = df.groupby('shopping_mall').agg(
            Total_Revenue=('total_sales', 'sum'),
            Total_Quantity=('quantity', 'sum')
        ).reset_index().sort_values(by='Total_Revenue', ascending=False)

        monthly_kpis = df.groupby('month').agg(Total_Revenue=('total_sales', 'sum')).reset_index()
        category_kpis = df.groupby('category').agg(Total_Profit=('profit', 'sum')).reset_index().sort_values(by='Total_Profit', ascending=False)
        payment_kpis = df.groupby('payment_method').agg(Count=('invoice_no', 'count'), Total_Revenue=('total_sales', 'sum')).reset_index().sort_values(by='Total_Revenue', ascending=False)

        return {
            "store_performance": store_kpis.to_dict('records'),
            "monthly_sales": monthly_kpis.to_dict('records'),
            "category_profit": category_kpis.to_dict('records'),
            "payment_method": payment_kpis.to_dict('records'),
        }
    except Exception as e:
        logger.error(f"KPI calc failed: {e}")
        return {}

# Startup load
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded.")
    else:
        logger.warning("Model file missing. /api/v1/predict will be unavailable until model is trained.")

    if os.path.exists(RFM_DATA_PATH):
        rfm_df = pd.read_csv(RFM_DATA_PATH).set_index('customer_id')
        logger.info("RFM loaded.")
    else:
        logger.warning("RFM file missing.")

    if os.path.exists(RAW_DATA_PATH):
        STATIC_KPIS = calculate_kpis(RAW_DATA_PATH)
    else:
        logger.warning("Raw data missing for static KPIs.")
except Exception as e:
    logger.error(f"Startup load error: {e}")

@app.get("/api/v1/insights/kpis", tags=["KPIs"])
def get_dashboard_kpis():
    if not STATIC_KPIS:
        raise HTTPException(status_code=503, detail="KPIs not available.")
    return STATIC_KPIS

@app.get("/api/v1/insights/rfm/{customer_id}", tags=["Insights"])
def get_rfm_segment(customer_id: str):
    if rfm_df is None or customer_id not in rfm_df.index:
        raise HTTPException(status_code=404, detail="Customer not found.")
    data = rfm_df.loc[customer_id]
    return {
        "customer_id": customer_id,
        "rfm_segment": data['RFM_Segment'],
        "monetary_value": float(data['Monetary']),
        "is_high_value_target": int(data['is_high_value'])
    }

@app.post("/api/v1/predict", tags=["Model"])
def predict_high_value(input_data: PredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    features = np.array([[input_data.R_Score, input_data.F_Score, input_data.M_Score]])
    prediction = int(model.predict(features)[0])
    proba = model.predict_proba(features)[0].tolist() if hasattr(model, "predict_proba") else None
    return {"prediction": prediction, "probability_high_value": proba[1] if proba else None}
