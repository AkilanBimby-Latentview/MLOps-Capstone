# celery_app/tasks.py
from celery import Celery
import mlflow
import joblib
import os

app = Celery('ml_tasks', broker='redis://localhost:6379/0', backend='redis://localhost:6379/0')

@app.task
def train_model_task():
    # This task just triggers the training module
    # It is lightweight, delegates to train_model module (which handles mlflow)
    os.system('python3 -m src.model.train_model')
    return "training_started"

@app.task
def batch_predict_task(data):
    # Load model and run batch prediction
    MODEL_PATH = "src/model/final_model.pkl"
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not found"}
    model = joblib.load(MODEL_PATH)
    preds = model.predict_proba(data)[:, 1].tolist() if hasattr(model, "predict_proba") else model.predict(data).tolist()
    return preds
