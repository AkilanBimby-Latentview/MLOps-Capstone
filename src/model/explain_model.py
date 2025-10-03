# src/model/explain_model.py
import os, sys, joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logger import setup_logger
logger = setup_logger(__name__)

MODEL_PATH = "src/model/final_model.pkl"
RFM_PATH = "data/processed/rfm_features.csv"
OUTPUT_PLOT_PATH = "src/model/shap_summary_plot.png"

def generate_shap_explanations():
    logger.info("Running SHAP explainability.")
    if not (os.path.exists(MODEL_PATH) and os.path.exists(RFM_PATH)):
        logger.error("Model or RFM data missing. Run training & RFM processing first.")
        return

    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(RFM_PATH)
    FEATURES = ['R_Score', 'F_Score', 'M_Score']
    X = data[FEATURES].astype(float)

    # Use TreeExplainer for tree models or KernelExplainer for others. Logistic => KernelExplainer
    X_sample = X.sample(n=min(50, len(X)), random_state=42)
    predict_proba = lambda x: model.predict_proba(x)[:, 1]
    explainer = shap.KernelExplainer(predict_proba, X_sample.values, link="logit")
    shap_values = explainer.shap_values(X_sample.values, nsamples=100)

    plt.switch_backend('Agg')
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=FEATURES, show=False)
    plt.savefig(OUTPUT_PLOT_PATH)
    plt.close()
    logger.info(f"Saved SHAP plot to {OUTPUT_PLOT_PATH}")

if __name__ == "__main__":
    generate_shap_explanations()
