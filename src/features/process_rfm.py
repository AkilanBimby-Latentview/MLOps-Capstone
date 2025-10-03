# src/features/process_rfm.py
import pandas as pd
import numpy as np
import os, sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logger import setup_logger
logger = setup_logger(__name__)

INPUT_PATH = "data/processed/customer_shopping_data_cleaned.csv"
OUTPUT_PATH = "data/processed/rfm_features.csv"

def create_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Creating RFM features.")
    # reference date 'now' = last invoice + 1 day
    NOW = df['invoice_date'].max() + pd.Timedelta(days=1)

    rfm_df = df.groupby('customer_id').agg(
        Recency=('invoice_date', lambda x: (NOW - x.max()).days),
        Frequency=('invoice_no', 'count'),
        Monetary=('total_sales', 'sum')
    ).reset_index()

    # quantiles for scoring
    quantiles = rfm_df[['Recency', 'Frequency', 'Monetary']].quantile([0.25, 0.5, 0.75]).to_dict()

    def r_score(x, q):
        if x <= q[0.25]:
            return 4
        elif x <= q[0.50]:
            return 3
        elif x <= q[0.75]:
            return 2
        else:
            return 1

    def fm_score(x, q):
        if x <= q[0.25]:
            return 1
        elif x <= q[0.50]:
            return 2
        elif x <= q[0.75]:
            return 3
        else:
            return 4

    rfm_df['R_Score'] = rfm_df['Recency'].apply(lambda x: r_score(x, quantiles['Recency']))
    rfm_df['F_Score'] = rfm_df['Frequency'].apply(lambda x: fm_score(x, quantiles['Frequency']))
    rfm_df['M_Score'] = rfm_df['Monetary'].apply(lambda x: fm_score(x, quantiles['Monetary']))

    rfm_df['RFM_Segment'] = rfm_df['R_Score'].astype(str) + rfm_df['F_Score'].astype(str) + rfm_df['M_Score'].astype(str)

    # target: high value if >=3 on at least two metrics
    rfm_df['is_high_value'] = np.where(
        ((rfm_df['R_Score'] >= 3) & (rfm_df['F_Score'] >= 3)) |
        ((rfm_df['R_Score'] >= 3) & (rfm_df['M_Score'] >= 3)) |
        ((rfm_df['F_Score'] >= 3) & (rfm_df['M_Score'] >= 3)),
        1, 0
    )

    logger.info(f"RFM created. High-value count: {rfm_df['is_high_value'].sum()}")
    return rfm_df

if __name__ == "__main__":
    if not os.path.exists(INPUT_PATH):
        logger.error(f"Input file not found at {INPUT_PATH}. Run ingest first.")
        sys.exit(1)
    df = pd.read_csv(INPUT_PATH)
    df['invoice_date'] = pd.to_datetime(df['invoice_date'])
    rfm = create_rfm_features(df)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    rfm.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Saved RFM to {OUTPUT_PATH}")
