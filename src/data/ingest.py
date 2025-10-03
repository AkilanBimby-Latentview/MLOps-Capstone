# src/data/ingest.py
import sys
import os
import pandas as pd

# Make project root importable when running as module
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logger import setup_logger
logger = setup_logger(__name__)

RAW_PATH = "data/raw/customer_shopping_data.csv"
CLEAN_PATH = "data/processed/customer_shopping_data_cleaned1.csv"

def process_raw_data(file_path: str, output_path: str) -> str:
    logger.info(f"Starting ingestion/cleaning for {file_path}")
    df = pd.read_csv(file_path)

    # -- DATE normalization --
    # Accept dd/mm/YYYY or mm/dd/YYYY, attempt both formats
    df['invoice_date'] = pd.to_datetime(df['invoice_date'], format='%d/%m/%Y', errors='coerce')
    mask = df['invoice_date'].isna()
    if mask.any():
        df.loc[mask, 'invoice_date'] = pd.to_datetime(df.loc[mask, 'invoice_date'], format='%m/%d/%Y', errors='coerce')
    df.dropna(subset=['invoice_date'], inplace=True)

    # basic clean and types
    df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(0).astype(int)
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0.0).astype(float)
    df['total_sales'] = df['quantity'] * df['price']

    # assumed margin - keep configurable later
    df['profit'] = df['total_sales'] * 0.3

    df['month'] = df['invoice_date'].dt.month
    df['day_of_week'] = df['invoice_date'].dt.day_name()

    df['total_sales'] = (df['quantity'] * df['price']).round(2)
    df['profit'] = (df['total_sales'] * 0.3).round(2)

    # -- Payment method cleaning --
    df['payment_method'] = df['payment_method'].fillna('Unknown')

    # -- Store info --
    df['store'] = df['shopping_mall']

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, float_format='%.2f')
    logger.info(f"Saved cleaned data to {output_path}. Shape: {df.shape}")
    return output_path

if __name__ == "__main__":
    if not os.path.exists(RAW_PATH):
        logger.error(f"Raw file not found at {RAW_PATH}. Place CSV in data/raw/")
        sys.exit(1)
    process_raw_data(RAW_PATH, CLEAN_PATH)
