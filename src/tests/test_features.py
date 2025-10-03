# src/tests/test_features.py
import pytest
import pandas as pd
import os, sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.features.process_rfm import create_rfm_features

@pytest.fixture
def mock_transactions():
    data = {
        'customer_id': ['C1', 'C1', 'C2', 'C3', 'C3'],
        'invoice_date': pd.to_datetime(['2023-01-01', '2023-01-05', '2023-01-10', '2023-01-01', '2023-01-03']),
        'total_sales': [100.0, 50.0, 300.0, 10.0, 5.0],
        'invoice_no': ['I1', 'I2', 'I3', 'I4', 'I5']
    }
    df = pd.DataFrame(data)
    return df

def test_rfm_columns_exist(mock_transactions):
    rfm_df = create_rfm_features(mock_transactions)
    expected_cols = ['Recency', 'Frequency', 'Monetary', 'RFM_Segment', 'is_high_value']
    for col in expected_cols:
        assert col in rfm_df.columns

def test_recency_calculation_is_correct(mock_transactions):
    rfm_df = create_rfm_features(mock_transactions)
    c2_recency = rfm_df[rfm_df['customer_id'] == 'C2']['Recency'].iloc[0]
    c1_recency = rfm_df[rfm_df['customer_id'] == 'C1']['Recency'].iloc[0]
    # For the fixture NOW = max(invoice_date) + 1 => 2023-01-11
    assert c2_recency == 1
    assert c1_recency == 6

def test_target_variable_is_binary(mock_transactions):
    rfm_df = create_rfm_features(mock_transactions)
    assert rfm_df['is_high_value'].isin([0,1]).all()
