# dags/retail_pipeline.py
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator
from datetime import datetime, timedelta
import os

default_args = {
    'owner': 'mlops_team',
    'start_date': datetime(2025, 1, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5)
}

with DAG(
    dag_id='retail_insights_pipeline',
    default_args=default_args,
    schedule_interval='0 3 * * *',
    catchup=False,
    description='End-to-end retail insights pipeline'
) as dag:

    ingest_data = BashOperator(
        task_id='1_ingest_data',
        bash_command='python3 -m src.data.ingest'
    )

    # Place-holder: if you want to use Great Expectations, configure checkpoint separately
    validate_data = BashOperator(
        task_id='2_validate_schema_and_quality',
        bash_command='echo "Great Expectations step (configure checkpoint separately)"; exit 0'
    )

    process_features = BashOperator(
        task_id='3_process_rfm_features',
        bash_command='python3 -m src.features.process_rfm'
    )

    train_model = BashOperator(
        task_id='4_train_and_log_model',
        bash_command='python3 -m src.model.train_model'
    )

    def check_for_drift_fn(**context):
        # Replace with your drift detection logic or call script that uses Evidently.
        # For now, default to 'deploy_via_jenkins'
        return '6a_deploy_via_jenkins'

    drift_check = BranchPythonOperator(
        task_id='5_check_for_data_drift',
        python_callable=check_for_drift_fn,
        provide_context=True
    )

    deploy_via_jenkins = BashOperator(
        task_id='6a_deploy_via_jenkins',
        bash_command='echo "Trigger Jenkins here if configured."'
    )

    trigger_retraining = BashOperator(
        task_id='6b_trigger_retraining',
        bash_command='echo "Drift detected. Retain triggered." && exit 0'
    )

    ingest_data >> validate_data >> process_features >> train_model >> drift_check
    drift_check >> [deploy_via_jenkins, trigger_retraining]
    trigger_retraining >> train_model
