"""
Stock Prediction Pipeline DAG
Fetches stock data and processes it for prediction
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator

# Default arguments
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Define DAG
with DAG(
    'stock_prediction_pipeline',
    default_args=default_args,
    description='Legacy manual research pipeline; P2 will replace its schedule',
    schedule=None,
    is_paused_upon_creation=True,
    catchup=False,
    max_active_runs=1,
    tags=['stock', 'prediction', 'legacy-manual'],
) as dag:

    start = EmptyOperator(task_id='start')

    ingest_task = BashOperator(
        task_id='run_data_ingestion',
        bash_command='python -m stock_pipeline.ingestion.main',
    )

    train_task = BashOperator(
        task_id='train_rf_model',
        bash_command='python /opt/airflow/scripts/run_train.py --model random_forest --days 90',
    )

    publish_model_task = BashOperator(
        task_id='publish_validated_model_to_cloudvault',
        bash_command=(
            'python /opt/airflow/scripts/publish_model.py '
            '--logical-date "{{ ds }}" '
            '--source-run-id "{{ run_id }}" '
            '--training-window-days 90'
        ),
    )

    end = EmptyOperator(task_id='end')

    # Task dependencies
    start >> ingest_task >> train_task >> publish_model_task >> end
