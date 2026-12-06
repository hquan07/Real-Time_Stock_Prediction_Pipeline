"""P2 EOD research ingestion and manual historical backfill."""

from datetime import date, datetime, timedelta, timezone

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import PythonOperator

from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.publish_yfinance import publish_session
from stock_pipeline.orchestration.eod import (
    approved_symbols, require_completed_session, session_from_interval_end,
    wait_for_materialization, wait_for_quality,
)


def select_session(*, manual: bool, **context) -> dict:
    if manual:
        configured = (context["dag_run"].conf or {}).get("session_date")
        if not configured:
            raise ValueError("Manual backfill requires dag_run.conf.session_date")
        session = date.fromisoformat(configured)
    else:
        session = session_from_interval_end(context["data_interval_end"])
    try:
        require_completed_session(session)
    except ValueError as error:
        if "not an XNYS trading session" in str(error) and not manual:
            raise AirflowSkipException(str(error)) from error
        raise
    return {
        "session_date": session.isoformat(),
        "logical_date": context["logical_date"].isoformat(),
        "airflow_run_id": context["run_id"],
        "data_cutoff": (context["data_interval_end"] if not manual
                        else datetime.now(timezone.utc)).isoformat(),
    }


def publish_eod(**context) -> dict:
    metadata = context["ti"].xcom_pull(task_ids="select_session")
    session = date.fromisoformat(metadata["session_date"])
    tickers = get_ticker_list()
    if approved_symbols(session, tickers) == set(tickers):
        return {**metadata, "provider_run_id": None, "published": 0,
                "state": "already_approved"}
    provider_run_id, published = publish_session(tickers, session)
    return {**metadata, "provider_run_id": provider_run_id,
            "published": published, "state": "published"}


def check_quality(**context) -> dict:
    metadata = context["ti"].xcom_pull(task_ids="publish_eod")
    session = date.fromisoformat(metadata["session_date"])
    tickers = get_ticker_list()
    if metadata["provider_run_id"]:
        wait_for_quality(metadata["provider_run_id"], metadata["published"])
    if approved_symbols(session, tickers) != set(tickers):
        raise RuntimeError(f"Gold is incomplete for {session}")
    return metadata


def check_materialization(**context) -> dict:
    metadata = context["ti"].xcom_pull(task_ids="check_quality")
    wait_for_materialization(date.fromisoformat(metadata["session_date"]),
                             get_ticker_list())
    return metadata


def make_dag(dag_id: str, *, manual: bool) -> DAG:
    with DAG(
        dag_id,
        description="Quality-gated YFinance EOD research, no signal publication",
        schedule=None if manual else "0 1 * * 2-6",
        start_date=pendulum.datetime(2026, 11, 27, tz="UTC"),
        catchup=False,
        max_active_runs=1,
        is_paused_upon_creation=True,
        default_args={
            "owner": "data-engineering", "retries": 1,
            "retry_delay": timedelta(minutes=5),
            "execution_timeout": timedelta(minutes=20),
        },
        tags=["eod", "research", "p2"],
    ) as dag:
        select = PythonOperator(
            task_id="select_session", python_callable=select_session,
            op_kwargs={"manual": manual},
        )
        publish = PythonOperator(task_id="publish_eod", python_callable=publish_eod)
        quality = PythonOperator(task_id="check_quality", python_callable=check_quality)
        materialized = PythonOperator(
            task_id="check_materialization", python_callable=check_materialization,
        )
        select >> publish >> quality >> materialized
    return dag


eod_research_ingestion = make_dag("eod_research_ingestion", manual=False)
eod_research_backfill = make_dag("eod_research_backfill", manual=True)
