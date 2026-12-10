"""Guarded private-dashboard integration drill on a disposable p5_test database."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import asyncpg
import psycopg2
from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session


def main():
    settings = DatabaseSettings.from_env()
    if settings.database != "p5_test":
        raise RuntimeError("P5 drill is restricted to the disposable p5_test database")
    tokens = json.loads(Path(os.environ["P5_TEST_TOKENS_FILE"]).read_text())
    base = os.getenv("P5_TEST_API", "http://localhost:8000/api/v1")

    def call(path, token=None, body=None, method="GET", expected=200):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer "+tokens.get(token, token)
        request = Request(base+path, data=json.dumps(body).encode() if body is not None else None,
                          headers=headers, method=method)
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as error:
            response = error
        assert response.status == expected, (path, response.status, response.read().decode())
        data = response.read().decode()
        return json.loads(data) if data.startswith("{") else data

    with psycopg2.connect(**settings.connect_kwargs()) as connection, connection.cursor() as cursor:
        cursor.execute("INSERT INTO companies(ticker,long_name,is_active) VALUES('P5TEST','P5 isolated fixture',true) ON CONFLICT DO NOTHING")
        cursor.execute("INSERT INTO portfolio(user_id,ticker,shares,avg_price) VALUES('alice','P5TEST',10,90),('bob','P5TEST',20,80)")
        cursor.execute("INSERT INTO data_quality_runs(run_id,expected_records,processed_records,accepted_records,status,finished_at) VALUES('p5-good',1,1,1,'passed',NOW()),('p5-bad',1,1,0,'failed',NOW())")
        day = expected_eod_session(datetime.now(timezone.utc))
        for index, (event, run, price) in enumerate([('a'*64,'p5-good',100), ('b'*64,'p5-bad',999)]):
            cursor.execute("INSERT INTO market_price_bronze(kafka_topic,kafka_partition,kafka_offset,payload,payload_sha256,run_id) VALUES('p5-test',0,%s,'fixture',%s,%s) RETURNING id", (index, event, run))
            bronze, = cursor.fetchone()
            cursor.execute("""INSERT INTO market_price_silver(event_id,source,symbol,interval,event_time_utc,ingested_at_utc,open,high,low,close,volume,exchange_timezone,schema_version,bronze_id,quality_run_id)
                VALUES(%s,'yfinance','P5TEST','1d',(%s::date::timestamp AT TIME ZONE 'America/New_York')+%s*interval '1 hour',NOW(),%s,%s,%s,%s,1000,'America/New_York',1,%s,%s)""", (event, day, index, price,price,price,price,bronze,run))
            cursor.execute("""INSERT INTO market_price_gold_bars(event_id,source,symbol,interval,event_time_utc,as_of_time,open,high,low,close,volume,bronze_id,quality_run_id)
                SELECT event_id,source,symbol,interval,event_time_utc,NOW(),open,high,low,close,volume,bronze_id,quality_run_id FROM market_price_silver WHERE event_id=%s""", (event,))

    call('/portfolio/me', expected=401)
    call('/alerts', expected=401)
    call('/predictions/P5TEST', expected=401)
    call('/portfolio/me', 'expired', expected=401)
    call('/portfolio/bob', 'alice', expected=403)
    call('/operations', 'reader', expected=403)
    call('/session', 'invalid', expected=401)
    with psycopg2.connect(**settings.connect_kwargs()) as connection, connection.cursor() as cursor:
        cursor.execute("DELETE FROM companies WHERE ticker='P5TEST'")
    assert [row['value'] for row in call('/tickers')['data']]==['P5TEST']
    # Legacy company metadata is optional; the approved EOD universe is authoritative.
    call('/stock/P5TEST?period=bad', expected=422)
    assert call('/stock/P5EMPTY')['state']=='empty'
    assert call('/portfolio/me','alice')['data'][0]['quantity'] == 10
    assert call('/portfolio/me','bob')['data'][0]['quantity'] == 20
    data = call('/stock/P5TEST?period=1M')
    assert data['data'][-1]['close'] == 100, data
    assert data['meta']['data_tier']=='gold' and data['meta']['stale'] is False
    assert call('/predictions/P5TEST','alice')['state']=='blocked'
    request_id = str(uuid4())
    body = {'ticker':'P5TEST','condition':'ABOVE','price':'50','request_id':request_id}
    first = call('/alerts','alice',body,'POST',201)['data']
    assert call('/alerts','alice',body,'POST',201)['data']['id']==first['id']
    call('/alerts','alice',{**body,'price':'51'},'POST',409)
    call('/alerts','reader',body,'POST',403)
    call('/alerts','alice',{**body,'price':'NaN','request_id':str(uuid4())},'POST',422)
    assert call('/alerts','bob')['data']==[]
    call('/alerts/'+first['id'],'bob',{'active':False},'PATCH',404)

    async def evaluate():
        from services.alert_evaluator import evaluate_alerts
        pool = await asyncpg.create_pool(**settings.connect_kwargs(),min_size=1,max_size=2)
        try:
            await evaluate_alerts(pool)
            assert await evaluate_alerts(pool)==0
        finally:
            await pool.close()
    asyncio.run(evaluate())
    events = call('/alerts/events','alice')['data']
    triggered = [row for row in events if row['operation']=='trigger']
    assert len(triggered)==1 and triggered[0]['quality_run_id']=='p5-good'
    call('/alerts/'+first['id'],'alice',None,'DELETE')
    assert call('/alerts','alice')['data']==[]
    assert len(call('/alerts/events','alice')['data'])==3
    ops = call('/operations','alice')
    assert any(alert['code']=='database_backup_unverified' for alert in ops['alerts'])
    assert 'stock_api_requests_total' in call('/metrics','alice')
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: call('/health/live'),range(100)))
    assert all(item['status']=='ok' for item in results)
    print(json.dumps({'private_api_checks':'passed','concurrent_liveness_requests':len(results),
                      'elapsed_seconds':round(time.monotonic()-started,3)}))


if __name__ == '__main__':
    main()
