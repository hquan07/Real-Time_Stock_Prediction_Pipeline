import pandas as pd
from datetime import datetime, timedelta, timezone
from loguru import logger

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    
    df = df.copy()
    
    # Moving Averages
    df['ma5'] = df['close'].rolling(window=5, min_periods=5).mean()
    df['ma20'] = df['close'].rolling(window=20, min_periods=20).mean()
    df['ma50'] = df['close'].rolling(window=50, min_periods=50).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(window=14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14, min_periods=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['close'].ewm(span=12, adjust=False, min_periods=12).mean()
    exp2 = df['close'].ewm(span=26, adjust=False, min_periods=26).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False, min_periods=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # Bollinger Bands
    df['bb_middle'] = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + 2 * bb_std
    df['bb_lower'] = df['bb_middle'] - 2 * bb_std
    
    return df

async def fetch_stock_data(pool, ticker: str, period: str = "3mo") -> pd.DataFrame:
    try:
        period_days = {"1W": 7, "1M": 30, "3M": 90, "6M": 180, "1Y": 365, "1y": 365, "3mo": 90}
        days = period_days.get(period, 90)
        start_date = datetime.now(timezone.utc) - timedelta(days=days)
        
        if not pool:
            return pd.DataFrame()
            
        gold_query = """
            SELECT (g.event_time_utc AT TIME ZONE 'America/New_York')::date AS date,
                   g.event_time_utc AS event_time, g.open, g.high, g.low,
                   g.close, g.volume, g.source, g.interval,
                   'America/New_York'::text AS exchange_timezone,
                   1 AS schema_version, s.ingested_at_utc AS ingested_at,
                   g.as_of_time AS available_at, 'gold'::text AS data_tier
            FROM public.market_price_gold_bars g
            JOIN public.market_price_silver s USING (event_id)
            JOIN public.data_quality_runs q ON q.run_id=g.quality_run_id
            WHERE g.symbol = $1 AND g.source = 'yfinance' AND g.interval='1d' AND q.status='passed'
              AND q.finished_at <= CURRENT_TIMESTAMP AND g.as_of_time <= CURRENT_TIMESTAMP
              AND g.event_time_utc >= $2 AND g.event_time_utc <= CURRENT_TIMESTAMP
            ORDER BY g.event_time_utc ASC
        """
        async with pool.acquire() as conn:
            records = await conn.fetch(gold_query, ticker, start_date)
            
        if records:
            df = pd.DataFrame([dict(r) for r in records])
            df = df.drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
            df = calculate_indicators(df)
            # Ensure proper JSON serialization
            return df
    except Exception as e:
        logger.error(f"PostgreSQL async fetch failed: {e}")
        raise
    
    return pd.DataFrame()
