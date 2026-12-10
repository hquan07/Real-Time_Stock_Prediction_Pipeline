CREATE TABLE public.p5_price_alerts (
    id UUID PRIMARY KEY,
    user_id VARCHAR(50) NOT NULL,
    ticker VARCHAR(12) NOT NULL,
    condition TEXT NOT NULL CHECK (condition IN ('ABOVE', 'BELOW')),
    price NUMERIC(20,6) NOT NULL CHECK (price > 0),
    active BOOLEAN NOT NULL DEFAULT true,
    deleted BOOLEAN NOT NULL DEFAULT false,
    revision INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    checked_at TIMESTAMPTZ,
    triggered_at TIMESTAMPTZ,
    request_id UUID NOT NULL,
    UNIQUE (user_id, request_id)
);
CREATE INDEX p5_price_alerts_owner ON public.p5_price_alerts(user_id, created_at DESC);
CREATE INDEX p5_price_alerts_active ON public.p5_price_alerts(checked_at NULLS FIRST) WHERE active AND NOT deleted;
CREATE TABLE public.p5_alert_audit (
    id BIGSERIAL PRIMARY KEY,
    alert_id UUID NOT NULL REFERENCES public.p5_price_alerts(id),
    user_id VARCHAR(50) NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('create','pause','resume','delete','trigger')),
    revision INTEGER NOT NULL,
    gold_event_id TEXT,
    quality_run_id TEXT,
    observed_price NUMERIC(20,6),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (alert_id, revision, operation)
);
