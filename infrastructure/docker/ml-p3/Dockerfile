FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

WORKDIR /app
COPY requirements-ml-p3.lock /app/requirements-ml-p3.lock
RUN pip install --no-cache-dir -r /app/requirements-ml-p3.lock && \
    groupadd --system app && useradd --system --gid app --home-dir /nonexistent app
COPY packages/pipeline/src /app/packages/pipeline/src
COPY scripts/p3_research_evaluate.py scripts/p3_historical_rehearsal.py scripts/p3_nested_research_probe.py scripts/p3_create_candidates.py scripts/p3_registry.py scripts/p3_gate_audit.py scripts/p3_monitor.py scripts/p3_prospective.py scripts/p3_freeze_verified_development.py scripts/p3_data_preflight.py /app/scripts/
ENV PYTHONPATH=/app/packages/pipeline/src:/app \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER app
CMD ["python", "scripts/p3_research_evaluate.py", "--help"]
