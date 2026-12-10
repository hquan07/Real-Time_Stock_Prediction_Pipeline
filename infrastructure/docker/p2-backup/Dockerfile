FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get upgrade --yes && \
    apt-get install --yes --no-install-recommends postgresql-client-15 && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY constraints-python.txt /app/constraints-python.txt
RUN pip install --no-cache-dir -c /app/constraints-python.txt kafka-python psycopg2-binary && \
    groupadd --system app && useradd --system --gid app --home-dir /nonexistent app

COPY packages/pipeline/src /app/packages/pipeline/src
COPY scripts/p2_recovery_topic.py /app/scripts/p2_recovery_topic.py
COPY scripts/p2_coordinated_backup.py /app/scripts/p2_coordinated_backup.py
COPY scripts/p5_backup_restore.py /app/scripts/p5_backup_restore.py
ENV PYTHONPATH=/app/packages/pipeline/src:/app
USER app
ENTRYPOINT ["python", "/app/scripts/p2_coordinated_backup.py"]
