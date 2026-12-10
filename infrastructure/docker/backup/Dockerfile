FROM postgres:15-alpine
# The custom non-root entrypoint never switches users. Drop the upstream
# Go helper instead of retaining an unused vulnerable binary in this image.
RUN apk upgrade --no-cache && apk add --no-cache python3 py3-psycopg2 && \
    rm /usr/local/bin/gosu
WORKDIR /app
COPY packages/pipeline/src /app/packages/pipeline/src
COPY scripts/p5_backup_restore.py /app/scripts/p5_backup_restore.py
ENV PYTHONPATH=/app/packages/pipeline/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER postgres
ENTRYPOINT ["python3", "/app/scripts/p5_backup_restore.py"]
