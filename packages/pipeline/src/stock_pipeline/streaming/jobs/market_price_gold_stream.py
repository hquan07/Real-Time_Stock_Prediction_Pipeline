"""P2 Spark stream: validated Kafka events trigger passed-Gold materialization."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.avro.functions import from_avro
from pyspark.sql.functions import col, expr, hex as spark_hex, length, lit, substring

from stock_pipeline.config.settings import DatabaseSettings, KafkaSettings
from stock_pipeline.streaming.jobs.market_price_materialize import (
    JOB_ID_PATTERN, finalize_stage_batch,
)


LOG = logging.getLogger(__name__)
VALIDATED_TOPIC = "market_price_validated"
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "ingestion/schema/market_price_v1.avsc"


def registered_v1_schema_id(registry_url: str) -> int:
    subject = quote(f"{VALIDATED_TOPIC}-value", safe="")
    with urlopen(f"{registry_url.rstrip('/')}/subjects/{subject}/versions/1", timeout=10) as response:
        metadata = json.load(response)
    if metadata.get("schemaType", "AVRO") != "AVRO":
        raise ValueError("Validated subject version 1 must be Avro")
    if json.loads(metadata["schema"]) != json.loads(SCHEMA_PATH.read_text()):
        raise ValueError("Validated subject version 1 differs from the checked-in contract")
    schema_id = int(metadata["id"])
    if schema_id <= 0:
        raise ValueError("Validated subject has no positive schema ID")
    return schema_id


def parse_validated_records(kafka_df: DataFrame) -> DataFrame:
    """Decode the fixed v1 Avro body while retaining wire and Kafka evidence."""
    schema = SCHEMA_PATH.read_text()
    return (
        kafka_df.select(
            col("partition").alias("kafka_partition"),
            col("offset").alias("kafka_offset"),
            spark_hex(substring(col("value"), 1, 1)).alias("wire_magic"),
            spark_hex(substring(col("value"), 2, 4)).alias("schema_id_hex"),
            from_avro(expr("substring(value, 6)"), schema, {"mode": "FAILFAST"}).alias("bar"),
        )
        .select("kafka_partition", "kafka_offset", "wire_magic",
                "schema_id_hex", col("bar.event_id").alias("event_id"))
    )


def write_microbatch(batch_df: DataFrame, batch_id: int, *,
                     job_id: str, schema_id: int) -> None:
    if batch_df.limit(1).count() == 0:
        return
    expected_hex = f"{schema_id:08X}"
    invalid = batch_df.filter(
        (col("wire_magic") != "00")
        | (col("schema_id_hex") != expected_hex)
        | col("event_id").isNull()
        | (length(col("event_id")) != 64)
    ).limit(1).count()
    if invalid:
        raise RuntimeError("Validated topic contains invalid v1 wire framing or event ID")

    database = DatabaseSettings.from_env()
    staged = batch_df.select(
        lit(job_id).alias("job_id"), lit(int(batch_id)).cast("long").alias("batch_id"),
        "event_id", "kafka_partition", "kafka_offset",
        lit(schema_id).alias("schema_id"),
    )
    (staged.coalesce(2).write.format("jdbc")
     .option("url", database.jdbc_url)
     .option("dbtable", "public.market_price_stream_stage")
     .option("driver", "org.postgresql.Driver")
     .option("user", database.user)
     .option("password", database.password)
     .option("batchsize", "1000")
     .mode("append").save())
    distinct, inserted = finalize_stage_batch(job_id, int(batch_id))
    LOG.info("P2 batch=%s distinct=%s inserted=%s", batch_id, distinct, inserted)


def run() -> None:
    environment = os.getenv("PIPELINE_ENV", "dev")
    if not JOB_ID_PATTERN.fullmatch(environment):
        raise ValueError("PIPELINE_ENV must be a simple lowercase identifier")
    job_id = f"market-price-v1-{environment}"
    checkpoint = os.getenv(
        "SPARK_CHECKPOINT_LOCATION",
        f"/opt/spark/checkpoints/market-price-v1/{environment}",
    )
    if "/stock-consumer" in checkpoint:
        raise ValueError("P2 must not reuse the legacy stock-consumer checkpoint")
    schema_id = registered_v1_schema_id(
        os.getenv("KAFKA_SCHEMA_REGISTRY_URL", "http://schema-registry:8081")
    )
    spark = (SparkSession.builder.appName(job_id)
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    kafka = KafkaSettings.from_env()
    source = (spark.readStream.format("kafka")
              .option("kafka.bootstrap.servers", kafka.bootstrap_servers)
              .option("subscribe", VALIDATED_TOPIC)
              .option("startingOffsets", "earliest")
              .option("failOnDataLoss", "true")
              .option("maxOffsetsPerTrigger", "1000").load())
    parsed = parse_validated_records(source)
    query = (parsed.writeStream
             .foreachBatch(lambda df, batch_id: write_microbatch(
                 df, batch_id, job_id=job_id, schema_id=schema_id))
             .option("checkpointLocation", checkpoint)
             .trigger(processingTime="30 seconds").start())
    LOG.info("P2 validated stream started job_id=%s checkpoint=%s", job_id, checkpoint)
    query.awaitTermination()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
