"""Spark Structured Streaming fraud scorer -- the Databricks-ready artifact.

This is the production-shaped twin of ``scorer.py``. It runs the *same* feature
logic and the *same* model, but on a Spark cluster against a streaming source
(Auto Loader file source or the built-in rate source for a smoke test), and
writes scored alerts to a Delta sink with checkpointing.

PySpark is imported *lazily* inside ``run`` so this module imports cleanly on a
machine with no Java/Spark (which is how the local demo and tests stay offline).
Calling ``run`` requires ``pip install -r requirements-spark.txt`` and a JVM.

On Databricks the model is loaded from the MLflow Model Registry instead of a
local pickle; see the commented ``_load_model_from_registry`` helper and the
companion notebook ``databricks/notebooks/01_fraud_streaming.py``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fraud.features import FEATURE_NAMES, FeatureEngineer
from fraud.model import DEFAULT_MODEL, load_model

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from pyspark.sql import DataFrame, SparkSession

# Spark schema for the incoming transaction stream (Auto Loader / files / rate).
INPUT_SCHEMA = (
    "txn_id STRING, card_id STRING, timestamp DOUBLE, amount DOUBLE, "
    "merchant_category STRING, lat DOUBLE, lon DOUBLE, is_fraud INT"
)


def _score_pandas_factory(model_path: str, threshold: float):
    """Build the ``applyInPandas`` function that scores one card's partition.

    Grouping by ``card_id`` lets each card's transactions be feature-engineered
    in time order with the identical stateful ``FeatureEngineer`` used online,
    preserving online/offline parity. The model is broadcast-loaded once per
    worker process.
    """
    import pandas as pd  # local import: only needed when actually running on Spark

    bundle = load_model(model_path)
    model = bundle["model"]
    thr = float(bundle.get("threshold", threshold))

    def score_group(pdf: "pd.DataFrame") -> "pd.DataFrame":
        pdf = pdf.sort_values("timestamp")
        fe = FeatureEngineer()
        rows = pdf.to_dict("records")
        feats = [fe.update(r) for r in rows]
        import numpy as np

        X = np.vstack(feats) if feats else np.empty((0, len(FEATURE_NAMES)))
        proba = model.predict_proba(X)[:, 1] if len(X) else []
        pdf = pdf.copy()
        pdf["score"] = proba
        pdf["is_alert"] = (pdf["score"] >= thr).astype(int)
        return pdf[["txn_id", "card_id", "timestamp", "amount", "score", "is_alert"]]

    return score_group


OUTPUT_SCHEMA = (
    "txn_id STRING, card_id STRING, timestamp DOUBLE, amount DOUBLE, "
    "score DOUBLE, is_alert INT"
)


def build_spark(app_name: str = "realtime-fraud-detection") -> "SparkSession":
    """Create (or get) a SparkSession. Requires PySpark + Java at runtime."""
    from pyspark.sql import SparkSession  # lazy import

    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def read_stream(
    spark: "SparkSession",
    source: str = "rate",
    input_path: str = "./data/stream_in",
) -> "DataFrame":
    """Open the streaming source.

    ``source="autoloader"`` uses Databricks Auto Loader (cloudFiles) over a
    directory of JSON files -- the recommended production ingest. ``source="files"``
    is the open-source equivalent. ``source="rate"`` is a built-in generator used
    only as a connectivity smoke test.
    """
    if source == "autoloader":
        return (
            spark.readStream.format("cloudFiles")
            .option("cloudFiles.format", "json")
            .schema(INPUT_SCHEMA)
            .load(input_path)
        )
    if source == "files":
        return (
            spark.readStream.format("json")
            .schema(INPUT_SCHEMA)
            .load(input_path)
        )
    # rate source: synthetic, for smoke-testing the pipeline wiring only.
    return spark.readStream.format("rate").option("rowsPerSecond", "10").load()


def run(
    source: str = "files",
    input_path: str = "./data/stream_in",
    output_path: str = "./data/alerts_delta",
    checkpoint_path: str = "./data/_checkpoints/fraud",
    model_path: str = DEFAULT_MODEL,
    threshold: float = 0.5,
    await_termination: bool = True,
) -> object:
    """Run the Structured Streaming job. Requires PySpark + Java.

    Reads a stream of transactions, scores them per-card via ``applyInPandas``
    (identical features to the local path), and writes alerts to a Delta sink
    with checkpointing for exactly-once recovery.
    """
    spark = build_spark()

    df = read_stream(spark, source=source, input_path=input_path)
    score_fn = _score_pandas_factory(model_path, threshold)
    scored = df.groupBy("card_id").applyInPandas(score_fn, schema=OUTPUT_SCHEMA)
    alerts = scored.filter("is_alert = 1")

    query = (
        alerts.writeStream.format("delta")
        .outputMode("append")
        .option("checkpointLocation", checkpoint_path)
        .start(output_path)
    )
    if await_termination:
        query.awaitTermination()
    return query


# --- Databricks-only: load from MLflow Model Registry instead of a pickle ----
def _load_model_from_registry(model_name: str = "fraud_detector", stage: str = "Production"):
    """Load the registered model from MLflow (Databricks path).

    Example::

        import mlflow
        return mlflow.pyfunc.load_model(f"models:/{model_name}/{stage}")
    """
    import mlflow  # lazy: only on Databricks

    return mlflow.pyfunc.load_model(f"models:/{model_name}/{stage}")


def _parse_args(argv: Optional[list] = None):
    import argparse

    p = argparse.ArgumentParser(description="Run the Spark Structured Streaming job.")
    p.add_argument("--source", default="files", choices=["rate", "files", "autoloader"])
    p.add_argument("--input-path", default="./data/stream_in")
    p.add_argument("--output-path", default="./data/alerts_delta")
    p.add_argument("--checkpoint-path", default="./data/_checkpoints/fraud")
    p.add_argument("--model", default=DEFAULT_MODEL)
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> None:  # pragma: no cover - needs Java
    args = _parse_args(argv)
    run(
        source=args.source,
        input_path=args.input_path,
        output_path=args.output_path,
        checkpoint_path=args.checkpoint_path,
        model_path=args.model,
    )


if __name__ == "__main__":  # pragma: no cover - needs Java
    main()
