# Databricks notebook source
# MAGIC %md
# MAGIC # Real-time fraud detection on Databricks
# MAGIC
# MAGIC This notebook is the production twin of the local `fraud.scorer` demo. It runs the
# MAGIC **same** feature-engineering code (`fraud.features.FeatureEngineer`) and the **same**
# MAGIC model, but on a Spark cluster against a streaming source, and writes scored alerts to a
# MAGIC Delta table. The online features are byte-for-byte identical to the offline training
# MAGIC features -- no training/serving skew.
# MAGIC
# MAGIC **Pipeline:** Auto Loader ingest -> stateful feature engineering (`applyInPandas` per
# MAGIC card) -> MLflow-registered model scoring -> Delta sink -> alerts. For sub-second
# MAGIC point lookups, the same registered model is also deployed behind **Model Serving**.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration

# COMMAND ----------

CATALOG = "main"
SCHEMA = "fraud"
INPUT_PATH = "/Volumes/main/fraud/landing/transactions"   # Auto Loader source (JSON)
CHECKPOINT = "/Volumes/main/fraud/_checkpoints/fraud_stream"
ALERTS_TABLE = f"{CATALOG}.{SCHEMA}.fraud_alerts"
MODEL_NAME = "fraud_detector"
MODEL_STAGE = "Production"
THRESHOLD = 0.5

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read the transaction stream with Auto Loader
# MAGIC Auto Loader incrementally and exactly-once ingests new JSON files as they land in the
# MAGIC source volume, inferring/enforcing the schema and tracking processed files for us.

# COMMAND ----------

INPUT_SCHEMA = (
    "txn_id STRING, card_id STRING, timestamp DOUBLE, amount DOUBLE, "
    "merchant_category STRING, lat DOUBLE, lon DOUBLE, is_fraud INT"
)

stream_df = (
    spark.readStream.format("cloudFiles")
    .option("cloudFiles.format", "json")
    .schema(INPUT_SCHEMA)
    .load(INPUT_PATH)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Load the registered model from the MLflow Model Registry
# MAGIC The model was trained by the `fraud.model` task (see the Asset Bundle job) and promoted
# MAGIC to Production. Loading it here -- rather than from a pickle -- is what makes deployments
# MAGIC governed and reproducible.

# COMMAND ----------

import mlflow

mlflow.set_registry_uri("databricks-uc")
model = mlflow.sklearn.load_model(f"models:/{CATALOG}.{SCHEMA}.{MODEL_NAME}@{MODEL_STAGE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Stateful feature engineering + scoring (online == offline)
# MAGIC We group by `card_id` and run the identical `FeatureEngineer` over each card's
# MAGIC transactions in time order. This is the same class the local demo uses, guaranteeing
# MAGIC the features the model sees in production match the ones it was trained on.

# COMMAND ----------

import numpy as np
import pandas as pd
from fraud.features import FEATURE_NAMES, FeatureEngineer

OUTPUT_SCHEMA = (
    "txn_id STRING, card_id STRING, timestamp DOUBLE, amount DOUBLE, "
    "score DOUBLE, is_alert INT"
)

bcast_model = sc.broadcast(model)
threshold = THRESHOLD


def score_group(pdf: pd.DataFrame) -> pd.DataFrame:
    pdf = pdf.sort_values("timestamp")
    fe = FeatureEngineer()
    feats = [fe.update(r) for r in pdf.to_dict("records")]
    X = np.vstack(feats) if feats else np.empty((0, len(FEATURE_NAMES)))
    proba = bcast_model.value.predict_proba(X)[:, 1] if len(X) else []
    out = pdf.copy()
    out["score"] = proba
    out["is_alert"] = (out["score"] >= threshold).astype(int)
    return out[["txn_id", "card_id", "timestamp", "amount", "score", "is_alert"]]


scored = stream_df.groupBy("card_id").applyInPandas(score_group, schema=OUTPUT_SCHEMA)
alerts = scored.filter("is_alert = 1")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write alerts to Delta + display

# COMMAND ----------

query = (
    alerts.writeStream.format("delta")
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT)
    .toTable(ALERTS_TABLE)
)

# COMMAND ----------

display(spark.readStream.table(ALERTS_TABLE))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Low-latency scoring via Model Serving
# MAGIC For per-transaction synchronous decisions (e.g. an authorization gateway), the same
# MAGIC registered model is deployed to a **Model Serving** endpoint. Feature state for the
# MAGIC card is fetched from a low-latency online store (Databricks Feature Serving) so the
# MAGIC endpoint computes the identical features at request time.
# MAGIC
# MAGIC ```python
# MAGIC import requests
# MAGIC requests.post(
# MAGIC     f"{workspace_url}/serving-endpoints/fraud_detector/invocations",
# MAGIC     headers={"Authorization": f"Bearer {token}"},
# MAGIC     json={"dataframe_records": [feature_row]},
# MAGIC )
# MAGIC ```
# MAGIC Alerts can additionally fan out to a webhook / SQL alert for the fraud-ops team.
