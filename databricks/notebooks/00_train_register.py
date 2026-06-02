# Databricks notebook source
# MAGIC %md
# MAGIC # Train and register the fraud model
# MAGIC
# MAGIC Trains the classifier on engineered features (the same `fraud.features` code used
# MAGIC online) and registers it in the MLflow Model Registry under Unity Catalog so the
# MAGIC streaming job and the Model Serving endpoint load a single governed version.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "fraud")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = f"{CATALOG}.{SCHEMA}.fraud_detector"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Generate / load labeled training data
# MAGIC In production this reads historical labeled transactions from a Delta table. Here we
# MAGIC reuse the synthetic generator so the notebook is self-contained.

# COMMAND ----------

from fraud.generate_stream import stream_transactions
from fraud.model import build_xy

rows = list(stream_transactions(n=40_000, seed=7))
X, y = build_xy(rows)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Train, evaluate, and log to MLflow

# COMMAND ----------

import mlflow
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from fraud.features import FEATURE_NAMES

mlflow.set_registry_uri("databricks-uc")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

with mlflow.start_run(run_name="fraud-gbt") as run:
    clf = GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.1, random_state=42
    )
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    precision, recall, _, _ = precision_recall_fscore_support(
        y_test, preds, average="binary", zero_division=0
    )

    mlflow.log_params({"n_estimators": 150, "max_depth": 3, "threshold": 0.5})
    mlflow.log_metrics({"auc": auc, "precision": precision, "recall": recall})
    mlflow.sklearn.log_model(
        clf,
        artifact_path="model",
        registered_model_name=MODEL_NAME,
    )
    print(f"AUC={auc:.4f} precision={precision:.4f} recall={recall:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Promote the latest version
# MAGIC Tag the freshly registered version with the `Production` alias so the streaming job
# MAGIC and serving endpoint resolve `models:/.../fraud_detector@Production`.

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
latest = client.get_registered_model(MODEL_NAME).latest_versions[0].version
client.set_registered_model_alias(MODEL_NAME, "Production", latest)
print(f"Aliased {MODEL_NAME} version {latest} as Production.")
