# Real-time Credit-Card Fraud Detection

A streaming fraud-detection system: a synthetic transaction stream, stateful
feature engineering, a trained scikit-learn classifier, and a scorer that
consumes the stream micro-batch by micro-batch and raises alerts in real time.
It ships with a **Databricks-ready Spark Structured Streaming twin** that runs
the *same* feature and model code on a cluster, against Auto Loader, behind the
MLflow Model Registry and Model Serving.

This is a portfolio piece for a **Databricks Delivery Solutions Architect** role.
It is the **financial-services diversifier** in a three-repo portfolio alongside
two healthcare repos, chosen to demonstrate streaming, distributed-systems, and
applied-ML competency the way a DSA would guide a customer from a laptop
prototype to a production lakehouse pipeline. The local path runs **fully
offline with no Java, no cluster, and no network**.

## The business problem

Card fraud is a real-time decisioning problem. An issuer has a few hundred
milliseconds to decide whether to authorize a transaction, and the two error
types have very different costs:

- A **false negative** (missed fraud) is a direct financial loss plus chargeback
  and remediation overhead.
- A **false positive** (a declined legitimate purchase) erodes customer trust
  and drives call-center cost; too many and the customer leaves.

So the system must score a continuous stream with low latency, and the decision
threshold must be tunable to sit at the right point on the precision/recall
curve for the business. The features that matter are *behavioral and temporal*
-- they depend on the card's recent history, which means the scorer has to carry
**state** across the stream.

| Component | Business outcome |
|-----------|------------------|
| Synthetic labeled stream (`generate_stream.py`) | A reproducible, testable proxy for real card traffic so the model and scorer can be validated end to end |
| Stateful feature engineering (`features.py`) | Behavioral signals (velocity, amount anomaly, geo jump, odd hour) that distinguish fraud rings from normal spend |
| Trained classifier (`model.py`) | A probability of fraud per transaction, with reported AUC / precision / recall |
| Streaming scorer (`scorer.py`) | Real-time alerts above a tunable threshold; running precision/recall on the live stream |
| Spark Structured Streaming job (`streaming_job.py`) | The same logic at cluster scale with checkpointing and a Delta sink -- the production deployment |

## Architecture

```
                         LOCAL PATH (offline, no Java)            DATABRICKS PATH (Structured Streaming)
                         ============================             =====================================

   transaction      generate_stream.stream_transactions()        Auto Loader (cloudFiles) over JSON
   source           Python generator -> dict micro-batches  -->  in a Unity Catalog Volume (readStream)
        |                          |                                            |
        v                          v                                            v
   feature          features.FeatureEngineer.update(txn)         features.FeatureEngineer (SAME CODE)
   engineering      per-card stateful: velocity, z-score,   ==>  applyInPandas grouped by card_id,
   (stateful)       time-since-last, odd-hour, geo-jump           identical online == offline features
        |                          |                                            |
        v                          v                                            v
   ML scoring       sklearn model from ./models/fraud.pkl        MLflow Model Registry (Unity Catalog)
                    predict_proba >= threshold              ==>  + Model Serving for sync low-latency
        |                          |                                            |
        v                          v                                            v
   sink / action    print alerts + running precision/recall     writeStream -> Delta table (checkpointed)
                                                                  + alert fan-out to fraud-ops
```

The two columns run the **identical** `FeatureEngineer` and the identical model.
The local path is what you run on this machine; the Databricks path is the same
code wired to cluster-scale primitives. Where the managed services map in:

- **Auto Loader** replaces the Python generator as the streaming ingest, with
  incremental exactly-once file discovery.
- **MLflow Model Registry** (Unity Catalog) replaces the local pickle as the
  governed source of the model.
- **Model Serving** exposes the same registered model as a synchronous, low-
  latency REST endpoint for per-authorization decisions.
- **Delta** is the checkpointed, ACID alert sink.

## Quickstart (offline, no Java)

Requires Python 3.9+. No Java, no Spark cluster, no network access.

```bash
pip install -r requirements.txt   # numpy, scikit-learn, joblib, pytest
make data                         # generate ./data/txns.csv (20k labeled txns)
make train                        # train + save ./models/fraud.pkl, print metrics
make demo                         # run the simulated streaming scorer
make test                         # full pytest suite
```

`make demo` streams 20,000 transactions through the scorer micro-batch by
micro-batch and prints alerts plus a running and final precision/recall. On the
reference run the held-out model scores **AUC 0.99, precision 0.93, recall 0.86**,
and the live-stream scorer reports precision around **0.94** and recall around
**0.85** at the default 0.5 threshold. Everything above runs with zero Java,
zero cluster, and zero network.

## The same code on Databricks

The Spark path needs a JVM, so it is opt-in:

```bash
pip install -r requirements.txt -r requirements-spark.txt   # adds pyspark + mlflow (needs Java)
make stream                                                 # runs streaming_job.py
```

- `src/fraud/streaming_job.py` is authentic Structured Streaming:
  `readStream` (Auto Loader / file / rate source) -> per-card `applyInPandas`
  feature engineering and scoring -> `writeStream` to a Delta sink with
  checkpointing. PySpark is imported **lazily inside `run()`**, so the module
  imports cleanly on a machine with no Java and the offline tests stay green.
- `databricks/notebooks/01_fraud_streaming.py` is the notebook version: Auto
  Loader ingest, the model loaded from the MLflow Model Registry, scoring,
  `display()`, and a Model Serving snippet for synchronous scoring.
- `databricks.yml` is a Databricks Asset Bundle defining a two-task job
  (train + register, then stream-score), a continuous DLT alternative, and a
  Model Serving endpoint.

The headline guarantee is **online features == offline features**: the same
`FeatureEngineer` computes a card's behavioral state in training and in serving,
which eliminates the training/serving skew that is the most common silent
failure in production fraud models.

## Layout

```
realtime-fraud-detection/
  README.md
  LICENSE                     MIT
  requirements.txt            offline deps (numpy, scikit-learn, joblib, pytest)
  requirements-spark.txt      pyspark + mlflow (Databricks path; needs Java)
  pyproject.toml              pytest config (pythonpath=src)
  Makefile                    install / data / train / demo / test / stream
  src/fraud/
    generate_stream.py        synthetic labeled transaction stream (stdlib only)
    features.py               stateful FeatureEngineer (streaming + batch parity)
    model.py                  train/save sklearn model, report AUC/precision/recall
    scorer.py                 simulated streaming scorer + alerts (the demo)
    streaming_job.py          Spark Structured Streaming twin (lazy pyspark import)
  databricks/
    notebooks/01_fraud_streaming.py   Databricks notebook source
  databricks.yml              Asset Bundle: job + DLT + model serving
  tests/                      pytest suite (generator, features, model, scorer)
```

## Design notes

- **Streaming/batch feature parity.** `FeatureEngineer.batch_transform(rows)`
  simply replays `update(txn)` over an ordered batch, so the matrix used to
  train the model is byte-for-byte what the stream produces at serving time.
  A test (`test_batch_equals_streaming_parity`) asserts this equality.
- **Labeled synthetic data is the point.** Real fraud labels are scarce,
  delayed, and confidential. Generating the stream with injected, *labeled*
  fraud rings lets the model **and** the scorer be genuinely unit-tested: we can
  assert AUC beats a threshold and that the scorer recovers known fraud. The
  injection is deliberately noisy -- not every fraud transaction trips every
  signal, and some legitimate transactions travel, splurge, or transact at odd
  hours -- so the problem is non-trivial and the model must learn signal
  *combinations* rather than single thresholds.
- **No temporal leakage.** Every feature is computed from state strictly before
  or at the current transaction; the card state is updated only *after* the
  feature vector is emitted.
- **Threshold / precision-recall tradeoff.** The scorer thresholds the model's
  probability, and the threshold is stored with the model bundle. Lowering it
  raises recall (catch more fraud) at the cost of precision (more false alarms);
  the right operating point is a business decision about the relative cost of a
  missed fraud versus a declined good customer.

## License

MIT -- see [LICENSE](LICENSE). Copyright (c) 2026 Sandeep Komuravelli.
