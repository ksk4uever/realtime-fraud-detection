# Real-time fraud detection -- offline, no-Java by default.
# All Python targets put src/ on the path so `fraud.*` imports resolve.

PYTHON ?= python3
export PYTHONPATH := src

N ?= 20000
SEED ?= 7
DATA ?= ./data/txns.csv
MODEL ?= ./models/fraud.pkl

.PHONY: help install data train demo test stream clean

help:
	@echo "Targets:"
	@echo "  install  Install offline deps (numpy, scikit-learn, joblib, pytest)"
	@echo "  data     Generate the synthetic labeled transaction CSV"
	@echo "  train    Train the fraud model, print AUC/precision/recall"
	@echo "  demo     Run the simulated streaming scorer (alerts + precision/recall)"
	@echo "  test     Run the full pytest suite (no Java, no network)"
	@echo "  stream   Run the Spark Structured Streaming job (NEEDS Java + pyspark)"
	@echo "  clean    Remove generated data/ and models/ artifacts"

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m fraud.generate_stream --out $(DATA) --n $(N) --seed $(SEED)

train: data
	$(PYTHON) -m fraud.model --data $(DATA) --model $(MODEL)

demo:
	$(PYTHON) -m fraud.scorer --model $(MODEL)

test:
	$(PYTHON) -m pytest

# Databricks-equivalent path. Requires Java + `pip install -r requirements-spark.txt`.
stream:
	$(PYTHON) -m fraud.streaming_job --source files

clean:
	rm -rf data models mlruns spark-warehouse
