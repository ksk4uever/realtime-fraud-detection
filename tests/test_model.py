from __future__ import annotations

import os

import pytest

from fraud.generate_stream import stream_transactions, write_csv
from fraud.model import build_xy, load_model, load_rows, train


@pytest.fixture(scope="module")
def data_csv(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("data") / "txns.csv")
    write_csv(path, stream_transactions(n=12_000, seed=7))
    return path


def test_build_xy_shapes(data_csv):
    rows = load_rows(data_csv)
    X, y = build_xy(rows)
    assert X.shape[0] == len(rows) == y.shape[0]
    assert X.shape[1] == 7  # number of features
    assert set(y.tolist()) <= {0, 1}


def test_model_trains_and_beats_baseline(data_csv, tmp_path):
    model_path = str(tmp_path / "fraud.pkl")
    metrics = train(data_path=data_csv, model_path=model_path, seed=42)
    assert metrics["auc"] > 0.8, f"AUC too low: {metrics['auc']}"
    assert metrics["n_train"] > 0 and metrics["n_test"] > 0
    assert os.path.exists(model_path)


def test_saved_model_roundtrips(data_csv, tmp_path):
    model_path = str(tmp_path / "fraud.pkl")
    train(data_path=data_csv, model_path=model_path, seed=42)
    bundle = load_model(model_path)
    assert "model" in bundle
    assert bundle["feature_names"]
    assert "threshold" in bundle
    # model can predict on freshly-built features
    rows = load_rows(data_csv)
    X, _ = build_xy(rows)
    proba = bundle["model"].predict_proba(X[:5])
    assert proba.shape == (5, 2)


def test_metrics_in_unit_range(data_csv, tmp_path):
    model_path = str(tmp_path / "fraud.pkl")
    m = train(data_path=data_csv, model_path=model_path, seed=42)
    assert 0.0 <= m["precision"] <= 1.0
    assert 0.0 <= m["recall"] <= 1.0
