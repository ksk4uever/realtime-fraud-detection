from __future__ import annotations

import pytest

from fraud.generate_stream import stream_transactions, write_csv
from fraud.model import load_model, train
from fraud.scorer import StreamScorer, micro_batches, run_demo


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    data_path = str(d / "txns.csv")
    model_path = str(d / "fraud.pkl")
    write_csv(data_path, stream_transactions(n=12_000, seed=7))
    train(data_path=data_path, model_path=model_path, seed=42)
    return model_path


def test_micro_batches_partition_exactly():
    items = list(range(23))
    batches = list(micro_batches(iter(items), size=5))
    assert sum(len(b) for b in batches) == 23
    assert [len(b) for b in batches] == [5, 5, 5, 5, 3]


def test_scorer_flags_known_fraud(trained_model):
    bundle = load_model(trained_model)
    scorer = StreamScorer(bundle)
    stream = list(stream_transactions(n=6_000, seed=11))
    for batch in micro_batches(iter(stream), size=500):
        scorer.score_batch(batch)
    # The model should catch a meaningful share of injected fraud.
    assert scorer.tp > 0
    assert scorer.recall > 0.5, f"recall too low: {scorer.recall}"


def test_precision_recall_math():
    bundle = {"model": _AllPositiveModel(), "threshold": 0.5}
    scorer = StreamScorer(bundle)
    batch = [
        _mk("t1", fraud=1),
        _mk("t2", fraud=0),
        _mk("t3", fraud=1),
        _mk("t4", fraud=0),
    ]
    alerts = scorer.score_batch(batch)
    # All flagged: tp=2, fp=2 -> precision 0.5, recall 1.0
    assert len(alerts) == 4
    assert scorer.tp == 2 and scorer.fp == 2 and scorer.fn == 0
    assert scorer.precision == 0.5
    assert scorer.recall == 1.0


def test_run_demo_returns_metrics(trained_model):
    res = run_demo(n=4_000, seed=11, batch_size=500, model_path=trained_model)
    assert set(["precision", "recall", "alerts", "tp", "fp", "fn"]).issubset(res)
    assert res["alerts"] >= res["tp"]
    assert 0.0 <= res["precision"] <= 1.0


# --- helpers -----------------------------------------------------------------
class _AllPositiveModel:
    """Stub classifier that flags everything (proba=1.0) for math tests."""

    def predict_proba(self, X):
        import numpy as np

        n = X.shape[0]
        return np.column_stack([np.zeros(n), np.ones(n)])


def _mk(txn_id, fraud):
    return {
        "txn_id": txn_id,
        "card_id": "c1",
        "timestamp": 1_700_000_000.0,
        "amount": 100.0,
        "merchant_category": "online",
        "lat": 40.0,
        "lon": -74.0,
        "is_fraud": fraud,
    }
