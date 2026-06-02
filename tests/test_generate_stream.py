from __future__ import annotations

from fraud.generate_stream import FIELDNAMES, stream_transactions


def test_determinism_same_seed():
    a = list(stream_transactions(n=500, seed=7))
    b = list(stream_transactions(n=500, seed=7))
    assert a == b


def test_different_seed_differs():
    a = list(stream_transactions(n=500, seed=7))
    b = list(stream_transactions(n=500, seed=99))
    assert a != b


def test_expected_columns():
    rows = list(stream_transactions(n=50, seed=1))
    assert rows, "generator produced no rows"
    for r in rows:
        assert set(r.keys()) == set(FIELDNAMES)


def test_count_matches():
    rows = list(stream_transactions(n=1234, seed=3))
    assert len(rows) == 1234


def test_fraud_rate_is_sane():
    rows = list(stream_transactions(n=10_000, seed=5, fraud_rate=0.03))
    frauds = sum(r["is_fraud"] for r in rows)
    frac = frauds / len(rows)
    # Bursts inflate the per-txn fraud share above the per-card start rate,
    # but it should still be a clear minority and non-trivially present.
    assert 0.01 < frac < 0.20, f"fraud fraction {frac} out of expected range"


def test_timestamps_present_and_positive():
    rows = list(stream_transactions(n=200, seed=2))
    assert all(r["timestamp"] > 0 for r in rows)
    assert all(r["amount"] > 0 for r in rows)


def test_fraud_txns_have_higher_mean_amount():
    rows = list(stream_transactions(n=5_000, seed=8))
    fraud_amt = [r["amount"] for r in rows if r["is_fraud"]]
    legit_amt = [r["amount"] for r in rows if not r["is_fraud"]]
    assert fraud_amt and legit_amt
    assert sum(fraud_amt) / len(fraud_amt) > sum(legit_amt) / len(legit_amt)
