from __future__ import annotations

import numpy as np

from fraud.features import (
    FEATURE_NAMES,
    FeatureEngineer,
    haversine_km,
    transform_batch,
)

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# A fixed UTC reference: 2023-11-14 22:13:20 UTC (hour=22, not odd-hour).
BASE_TS = 1_700_000_000.0
DAY = 86_400.0


def _txn(card, ts, amount, lat=40.0, lon=-74.0, fraud=0):
    return {
        "txn_id": "t",
        "card_id": card,
        "timestamp": ts,
        "amount": amount,
        "merchant_category": "online",
        "lat": lat,
        "lon": lon,
        "is_fraud": fraud,
    }


def test_first_txn_has_sentinels():
    fe = FeatureEngineer()
    v = fe.update(_txn("c1", BASE_TS, 100.0))
    assert v[IDX["time_since_last_s"]] == -1.0  # no prior txn
    assert v[IDX["geo_jump_km"]] == 0.0
    assert v[IDX["amount_zscore"]] == 0.0
    assert v[IDX["velocity_1h"]] == 1.0


def test_velocity_counts_trailing_hour():
    fe = FeatureEngineer()
    # Three txns within the same hour, then one outside it.
    fe.update(_txn("c1", BASE_TS, 10.0))
    fe.update(_txn("c1", BASE_TS + 600, 10.0))
    v3 = fe.update(_txn("c1", BASE_TS + 1200, 10.0))
    assert v3[IDX["velocity_1h"]] == 3.0
    # 2 hours later: the earlier three fall out of the trailing-hour window.
    v4 = fe.update(_txn("c1", BASE_TS + 7200, 10.0))
    assert v4[IDX["velocity_1h"]] == 1.0


def test_time_since_last():
    fe = FeatureEngineer()
    fe.update(_txn("c1", BASE_TS, 10.0))
    v = fe.update(_txn("c1", BASE_TS + 300, 10.0))
    assert v[IDX["time_since_last_s"]] == 300.0


def test_zscore_sign_positive_for_spike():
    fe = FeatureEngineer()
    for _ in range(5):
        fe.update(_txn("c1", BASE_TS, 50.0 + np.random.RandomState(0).rand()))
    # establish a low, stable history
    fe.reset()
    fe.update(_txn("c1", BASE_TS, 50.0))
    fe.update(_txn("c1", BASE_TS + 1, 52.0))
    fe.update(_txn("c1", BASE_TS + 2, 48.0))
    v = fe.update(_txn("c1", BASE_TS + 3, 500.0))  # big spike
    assert v[IDX["amount_zscore"]] > 0


def test_zscore_sign_negative_below_history():
    fe = FeatureEngineer()
    fe.update(_txn("c1", BASE_TS, 500.0))
    fe.update(_txn("c1", BASE_TS + 1, 520.0))
    fe.update(_txn("c1", BASE_TS + 2, 480.0))
    v = fe.update(_txn("c1", BASE_TS + 3, 10.0))  # below history
    assert v[IDX["amount_zscore"]] < 0


def test_odd_hour_flag():
    fe = FeatureEngineer()
    # day boundary is a multiple of DAY; hour 2 -> odd-hour
    day_start = BASE_TS - (BASE_TS % DAY)
    odd = fe.update(_txn("c_odd", day_start + 2 * 3600, 10.0))
    assert odd[IDX["odd_hour"]] == 1.0
    normal = fe.update(_txn("c_norm", day_start + 14 * 3600, 10.0))
    assert normal[IDX["odd_hour"]] == 0.0


def test_geo_jump_uses_haversine():
    fe = FeatureEngineer()
    fe.update(_txn("c1", BASE_TS, 10.0, lat=40.7128, lon=-74.0060))  # NY
    v = fe.update(_txn("c1", BASE_TS + 60, 10.0, lat=34.0522, lon=-118.2437))  # LA
    expected = haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
    assert abs(v[IDX["geo_jump_km"]] - expected) < 1e-6
    assert v[IDX["geo_jump_km"]] > 3000  # NY->LA is ~3935 km


def test_per_card_state_is_isolated():
    fe = FeatureEngineer()
    fe.update(_txn("a", BASE_TS, 10.0))
    v = fe.update(_txn("b", BASE_TS + 1, 10.0))
    # card b's first txn should still show sentinel, unaffected by card a
    assert v[IDX["time_since_last_s"]] == -1.0


def test_batch_equals_streaming_parity():
    rows = [_txn(f"c{i % 3}", BASE_TS + i * 120, 20.0 + i) for i in range(60)]
    batch = transform_batch(rows)
    fe = FeatureEngineer()
    online = np.vstack([fe.update(r) for r in rows])
    assert np.allclose(batch, online)


def test_haversine_zero_distance():
    assert haversine_km(10.0, 20.0, 10.0, 20.0) == 0.0
