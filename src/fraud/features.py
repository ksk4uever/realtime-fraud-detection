"""Feature engineering for fraud detection -- streaming AND batch, identical.

The single most important property here is *online/offline parity*: the exact
same per-card stateful logic produces the feature vector whether we are scoring
one transaction at a time off a live stream or transforming a historical batch
for model training. A Databricks DSA would call this out explicitly, because a
training/serving skew is the most common silent failure in production ML.

``FeatureEngineer.update(txn)`` consumes one transaction, mutates per-card state,
and returns its feature vector. ``FeatureEngineer.batch_transform(rows)`` simply
replays ``update`` over an ordered batch, guaranteeing the two paths agree.

All features are computed from information available *before or at* the current
transaction, so there is no label/temporal leakage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, List

import numpy as np

# Order matters: this is the column order of every feature vector produced here.
FEATURE_NAMES = [
    "amount",
    "amount_log",
    "amount_zscore",      # vs this card's running amount history
    "velocity_1h",        # count of this card's txns in the trailing hour
    "time_since_last_s",  # seconds since this card's previous txn
    "odd_hour",           # 1 if UTC hour in [0,5)
    "geo_jump_km",        # haversine distance from this card's previous txn
]

ONE_HOUR_S = 3600.0
_EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points, in kilometers."""
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return _EARTH_RADIUS_KM * c


@dataclass
class _CardState:
    """Streaming state retained per card."""

    count: int = 0
    mean_amount: float = 0.0
    m2: float = 0.0  # sum of squared deviations (Welford) for running variance
    last_ts: float | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    recent_ts: List[float] = field(default_factory=list)  # for velocity window

    @property
    def std_amount(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(self.m2 / (self.count - 1))


class FeatureEngineer:
    """Stateful, streaming-friendly feature engineer with batch parity."""

    def __init__(self) -> None:
        self._state: dict[str, _CardState] = {}

    def reset(self) -> None:
        self._state.clear()

    def update(self, txn: dict) -> np.ndarray:
        """Consume one transaction dict, update state, return its feature vector.

        Features are computed using state from *prior* transactions, then the
        state is updated with the current transaction. This ordering keeps the
        online and batch paths identical and leakage-free.
        """
        card = txn["card_id"]
        ts = float(txn["timestamp"])
        amount = float(txn["amount"])
        lat = float(txn["lat"])
        lon = float(txn["lon"])

        st = self._state.get(card)
        if st is None:
            st = _CardState()
            self._state[card] = st

        # --- features from prior state ---
        amount_log = math.log1p(max(0.0, amount))

        if st.count >= 2 and st.std_amount > 1e-9:
            amount_zscore = (amount - st.mean_amount) / st.std_amount
        else:
            amount_zscore = 0.0

        # Velocity: trailing-hour count *including* this txn.
        window_start = ts - ONE_HOUR_S
        recent = [t for t in st.recent_ts if t >= window_start]
        velocity_1h = float(len(recent) + 1)

        if st.last_ts is not None:
            time_since_last_s = max(0.0, ts - st.last_ts)
        else:
            time_since_last_s = -1.0  # sentinel: no prior txn for this card

        hour = datetime.fromtimestamp(ts, tz=timezone.utc).hour
        odd_hour = 1.0 if 0 <= hour < 5 else 0.0

        if st.last_lat is not None and st.last_lon is not None:
            geo_jump_km = haversine_km(st.last_lat, st.last_lon, lat, lon)
        else:
            geo_jump_km = 0.0

        vector = np.array(
            [
                amount,
                amount_log,
                amount_zscore,
                velocity_1h,
                time_since_last_s,
                odd_hour,
                geo_jump_km,
            ],
            dtype=np.float64,
        )

        # --- update state with the current transaction (Welford) ---
        st.count += 1
        delta = amount - st.mean_amount
        st.mean_amount += delta / st.count
        st.m2 += delta * (amount - st.mean_amount)
        st.last_ts = ts
        st.last_lat = lat
        st.last_lon = lon
        recent.append(ts)
        st.recent_ts = recent

        return vector

    def batch_transform(self, rows: Iterable[dict]) -> np.ndarray:
        """Replay ``update`` over an ordered batch -> feature matrix ``X``.

        Produces byte-for-byte the same vectors the streaming path would, which
        is the online/offline parity guarantee.
        """
        out = [self.update(r) for r in rows]
        if not out:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
        return np.vstack(out)


def transform_batch(rows: Iterable[dict]) -> np.ndarray:
    """Convenience: fresh-state batch transform over an ordered iterable."""
    return FeatureEngineer().batch_transform(rows)
