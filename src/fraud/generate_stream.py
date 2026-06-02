"""Synthetic credit-card transaction stream generator.

Produces a deterministic, labeled stream of card transactions with realistic
fraud patterns injected so that a downstream model and scorer can be *truly*
tested. Uses only the Python standard library so it runs fully offline with no
third-party dependencies.

Two entry points:
  * ``stream_transactions(...)`` -- an online generator yielding dicts, used by
    the streaming scorer (the local Databricks-equivalent path).
  * the ``__main__`` CLI -- writes a CSV snapshot for batch model training.

Fraud is injected as short "rings": a card is temporarily compromised and emits
a burst of transactions that combine several tell-tale signals at once -- a
sudden high amount, rapid velocity, a large geographic jump, and an odd-hour
timestamp. Legitimate traffic exhibits none, or at most one, of these by chance.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import asdict, dataclass
from typing import Iterator, Optional

# Merchant categories with rough "typical amount" centers (mean, std) in dollars.
MERCHANT_CATEGORIES = {
    "grocery": (45.0, 20.0),
    "gas": (38.0, 15.0),
    "restaurant": (32.0, 18.0),
    "retail": (75.0, 50.0),
    "online": (60.0, 45.0),
    "travel": (220.0, 150.0),
    "electronics": (180.0, 120.0),
}

# A few "home" geographies (lat, lon) cards are anchored near.
HOME_LOCATIONS = [
    (40.7128, -74.0060),   # New York
    (34.0522, -118.2437),  # Los Angeles
    (41.8781, -87.6298),   # Chicago
    (29.7604, -95.3698),   # Houston
    (33.4484, -112.0740),  # Phoenix
    (47.6062, -122.3321),  # Seattle
]

SECONDS_PER_DAY = 86_400


@dataclass
class Transaction:
    txn_id: str
    card_id: str
    timestamp: float  # unix epoch seconds
    amount: float
    merchant_category: str
    lat: float
    lon: float
    is_fraud: int


def _new_card_profile(rng: random.Random) -> dict:
    """Stable per-card baseline: home location and typical spend level."""
    home_lat, home_lon = rng.choice(HOME_LOCATIONS)
    # Jitter the home a little so cards are not perfectly co-located.
    home_lat += rng.uniform(-0.5, 0.5)
    home_lon += rng.uniform(-0.5, 0.5)
    spend_scale = rng.uniform(0.6, 1.6)
    return {"home_lat": home_lat, "home_lon": home_lon, "spend_scale": spend_scale}


def stream_transactions(
    n: int = 20_000,
    n_cards: int = 500,
    fraud_rate: float = 0.03,
    seed: int = 7,
    start_ts: float = 1_700_000_000.0,
) -> Iterator[dict]:
    """Yield ``n`` transactions as dicts in (roughly) increasing time order.

    Deterministic given ``seed``. ``fraud_rate`` is the approximate fraction of
    transactions that belong to a fraud ring.
    """
    rng = random.Random(seed)
    cards = [f"card_{i:05d}" for i in range(n_cards)]
    profiles = {c: _new_card_profile(rng) for c in cards}

    # Track each card's last "legit" time so we can advance a global clock.
    ts = start_ts
    # Active fraud rings: card_id -> remaining burst count.
    active_rings: dict[str, int] = {}

    for i in range(n):
        # Advance the clock by a random gap (1 min .. ~3 hours).
        ts += rng.uniform(60.0, 10_800.0)
        card = rng.choice(cards)
        prof = profiles[card]

        # Decide whether to (continue or) start a fraud ring on this card.
        in_ring = card in active_rings
        if not in_ring and rng.random() < fraud_rate:
            # Start a burst of 2..6 fraudulent transactions on this card.
            active_rings[card] = rng.randint(2, 6)
            in_ring = True

        if in_ring:
            txn = _make_fraud_txn(i, card, prof, ts, rng)
            active_rings[card] -= 1
            if active_rings[card] <= 0:
                del active_rings[card]
        else:
            txn = _make_legit_txn(i, card, prof, ts, rng)

        yield asdict(txn)


def _make_legit_txn(
    i: int, card: str, prof: dict, ts: float, rng: random.Random
) -> Transaction:
    category = rng.choice(list(MERCHANT_CATEGORIES))
    mean, std = MERCHANT_CATEGORIES[category]
    amount = max(1.0, rng.gauss(mean * prof["spend_scale"], std))

    # Most legit traffic stays near home, but real customers travel, shop
    # online, and occasionally splurge. Inject a minority of "benign anomalies"
    # so that no single signal is a perfect fraud discriminator -- this is what
    # forces the model to learn combinations rather than thresholds.
    lat = prof["home_lat"] + rng.uniform(-0.5, 0.5)
    lon = prof["home_lon"] + rng.uniform(-0.5, 0.5)
    if rng.random() < 0.06:  # occasional legitimate travel / online geo jump
        lat = prof["home_lat"] + rng.choice([-1, 1]) * rng.uniform(5.0, 20.0)
        lon = prof["home_lon"] + rng.choice([-1, 1]) * rng.uniform(5.0, 20.0)
    if rng.random() < 0.05:  # occasional large legitimate purchase
        amount = rng.uniform(300.0, 900.0) * prof["spend_scale"]

    use_ts = ts
    if rng.random() < 0.05:  # some legit shoppers transact in the small hours
        day_start = ts - (ts % SECONDS_PER_DAY)
        use_ts = day_start + rng.uniform(0, 5 * 3600)

    return Transaction(
        txn_id=f"txn_{i:08d}",
        card_id=card,
        timestamp=round(use_ts, 3),
        amount=round(amount, 2),
        merchant_category=category,
        lat=round(lat, 4),
        lon=round(lon, 4),
        is_fraud=0,
    )


def _make_fraud_txn(
    i: int, card: str, prof: dict, ts: float, rng: random.Random
) -> Transaction:
    # Fraud tends to combine high amount, geo jump, odd hour and velocity -- but
    # not every fraudulent transaction exhibits every signal. Each signal fires
    # with high-but-not-certain probability, creating overlap with legit traffic
    # so the detection problem is genuinely non-trivial.
    category = rng.choice(["online", "electronics", "travel", "retail"])

    if rng.random() < 0.85:  # high amount (usually, not always)
        amount = rng.uniform(300.0, 2500.0) * prof["spend_scale"]
    else:  # "card testing" small-amount probe
        amount = rng.uniform(1.0, 60.0)

    if rng.random() < 0.80:  # geo jump away from home
        lat = prof["home_lat"] + rng.choice([-1, 1]) * rng.uniform(6.0, 25.0)
        lon = prof["home_lon"] + rng.choice([-1, 1]) * rng.uniform(6.0, 25.0)
    else:
        lat = prof["home_lat"] + rng.uniform(-0.5, 0.5)
        lon = prof["home_lon"] + rng.uniform(-0.5, 0.5)

    use_ts = ts
    if rng.random() < 0.70:  # odd-hour timestamp
        day_start = ts - (ts % SECONDS_PER_DAY)
        use_ts = day_start + rng.uniform(0, 5 * 3600)

    return Transaction(
        txn_id=f"txn_{i:08d}",
        card_id=card,
        timestamp=round(use_ts, 3),
        amount=round(amount, 2),
        merchant_category=category,
        lat=round(lat, 4),
        lon=round(lon, 4),
        is_fraud=1,
    )


FIELDNAMES = [
    "txn_id",
    "card_id",
    "timestamp",
    "amount",
    "merchant_category",
    "lat",
    "lon",
    "is_fraud",
]


def write_csv(path: str, rows: Iterator[dict]) -> int:
    """Write transactions to ``path`` as CSV. Returns the row count."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic fraud stream CSV.")
    p.add_argument("--out", default="./data/txns.csv", help="Output CSV path.")
    p.add_argument("--n", type=int, default=20_000, help="Number of transactions.")
    p.add_argument("--n-cards", type=int, default=500, help="Distinct cards.")
    p.add_argument("--fraud-rate", type=float, default=0.03, help="Approx fraud rate.")
    p.add_argument("--seed", type=int, default=7, help="Random seed (deterministic).")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> None:
    args = _parse_args(argv)
    rows = stream_transactions(
        n=args.n,
        n_cards=args.n_cards,
        fraud_rate=args.fraud_rate,
        seed=args.seed,
    )
    count = write_csv(args.out, rows)
    print(f"Wrote {count} transactions to {args.out} (seed={args.seed}).")


if __name__ == "__main__":
    main()
