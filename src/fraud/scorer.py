"""Streaming scorer -- the local, no-Java demo (``make demo``).

Consumes the synthetic transaction generator micro-batch by micro-batch, engineers
features online with ``FeatureEngineer`` (the exact code the Databricks job uses),
scores each transaction with the trained model, and raises an alert whenever the
fraud probability clears the decision threshold. It tracks precision and recall
against the injected labels as the stream flows and prints a running + final
summary.

This mirrors the Spark Structured Streaming job in ``streaming_job.py`` one-for-one,
minus the cluster -- same features, same model, same thresholding.

Run as a module:  ``PYTHONPATH=src python3 -m fraud.scorer``
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional

import numpy as np

from fraud.features import FeatureEngineer
from fraud.generate_stream import stream_transactions
from fraud.model import DEFAULT_MODEL, load_model


@dataclass
class Alert:
    txn_id: str
    card_id: str
    score: float
    amount: float
    is_fraud: int  # ground-truth label (available because the stream is synthetic)


def micro_batches(stream: Iterable[dict], size: int) -> Iterator[List[dict]]:
    """Group an iterable stream into fixed-size micro-batches."""
    batch: List[dict] = []
    for txn in stream:
        batch.append(txn)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


class StreamScorer:
    """Holds the model + per-card feature state across micro-batches."""

    def __init__(self, model_bundle: dict) -> None:
        self.model = model_bundle["model"]
        self.threshold = float(model_bundle.get("threshold", 0.5))
        self.fe = FeatureEngineer()
        # Confusion-matrix accumulators against ground-truth labels.
        self.tp = self.fp = self.tn = self.fn = 0

    def score_batch(self, batch: List[dict]) -> List[Alert]:
        """Feature-engineer + score one micro-batch, return raised alerts."""
        X = np.vstack([self.fe.update(t) for t in batch])
        proba = self.model.predict_proba(X)[:, 1]
        alerts: List[Alert] = []
        for txn, p in zip(batch, proba):
            flagged = p >= self.threshold
            label = int(txn["is_fraud"])
            if flagged and label == 1:
                self.tp += 1
            elif flagged and label == 0:
                self.fp += 1
            elif not flagged and label == 1:
                self.fn += 1
            else:
                self.tn += 1
            if flagged:
                alerts.append(
                    Alert(
                        txn_id=txn["txn_id"],
                        card_id=txn["card_id"],
                        score=float(p),
                        amount=float(txn["amount"]),
                        is_fraud=label,
                    )
                )
        return alerts

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0


def run_demo(
    n: int = 20_000,
    seed: int = 11,
    batch_size: int = 500,
    model_path: str = DEFAULT_MODEL,
    max_alerts_shown: int = 10,
) -> dict:
    """Run the simulated streaming demo and return final metrics."""
    bundle = load_model(model_path)
    scorer = StreamScorer(bundle)
    stream = stream_transactions(n=n, seed=seed)

    total_alerts = 0
    shown = 0
    print(f"Scoring a simulated stream of {n} transactions "
          f"(batch_size={batch_size}, threshold={scorer.threshold})...\n")

    for bi, batch in enumerate(micro_batches(stream, batch_size)):
        alerts = scorer.score_batch(batch)
        total_alerts += len(alerts)
        for a in alerts:
            if shown < max_alerts_shown:
                tag = "TRUE-FRAUD " if a.is_fraud else "false-alarm"
                print(
                    f"  ALERT [{tag}] card={a.card_id} txn={a.txn_id} "
                    f"amount=${a.amount:>8.2f} score={a.score:.3f}"
                )
                shown += 1
        if (bi + 1) % 8 == 0:
            print(
                f"  ...after {(bi + 1) * batch_size} txns: "
                f"precision={scorer.precision:.3f} recall={scorer.recall:.3f} "
                f"alerts={total_alerts}"
            )

    print("\n=== Stream scoring summary ===")
    print(f"  Transactions scored: {scorer.tp + scorer.fp + scorer.tn + scorer.fn}")
    print(f"  Alerts raised:       {total_alerts}")
    print(f"  True positives:      {scorer.tp}")
    print(f"  False positives:     {scorer.fp}")
    print(f"  False negatives:     {scorer.fn}")
    print(f"  Precision:           {scorer.precision:.4f}")
    print(f"  Recall:              {scorer.recall:.4f}")

    return {
        "alerts": total_alerts,
        "tp": scorer.tp,
        "fp": scorer.fp,
        "fn": scorer.fn,
        "tn": scorer.tn,
        "precision": scorer.precision,
        "recall": scorer.recall,
    }


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the simulated streaming scorer demo.")
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--model", default=DEFAULT_MODEL)
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> None:
    args = _parse_args(argv)
    run_demo(
        n=args.n,
        seed=args.seed,
        batch_size=args.batch_size,
        model_path=args.model,
    )


if __name__ == "__main__":
    main()
