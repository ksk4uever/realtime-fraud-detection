"""Train and persist the fraud-detection classifier.

Reads the labeled CSV snapshot, engineers features with the *same*
``FeatureEngineer`` used online, fits a gradient-boosted tree, holds out a test
split, and reports AUC / precision / recall. The model is saved to
``./models/fraud.pkl`` for the scorer and the Databricks path to load.

Run as a module:  ``PYTHONPATH=src python3 -m fraud.model``
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import List, Optional

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from fraud.features import FEATURE_NAMES, FeatureEngineer

DEFAULT_DATA = "./data/txns.csv"
DEFAULT_MODEL = "./models/fraud.pkl"


def load_rows(path: str) -> List[dict]:
    """Load the CSV into a list of typed dicts, ordered by file order."""
    rows: List[dict] = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    "txn_id": r["txn_id"],
                    "card_id": r["card_id"],
                    "timestamp": float(r["timestamp"]),
                    "amount": float(r["amount"]),
                    "merchant_category": r["merchant_category"],
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "is_fraud": int(r["is_fraud"]),
                }
            )
    return rows


def build_xy(rows: List[dict]) -> tuple:
    """Engineer features (streaming-parity) and extract labels."""
    fe = FeatureEngineer()
    X = fe.batch_transform(rows)
    y = np.array([r["is_fraud"] for r in rows], dtype=np.int64)
    return X, y


def train(
    data_path: str = DEFAULT_DATA,
    model_path: str = DEFAULT_MODEL,
    seed: int = 42,
) -> dict:
    """Train the classifier and return a metrics dict.

    Returns keys: auc, precision, recall, n_train, n_test, threshold.
    """
    rows = load_rows(data_path)
    X, y = build_xy(rows)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    clf = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, proba))

    threshold = 0.5
    preds = (proba >= threshold).astype(int)
    precision, recall, _, _ = precision_recall_fscore_support(
        y_test, preds, average="binary", zero_division=0
    )

    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    joblib.dump(
        {"model": clf, "feature_names": FEATURE_NAMES, "threshold": threshold},
        model_path,
    )

    return {
        "auc": auc,
        "precision": float(precision),
        "recall": float(recall),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "threshold": threshold,
        "model_path": model_path,
    }


def load_model(model_path: str = DEFAULT_MODEL) -> dict:
    """Load the persisted model bundle (model + feature_names + threshold)."""
    return joblib.load(model_path)


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the fraud model.")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> None:
    args = _parse_args(argv)
    metrics = train(args.data, args.model, args.seed)
    print("Fraud model trained.")
    print(f"  AUC:        {metrics['auc']:.4f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  n_train:    {metrics['n_train']}")
    print(f"  n_test:     {metrics['n_test']}")
    print(f"  Saved to:   {metrics['model_path']}")


if __name__ == "__main__":
    main()
