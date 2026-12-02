"""Fits the production model on all history and writes the submission files.

    python -m src.make_submission            # outputs/submission_validation.csv
    python -m src.make_submission --final    # also the one-shot final submission
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from .data import load_data
from .heuristic import BEST_CONFIG, CoPurchaseRecommender

ITEM_COLS = [f"item_{i}" for i in range(1, 6)]


def build_submission(model, client_ids, key, products):
    preds = model.recommend(client_ids, k=5)
    sub = pd.DataFrame([[cid, *preds[cid], key] for cid in client_ids],
                       columns=["ClientID", *ITEM_COLS, "KEY"])
    # sanity checks: 5 distinct, existing products for every client
    assert all(sub[ITEM_COLS].nunique(axis=1) == 5), "duplicate item in a row"
    assert sub[ITEM_COLS].isin(set(products["ProductID"])).all().all(), "unknown product"
    assert sub["ClientID"].nunique() == len(client_ids)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    tx, clients, products, stocks, _ = load_data(args.data_dir)
    model = CoPurchaseRecommender(**BEST_CONFIG).fit(tx, clients, stocks)
    os.makedirs("outputs", exist_ok=True)

    targets = [("test_clients_validation.csv", "Validation")]
    if args.final:
        targets.append(("test_clients_final.csv", "Final"))
    for fname, key in targets:
        ids = pd.read_csv(os.path.join(args.data_dir, fname))["ClientID"].tolist()
        sub = build_submission(model, ids, key, products)
        out = f"outputs/submission_{key.lower()}.csv"
        sub.to_csv(out, index=False)
        print(f"{key}: {len(sub)} clients -> {out} (all checks passed)")


if __name__ == "__main__":
    main()
