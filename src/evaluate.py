"""Offline evaluation, calibrated on the real leaderboard.

Protocol: train on everything before (last date - 14 days), then check, for clients
who bought something in the final 14-day window, whether their top-5 list contains
at least one of the products they actually bought (Hit@5). The 14-day horizon is
the one that reproduced the leaderboard score; a 90-day guess did not.

Usage:
    python -m src.evaluate                 # all models, writes results/metrics.csv
    python -m src.evaluate --skip-pagerank # faster
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from .baselines import CountryPopularity, GlobalPopularity
from .data import load_data
from .heuristic import BEST_CONFIG, CoPurchaseRecommender
from .pagerank import PersonalizedPageRank

HORIZON_DAYS = 14
N_EVAL_CLIENTS = 6000
SEED = 0


def temporal_split(tx, horizon_days=HORIZON_DAYS):
    cutoff = tx["SaleTransactionDate"].max() - pd.Timedelta(days=horizon_days)
    train = tx[tx["SaleTransactionDate"] < cutoff]
    future = tx[tx["SaleTransactionDate"] >= cutoff]
    truth = future.groupby("ClientID")["ProductID"].apply(set)
    return train, truth, cutoff


def sample_clients(truth, n=N_EVAL_CLIENTS, seed=SEED):
    rng = np.random.default_rng(seed)
    eligible = list(truth.index)
    return list(rng.choice(eligible, size=min(n, len(eligible)), replace=False))


def hit_at_k(preds, truth, clients):
    return np.array([1.0 if truth[c] & set(preds[c]) else 0.0 for c in clients])


def bootstrap_ci(hits, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    means = rng.choice(hits, size=(n_boot, len(hits)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def model_zoo(include_pagerank=True):
    models = [
        GlobalPopularity(),
        CountryPopularity(),
        _named(CoPurchaseRecommender(cooc_weight=0.0, stock_boost=1.0), "Repeat purchases only"),
        _named(CoPurchaseRecommender(stock_boost=1.0), "Repeat + co-purchase"),
        CoPurchaseRecommender(**BEST_CONFIG),
    ]
    if include_pagerank:
        models.append(PersonalizedPageRank())
    return models


def _named(model, name):
    model.name = name
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--skip-pagerank", action="store_true")
    ap.add_argument("--only", default=None, help="evaluate only models whose name contains this")
    ap.add_argument("--out", default="results/metrics.csv")
    args = ap.parse_args()

    tx, clients, _products, stocks, _stores = load_data(args.data_dir)
    train, truth, cutoff = temporal_split(tx)
    eval_clients = sample_clients(truth)
    seg = dict(zip(clients["ClientID"], clients["ClientSegment"]))
    print(f"train: {len(train):,} tx before {cutoff.date()} | "
          f"{len(truth):,} clients buy in the last {HORIZON_DAYS} days | evaluating {len(eval_clients):,}")

    rows, per_client = [], {}
    for model in model_zoo(not args.skip_pagerank):
        if args.only and args.only.lower() not in model.name.lower():
            continue
        t0 = time.time()
        model.fit(train, clients, stocks)
        preds = model.recommend(eval_clients, k=5, as_of=cutoff)
        hits = hit_at_k(preds, truth, eval_clients)
        lo, hi = bootstrap_ci(hits)
        per_client[model.name] = hits
        rows.append(dict(model=model.name, hit_at_5=hits.mean(), ci_low=lo, ci_high=hi,
                         seconds=round(time.time() - t0, 1)))
        print(f"{model.name:45s} Hit@5 = {hits.mean():.4f}  [{lo:.4f}, {hi:.4f}]  "
              f"({time.time() - t0:.0f}s)")

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    if CoPurchaseRecommender.name not in per_client:
        return

    best = CoPurchaseRecommender.name
    by_seg = (pd.DataFrame({"segment": [seg.get(c, "UNKNOWN") for c in eval_clients],
                            "hit": per_client[best]})
              .groupby("segment")["hit"].agg(["mean", "size"]).reset_index())
    by_seg.columns = ["segment", "hit_at_5", "n_clients"]
    by_seg.to_csv("results/hit_by_segment.csv", index=False)
    print(by_seg.to_string(index=False))


if __name__ == "__main__":
    main()
