"""Production model: recency-weighted repeat purchases + item-item co-purchase
+ soft stock boost.

For a client c and a candidate product p:

    w(p)      = sum over c's purchases of p of 0.5 ** (days_ago / half_life)
    s(p, n)   = #clients who bought p and n / #clients who bought p
    score(p)  = repeat_weight * w(p) + cooc_weight * sum_q w(q) * s(q, p)
    score(p) *= stock_boost   if p is in stock in c's country

Top-k by score, padded with the most popular products if needed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from .data import WHOLESALE_DISTINCT_PRODUCT_CAP, retail_transactions

BEST_CONFIG = dict(repeat_weight=1.0, cooc_weight=0.5, half_life_days=30, stock_boost=1.15)


class CoPurchaseRecommender:
    name = "Repeat + co-purchase + stock (production)"

    def __init__(self, repeat_weight=1.0, cooc_weight=0.5, half_life_days=30,
                 stock_boost=1.15, top_n_neighbors=30, popularity_pool=200,
                 wholesale_cap=WHOLESALE_DISTINCT_PRODUCT_CAP):
        self.repeat_weight = repeat_weight
        self.cooc_weight = cooc_weight
        self.half_life_days = half_life_days
        self.stock_boost = stock_boost
        self.top_n_neighbors = top_n_neighbors
        self.popularity_pool = popularity_pool
        self.wholesale_cap = wholesale_cap

    # ------------------------------------------------------------------ fit
    def fit(self, tx: pd.DataFrame, clients: pd.DataFrame, stocks: pd.DataFrame):
        self.client_country = dict(zip(clients["ClientID"], clients["ClientCountry"]))
        self.stock_pos = set(zip(stocks["StoreCountry"], stocks["ProductID"]))
        self.overall_top = tx["ProductID"].value_counts().head(self.popularity_pool).index.tolist()

        h = tx[["ClientID", "ProductID", "SaleTransactionDate"]].sort_values("ClientID")
        cids = h["ClientID"].to_numpy()
        starts = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1]])
        ends = np.r_[starts[1:], len(cids)]
        pids = h["ProductID"].to_numpy()
        dates = h["SaleTransactionDate"].to_numpy()
        self.history = {cids[s]: (pids[s:e], dates[s:e]) for s, e in zip(starts, ends)}

        self.top_neighbors = self._co_purchase_neighbors(tx)
        return self

    def _co_purchase_neighbors(self, tx):
        baskets = (retail_transactions(tx, self.wholesale_cap)
                   .groupby("ClientID")["ProductID"].apply(lambda s: sorted(set(s))))
        item_count, co_count = Counter(), Counter()
        for basket in baskets:
            item_count.update(basket)
            if len(basket) >= 2:
                co_count.update(combinations(basket, 2))

        scores = defaultdict(dict)
        for (a, b), cnt in co_count.items():
            scores[a][b] = cnt / item_count[a]
            scores[b][a] = cnt / item_count[b]
        return {item: sorted(n.items(), key=lambda x: -x[1])[: self.top_n_neighbors]
                for item, n in scores.items()}

    # ------------------------------------------------------------ recommend
    def recommend_one(self, client_id, k=5, as_of=None):
        hist = self.history.get(client_id)
        if hist is None:
            return self.overall_top[:k]
        pids, dates = hist
        ref = np.datetime64(as_of) if as_of is not None else dates.max()
        days_ago = (ref - dates) / np.timedelta64(1, "D")
        keep = days_ago >= 0
        if not keep.any():
            return self.overall_top[:k]

        weight = defaultdict(float)
        for pid, d in zip(pids[keep], days_ago[keep]):
            weight[pid] += 0.5 ** (d / self.half_life_days)

        scores = defaultdict(float)
        for pid, w in weight.items():
            scores[pid] += self.repeat_weight * w
            if self.cooc_weight:
                for neigh, s in self.top_neighbors.get(pid, ()):
                    scores[neigh] += self.cooc_weight * w * s

        country = self.client_country.get(client_id)
        if country is not None and self.stock_boost != 1.0:
            for pid in scores:
                if (country, pid) in self.stock_pos:
                    scores[pid] *= self.stock_boost

        ranked = [p for p, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]
        for pid in self.overall_top:
            if len(ranked) >= k:
                break
            if pid not in ranked:
                ranked.append(pid)
        return ranked[:k]

    def recommend(self, client_ids, k=5, as_of=None):
        return {cid: self.recommend_one(cid, k, as_of) for cid in client_ids}
