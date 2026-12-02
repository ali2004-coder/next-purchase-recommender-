"""Personalized PageRank (random walk with restart) on a product-product graph.

Graph: R[p, c] = number of purchases of product p by retail client c.
    P2C = row-normalize(R), C2P = row-normalize(R^T), M = P2C @ C2P
M is a row-stochastic "product -> a client who bought it -> another product that
client bought" transition matrix; repeat purchases show up as diagonal mass.

For each client the restart distribution w is their recency-weighted history:
    pi_{t+1} = (1 - alpha) * M^T pi_t + alpha * w
A soft stock boost is applied to the converged scores before ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import WHOLESALE_DISTINCT_PRODUCT_CAP, retail_transactions


def _row_normalize(mat):
    sums = np.asarray(mat.sum(axis=1)).ravel()
    sums[sums == 0] = 1.0
    return sp.diags(1.0 / sums) @ mat


class PersonalizedPageRank:
    name = "Personalized PageRank"

    def __init__(self, alpha=0.30, n_iter=30, half_life_days=30, stock_boost=1.15,
                 batch_size=500, wholesale_cap=WHOLESALE_DISTINCT_PRODUCT_CAP):
        self.alpha = alpha
        self.n_iter = n_iter
        self.half_life_days = half_life_days
        self.stock_boost = stock_boost
        self.batch_size = batch_size
        self.wholesale_cap = wholesale_cap

    def fit(self, tx, clients, stocks):
        self.products = np.sort(tx["ProductID"].unique())
        self.pid_to_idx = {p: i for i, p in enumerate(self.products)}
        self.overall_top = tx["ProductID"].value_counts().index.tolist()
        self.client_country = dict(zip(clients["ClientID"], clients["ClientCountry"]))

        retail = retail_transactions(tx, self.wholesale_cap)
        clients_g = np.sort(retail["ClientID"].unique())
        cid_to_idx = {c: i for i, c in enumerate(clients_g)}
        counts = retail.groupby(["ProductID", "ClientID"]).size().reset_index(name="w")
        R = sp.csr_matrix(
            (counts["w"].to_numpy(float),
             (counts["ProductID"].map(self.pid_to_idx).to_numpy(),
              counts["ClientID"].map(cid_to_idx).to_numpy())),
            shape=(len(self.products), len(clients_g)),
        )
        M = (_row_normalize(R) @ _row_normalize(R.T.tocsr())).tocsr()
        self.Mt = M.T.tocsr().astype(np.float32)

        self.stock_mask = {
            c: np.isin(self.products, g["ProductID"].to_numpy())
            for c, g in stocks.groupby("StoreCountry")
        }
        h = tx[["ClientID", "ProductID", "SaleTransactionDate"]]
        self.history = {cid: g for cid, g in h.groupby("ClientID")}
        return self

    def _seed(self, client_id, as_of):
        g = self.history.get(client_id)
        if g is None:
            return None
        ref = as_of if as_of is not None else g["SaleTransactionDate"].max()
        days = (ref - g["SaleTransactionDate"]).dt.days.to_numpy()
        keep = days >= 0
        if not keep.any():
            return None
        idx = g["ProductID"].map(self.pid_to_idx).to_numpy()[keep]
        w = 0.5 ** (days[keep] / self.half_life_days)
        ok = ~pd.isna(idx)
        if not ok.any():
            return None
        v = np.bincount(idx[ok].astype(int), weights=w[ok], minlength=len(self.products))
        return v / v.sum()

    def recommend(self, client_ids, k=5, as_of=None):
        client_ids = list(client_ids)
        out = {}
        for start in range(0, len(client_ids), self.batch_size):
            batch = client_ids[start:start + self.batch_size]
            seeds, have = [], []
            for cid in batch:
                s = self._seed(cid, as_of)
                if s is None:
                    out[cid] = self.overall_top[:k]
                else:
                    seeds.append(s.astype(np.float32))
                    have.append(cid)
            if not have:
                continue
            W0 = np.stack(seeds, axis=1)
            Pi = W0.copy()
            for _ in range(self.n_iter):
                Pi = (1 - self.alpha) * (self.Mt @ Pi) + self.alpha * W0
            for j, cid in enumerate(have):
                scores = Pi[:, j]
                mask = self.stock_mask.get(self.client_country.get(cid))
                if mask is not None:
                    scores = scores * np.where(mask, self.stock_boost, 1.0)
                top = np.argpartition(-scores, k)[:k]
                top = top[np.argsort(-scores[top])]
                preds = [self.products[i] for i in top if scores[i] > 0]
                for p in self.overall_top:
                    if len(preds) >= k:
                        break
                    if p not in preds:
                        preds.append(p)
                out[cid] = preds[:k]
        return out
