"""Simple reference models, used to show what each part of the production model adds."""

from __future__ import annotations

import pandas as pd


class GlobalPopularity:
    """Same 5 best-sellers for everybody."""
    name = "Global popularity"

    def fit(self, tx, clients, stocks):
        self.top = tx["ProductID"].value_counts().index.tolist()
        return self

    def recommend(self, client_ids, k=5, as_of=None):
        return {cid: self.top[:k] for cid in client_ids}


class CountryPopularity:
    """Best-sellers of the client's country (store country of the sales)."""
    name = "Country popularity"

    def fit(self, tx, clients, stocks):
        self.global_top = tx["ProductID"].value_counts().index.tolist()
        self.client_country = dict(zip(clients["ClientID"], clients["ClientCountry"]))
        self.top_by_country = {
            c: g["ProductID"].value_counts().head(50).index.tolist()
            for c, g in tx.groupby("StoreCountry")
        }
        return self

    def recommend(self, client_ids, k=5, as_of=None):
        out = {}
        for cid in client_ids:
            top = self.top_by_country.get(self.client_country.get(cid), self.global_top)
            out[cid] = (top + [p for p in self.global_top[:k] if p not in top])[:k]
        return out
