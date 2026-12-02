"""Data loading and cleaning for the Next Purchase challenge."""

from __future__ import annotations

import glob
import os

import pandas as pd

# One account bought ~2,990 distinct products (44k transaction rows): a wholesale/B2B
# account, not a retail client. It is removed everywhere.
OUTLIER_CLIENT_ID = 784139077380372687

# Clients with more distinct products than this are kept for their own recommendations
# but excluded from the co-purchase statistics (bulk buying is not a "people who bought
# A also bought B" signal).
WHOLESALE_DISTINCT_PRODUCT_CAP = 50


def _load_transactions(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "transactions.csv")
    if not os.path.exists(path):
        parts = sorted(glob.glob(os.path.join(data_dir, "transactions_part*.csv")))
        if not parts:
            raise FileNotFoundError(
                f"No transactions.csv or transactions_part*.csv in {data_dir}. "
                "See data/README.md."
            )
        pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["SaleTransactionDate"])


def load_data(data_dir: str = "data"):
    """Returns (tx, clients, products, stocks, stores).

    tx is cleaned (outlier account removed) and enriched with the product Category
    and the StoreCountry of each sale.
    """
    tx = _load_transactions(data_dir)
    clients = pd.read_csv(os.path.join(data_dir, "clients.csv"))
    products = pd.read_csv(os.path.join(data_dir, "products.csv"))
    stocks = pd.read_csv(os.path.join(data_dir, "stocks.csv"))
    stores = pd.read_csv(os.path.join(data_dir, "stores.csv"))

    tx = tx[tx["ClientID"] != OUTLIER_CLIENT_ID].copy()
    if tx["SaleTransactionDate"].dt.tz is not None:  # all dates are UTC midnight
        tx["SaleTransactionDate"] = tx["SaleTransactionDate"].dt.tz_localize(None)
    tx = tx.merge(products[["ProductID", "Category"]], on="ProductID", how="left")
    tx = tx.merge(stores[["StoreID", "StoreCountry"]], on="StoreID", how="left")
    return tx, clients, products, stocks, stores


def retail_transactions(tx: pd.DataFrame, cap: int = WHOLESALE_DISTINCT_PRODUCT_CAP) -> pd.DataFrame:
    """Transactions of clients with at most `cap` distinct products."""
    n_distinct = tx.groupby("ClientID")["ProductID"].nunique()
    retail = n_distinct[n_distinct <= cap].index
    return tx[tx["ClientID"].isin(retail)]
