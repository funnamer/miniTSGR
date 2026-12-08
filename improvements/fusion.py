"""Rank fusion and a time-frozen query-to-item interaction index."""

from collections import Counter, defaultdict
from unicodedata import normalize

import numpy as np

from tsgr.io import parquet_rows


VARIANTS = {
    "bge": (1.0, 0.0, 0.0),
    "gr-025": (1.0, 0.25, 0.0),
    "gr-050": (1.0, 0.50, 0.0),
    "gr-100": (1.0, 1.00, 0.0),
    "history-025": (1.0, 0.0, 0.25),
    "history-050": (1.0, 0.0, 0.50),
    "history-100": (1.0, 0.0, 1.00),
    "all-025-025": (1.0, 0.25, 0.25),
    "all-025-050": (1.0, 0.25, 0.50),
    "all-050-050": (1.0, 0.50, 0.50),
    "all-050-100": (1.0, 0.50, 1.00),
}
RRF_K = 60
HISTORY_DEPTH = 100


def query_key(query):
    return " ".join(normalize("NFKC", query).casefold().split())


def build_history(prepared):
    history = defaultdict(Counter)
    columns = ["query", "time_index", "clicked_item_ids", "purchased_item_ids"]
    for split in ("stats", "train"):
        for row in parquet_rows(prepared / f"{split}.parquet", columns):
            if row["time_index"] > 841123:
                raise ValueError("Interaction index received a row after the training cutoff.")
            purchases = set(row["purchased_item_ids"])
            positive = set(row["clicked_item_ids"]) | purchases
            if positive:
                counts = history[query_key(row["query"])]
                for item in positive:
                    counts[item] += 2 if item in purchases else 1
    return {query: sorted(counts, key=lambda item: (-counts[item], item))[:HISTORY_DEPTH]
            for query, counts in history.items()}


def rank_components(lists):
    arrays = [np.asarray(items, dtype=np.int64) for items in lists]
    ids, index = np.unique(np.concatenate(arrays), return_inverse=True)
    components = np.zeros((len(lists), len(ids)), dtype=np.float64)
    offset = 0
    for row, items in enumerate(arrays):
        length = len(items)
        components[row, index[offset:offset + length]] = 1 / (RRF_K + np.arange(1, length + 1))
        offset += length
    return ids, components


def fused_order(components, weights, limit):
    dense, gr, history = weights
    scores = dense * components[0] + gr * components[1] + history * components[2]
    supported = np.flatnonzero(scores > 0)
    order = supported[np.argsort(-scores[supported], kind="stable")[:limit]]
    return order, scores[order]
