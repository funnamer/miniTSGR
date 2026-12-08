"""Attach OneSearch-style reward scales to frozen listwise preferences."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .io import artifact, file_hash, parquet_rows, write_json


WEIGHTED_DATASET = "dpo_listwise_weighted"
SCALE_COLUMN = "rejected_reward_scales"
BEHAVIOR_COLUMNS = ("impressed_item_ids", "clicked_item_ids", "purchased_item_ids")
BEHAVIOR_WEIGHTS = {"purchase": 2.0, "click": 1.0, "exposure": 0.5}


def reward_metadata(cfg, seed, files):
    root = Path(cfg["output"])
    minimum = cfg["dpo_reward_min_query_exposures"]
    cap = cfg["dpo_reward_max_scale"]
    if type(minimum) is not int or minimum <= 0 or not np.isfinite(cap) or cap <= 1:
        raise ValueError("Reward scaling needs a positive exposure threshold and a finite cap above one.")
    return {
        "protocol": "onesearch_v1_logged_reward_scaling_per_relation", "seed": seed,
        "source": {path.name: file_hash(path) for path in files},
        "history": file_hash(root / "prepared/stats.parquet"),
        "train": file_hash(root / "prepared/train.parquet"),
        "behavior_weights": BEHAVIOR_WEIGHTS, "min_query_exposures": minimum, "max_scale": cap,
    }


def historical_quality(exposures, clicks, purchases):
    exposure, click, purchase = (log(count + 10) for count in (exposures, clicks, purchases))
    ctr = click / (exposure + click + purchase)
    cvr = min(purchase / click, 1.0)
    return 2 * ctr * cvr / (ctr + cvr)


def historical_counts(history):
    item_counts = defaultdict(lambda: [0, 0, 0])
    query_counts = defaultdict(lambda: [0, 0, 0])
    totals = [0, 0, 0]
    for row in parquet_rows(history, ["query", *BEHAVIOR_COLUMNS]):
        query = row["query"]
        for event, column in enumerate(BEHAVIOR_COLUMNS):
            items = row[column]
            totals[event] += len(items)
            for item in items:
                item_counts[item][event] += 1
                query_counts[query, item][event] += 1
    if not totals[0]:
        raise ValueError("Reward history has no logged exposures.")
    return item_counts, query_counts, totals


def preference_gaps(path, relation, purchased_by_session, quality):
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=8192, columns=["session_id", "query", "chosen_item", "rejected_items"]):
        offsets = [0]
        gaps = []
        for row in batch.to_pylist():
            query, chosen = row["query"], row["chosen_item"]
            purchase_over_click = relation == "purchase_over_click"
            purchased = purchase_over_click or chosen in purchased_by_session.get(row["session_id"], ())
            chosen_weight = BEHAVIOR_WEIGHTS["purchase" if purchased else "click"]
            rejected_weight = BEHAVIOR_WEIGHTS["click" if purchase_over_click else "exposure"]
            chosen_score = chosen_weight * quality(query, chosen)
            gaps.extend(chosen_score - rejected_weight * quality(query, item) for item in row["rejected_items"])
            offsets.append(len(gaps))
        yield pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()),
                                       pa.array(gaps, type=pa.float32()))


def prepare_reward_weights(cfg, seed, files):
    root = Path(cfg["output"])
    target = root / WEIGHTED_DATASET
    meta = reward_metadata(cfg, seed, files)
    with artifact(target, meta) as out:
        if out is None:
            return target
        prepared = root / "prepared"
        item_counts, query_counts, totals = historical_counts(prepared / "stats.parquet")
        coverage = Counter()

        @lru_cache(maxsize=262144)
        def quality(query, item):
            counts = query_counts.get((query, item))
            if counts is not None and counts[0] >= meta["min_query_exposures"]:
                coverage["query_item"] += 1
                return historical_quality(*counts)
            if counts := item_counts.get(item):
                coverage["item"] += 1
                return historical_quality(*counts)
            coverage["global"] += 1
            return historical_quality(*totals)

        purchases = {row["session_id"]: set(items) for row in parquet_rows(
            prepared / "train.parquet", ["session_id", "purchased_item_ids"])
            if (items := row["purchased_item_ids"])}
        gaps = {path: list(preference_gaps(path, path.stem, purchases, quality)) for path in files}
        audit = {"uncached_reward_lookups": dict(coverage), "relations": {}}
        for path, chunks in gaps.items():
            differences = np.concatenate([chunk.values.to_numpy() for chunk in chunks])
            positive = differences[differences > 0]
            median = float(np.median(positive)) if len(positive) else None
            scaled = []
            counts = Counter()
            for chunk in chunks:
                differences = chunk.values.to_numpy()
                scales = np.ones_like(differences)
                # Preserve the observed preference when the historical scores disagree.
                if median is not None:
                    np.divide(median, np.maximum(differences, median / meta["max_scale"]), out=scales,
                              where=differences > 0)
                    np.clip(scales, 1.0, meta["max_scale"], out=scales)
                scaled.append(pa.ListArray.from_arrays(chunk.offsets, pa.array(scales, type=pa.float32())))
                counts.update(comparisons=len(scales), nonpositive_gaps=int((differences <= 0).sum()),
                              scaled_comparisons=int((scales > 1).sum()),
                              capped_comparisons=int((scales >= meta["max_scale"]).sum()))
            original = pq.read_table(path)
            weighted = original.append_column(SCALE_COLUMN, pa.chunked_array(scaled))
            pq.write_table(weighted, out / path.name, compression="zstd")
            audit["relations"][path.stem] = {"groups": len(weighted), "positive_gap_median": median, **counts}
        write_json(out / "audit.json", audit)
        print(f"OneSearch reward audit: {audit}", flush=True)
    return target
