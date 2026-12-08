import heapq
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .io import artifact, file_hash, jsonl, parquet_rows, stable_hash, write_json


PARTITIONS = ("stats", "train", "validation", "test")
STATS_END = 192005
TRAIN_END = 841123
CATALOG = pa.schema([
    ("item_id", pa.int64()), ("item_title", pa.string()),
    ("category_level1_id", pa.int32()), ("category_level2_id", pa.int32()),
    ("category_level3_id", pa.int32()),
])
REQUESTS = pa.schema([
    ("session_id", pa.int64()), ("user_id", pa.int64()), ("time_index", pa.int64()),
    ("query", pa.string()), ("impressed_item_ids", pa.list_(pa.int64())),
    ("clicked_item_ids", pa.list_(pa.int64())), ("purchased_item_ids", pa.list_(pa.int64())),
])


def partition(record):
    time = record["time_index"]
    if record["split"] == "test" and time > TRAIN_END:
        return "test"
    if record["split"] == "train" and time <= STATS_END:
        return "stats"
    if record["split"] == "train" and time <= TRAIN_END:
        return "train"
    if record["split"] == "train":
        return "validation"
    raise ValueError(f"Unexpected split/time pair for session {record['session_id']}")


def positives(row):
    return set(row["clicked_item_ids"]) | set(row["purchased_item_ids"])


def single_target(row, choices, seed):
    return min(choices, key=lambda item: (stable_hash(seed, row["session_id"], item), item))


def sample(rows, count, seed):
    return sorted(rows, key=lambda r: (stable_hash(seed, r["session_id"]), r["session_id"]))[:count]


def catalog_table(source, selected):
    batch_size = 65536
    rows = (r for r in jsonl(source) if selected is None or r["item_id"] in selected)
    batches = []
    while batch := list(islice(rows, batch_size)):
        batches.append(pa.RecordBatch.from_pylist(batch, schema=CATALOG))
    table = pa.Table.from_batches(batches, schema=CATALOG)
    table = pc.take(table, pc.sort_indices(table, sort_keys=[("item_id", "ascending")]))
    ids = table["item_id"].to_numpy()
    if np.any(ids[1:] <= ids[:-1]) or not len(ids):
        raise ValueError("Catalog must contain unique item IDs.")
    return table


def prepare(cfg):
    source = Path(cfg["data"])
    logs = source / "recall_lite/train.jsonl"
    items = source / "items_lite/train.jsonl"
    meta = {"config": cfg, "input_hashes": {str(p): file_hash(p) for p in (logs, items)}}
    with artifact(Path(cfg["output"]) / "prepared", meta) as out:
        if out is None:
            return
        packets = {name: [] for name in PARTITIONS}
        seen = set()
        exposed_before_validation = set()
        for row in jsonl(logs):
            part = partition(row)
            session = row["session_id"]
            if session in seen or not row["query"].strip():
                raise ValueError(f"Invalid or duplicate session {session}")
            seen.add(session)
            for key in ("impressed_item_ids", "clicked_item_ids", "purchased_item_ids"):
                row[key] = sorted(set(row[key]))
            exposed = set(row["impressed_item_ids"])
            if not positives(row) <= exposed:
                raise ValueError(f"Positive item missing from exposure list for {session}")
            if part in ("stats", "train"):
                exposed_before_validation.update(exposed)
            packets[part].append(row)
        if max(r["time_index"] for r in packets["validation"]) >= min(r["time_index"] for r in packets["test"]):
            raise ValueError("Official test must follow validation in time.")

        audit = {name: {"requests": len(rows), "positive_requests": sum(bool(positives(r)) for r in rows)}
                 for name, rows in packets.items()}
        selected = None
        seed = cfg["seed"]
        if cfg["profile"] == "smoke":
            training = sample((r for r in packets["train"] if positives(r)), cfg["train_requests"], seed)
            selected = {single_target(r, positives(r), seed) for r in training}
            capacity = cfg["catalog_size"]
            if len(selected) > capacity:
                raise ValueError("Smoke catalog capacity below number of mandatory labeled items.")
            # Pick an exact hash sample while avoiding a sort of the entire exposure universe.
            selected.update(heapq.nsmallest(capacity - len(selected), exposed_before_validation - selected,
                                           key=lambda item: (stable_hash(seed, item), item)))
            if len(selected) != capacity:
                raise ValueError("Too few known items to form the smoke catalog.")
            keep = {r["session_id"] for r in training}
            negatives = sample((r for r in packets["train"] if not positives(r)), len(keep), seed)
            packets["train"] = training
            packets["validation"] = sample((r for r in packets["validation"] if positives(r)),
                                           cfg["validation_requests"], seed)
            packets["test"] = []  # The smoke profile never scores the official test.
        else:
            negatives = []
        catalog = catalog_table(items, selected)
        if selected is not None and len(catalog) != len(selected):
            raise ValueError("Missing metadata for a smoke catalog item.")
        pq.write_table(catalog, out / "catalog.parquet")
        item_ids = catalog["item_id"].to_numpy()
        np.save(out / "item_ids.npy", item_ids)
        item_set = set(item_ids.tolist())
        for name, rows in packets.items():
            positives_count = covered = seen_before = 0
            for row in rows:
                target = positives(row)
                positives_count += len(target)
                covered += len(target & item_set)
                seen_before += len(target & exposed_before_validation)
            audit[name].update(retained_requests=len(rows), positive_pairs=positives_count,
                               covered_positive_pairs=covered, previously_exposed_positive_pairs=seen_before)
            pq.write_table(pa.Table.from_pylist(rows, schema=REQUESTS), out / f"{name}.parquet")
        if cfg["profile"] == "smoke":
            pq.write_table(pa.Table.from_pylist(packets["train"] + negatives, schema=REQUESTS),
                           out / "ranking_train.parquet")
        audit["catalog_items"] = len(item_ids)
        write_json(out / "audit.json", audit)


def requests(root, split, ranking=False):
    filename = ("ranking_train" if ranking and split == "train"
                and (root / "ranking_train.parquet").exists() else split)
    return parquet_rows(root / f"{filename}.parquet")
