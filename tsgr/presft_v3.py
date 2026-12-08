"""Build time-separated five-task Pre-SFT examples for the rebuilt SID run."""

import argparse
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .data import positives, requests
from .io import artifact, file_hash, parquet_rows, write_json


SPLITS = ("train", "validation", "test")
TASKS = ("encoding", "retrieval", "personalization", "collaboration", "recommendation")
SCHEMA = pa.schema([
    ("task", pa.string()), ("session_id", pa.int64()), ("target", pa.int64()),
    ("trigger", pa.int64()), ("query", pa.string()),
])


def build_samples(prepared, seed):
    meta = {"protocol": "five_task_temporal_v1", "seed": seed,
            "inputs": {name: file_hash(prepared / f"{name}.parquet")
                       for name in (*SPLITS, "contexts", "catalog")}}
    with artifact(prepared.parent / "presft_data", meta) as out:
        if out is None:
            return
        targets_by_split, windows = {}, {}
        for split in SPLITS:
            item_ids, times = set(), [float("inf"), -float("inf")]
            for row in requests(prepared, split):
                item_ids.update(positives(row))
                times = [min(times[0], row["time_index"]), max(times[1], row["time_index"])]
            targets_by_split[split], windows[split] = item_ids, times
        if not windows["train"][1] < windows["validation"][0] <= windows["validation"][1] < windows["test"][0]:
            raise ValueError(f"Expected nonoverlapping chronological windows: {windows}")

        targets = set().union(*targets_by_split.values())
        titles = set()
        for row in parquet_rows(prepared / "catalog.parquet", ["item_id", "item_title"]):
            if row["item_id"] in targets and (row["item_title"] or "").strip():
                titles.add(row["item_id"])
        contexts = {row["session_id"]: (row["click_history"], row["purchase_history"])
                    for row in parquet_rows(prepared / "contexts.parquet",
                                            ["session_id", "click_history", "purchase_history"])}
        seen_encoding, audit = set(), {}
        for split in SPLITS:
            counts = Counter(dict.fromkeys(TASKS, 0))
            pending = []
            with pq.ParquetWriter(out / f"{split}.parquet", SCHEMA) as writer:
                def add(task, item, session=None, trigger=None, query=None):
                    pending.append({"task": task, "session_id": session, "target": item,
                                    "trigger": trigger, "query": query})
                    counts[task] += 1
                    if len(pending) >= 16384:
                        writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                        pending.clear()

                encoding = (targets_by_split[split] & titles) - seen_encoding
                for item in sorted(encoding):
                    add("encoding", item)
                seen_encoding.update(encoding)
                for row in requests(prepared, split):
                    session = row["session_id"]
                    bought = set(row["purchased_item_ids"])
                    clicks, purchases = contexts[session]
                    for item in sorted(positives(row)):
                        add("retrieval", item, session, query=row["query"])
                        if item in titles:
                            add("personalization", item, session, query=row["query"])
                        if clicks or purchases:
                            add("recommendation", item, session)
                        if item in bought:
                            trigger = next((past for past in purchases if past != item), None)
                            if trigger is not None:
                                add("collaboration", item, session, trigger)
                if pending:
                    writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
            if not all(counts.values()):
                raise ValueError(f"Missing Pre-SFT task data for {split}: {counts}")
            audit[split] = {"time_index": windows[split], "tasks": dict(counts), "total": sum(counts.values())}
            print(f"{split}: {audit[split]}", flush=True)
        write_json(out / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(42,))
    args = parser.parse_args()
    build_samples(args.prepared, args.seed)
