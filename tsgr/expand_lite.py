"""Add pre-validation Full recall logs to a frozen Lite catalog and evaluation split."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import PARTITIONS, REQUESTS, STATS_END, TRAIN_END, positives
from .exp import read_config
from .io import artifact, file_hash, jsonl, parquet_rows, read_json, write_json


def expand(full_logs, base, root):
    base, root = base.resolve(), root.resolve()
    if root == base:
        raise ValueError("Use a separate output directory for the expanded training set.")
    prepared = base / "prepared"
    index = base / "index"
    inputs = [prepared / f"{part}.parquet" for part in PARTITIONS]
    inputs.extend(prepared / name for name in ("catalog.parquet", "item_ids.npy", "audit.json"))
    meta = {
        "protocol": "lite_expanded_train_v1",
        "full_recall_sha256": file_hash(full_logs),
        "base_inputs": {p.name: file_hash(p) for p in inputs},
        "base_index": file_hash(index / "manifest.json"),
        "training_time_range": [STATS_END + 1, TRAIN_END],
    }
    with artifact(root / "prepared", meta) as out:
        if out is not None:
            for path in inputs:
                if path.name not in ("train.parquet", "audit.json"):
                    (out / path.name).symlink_to(path)
            known_sessions = {r["session_id"] for part in PARTITIONS
                              for r in parquet_rows(prepared / f"{part}.parquet", ["session_id"])}
            catalog = set(np.load(prepared / "item_ids.npy").tolist())
            added_pairs = 0
            added_requests = 0

            def new_rows():
                nonlocal added_pairs, added_requests
                for row in jsonl(full_logs):
                    session = row["session_id"]
                    if (row["split"] != "train" or not STATS_END < row["time_index"] <= TRAIN_END
                            or session in known_sessions):
                        continue
                    known_sessions.add(session)
                    for key in ("impressed_item_ids", "clicked_item_ids", "purchased_item_ids"):
                        row[key] = sorted(catalog.intersection(row[key]))
                    target = positives(row)
                    if not target:
                        continue
                    if not row["query"].strip() or not target <= set(row["impressed_item_ids"]):
                        raise ValueError(f"Invalid positive request {session}")
                    added_pairs += len(target)
                    added_requests += 1
                    yield row

            with pq.ParquetWriter(out / "train.parquet", REQUESTS) as writer:
                original = pq.ParquetFile(prepared / "train.parquet")
                for batch in original.iter_batches(batch_size=8192):
                    writer.write_batch(batch)
                extra = new_rows()
                while batch := list(islice(extra, 8192)):
                    writer.write_table(pa.Table.from_pylist(batch, schema=REQUESTS))
            audit = read_json(prepared / "audit.json")
            for key in ("requests", "positive_requests", "retained_requests"):
                audit["train"][key] += added_requests
            for key in ("positive_pairs", "covered_positive_pairs", "previously_exposed_positive_pairs"):
                audit["train"][key] += added_pairs
            audit["expanded_train"] = {"added_requests": added_requests, "added_positive_pairs": added_pairs}
            write_json(out / "audit.json", audit)
            print(f"Added {added_requests:,} requests and {added_pairs:,} positive pairs", flush=True)
    index_link = root / "index"
    try:
        index_link.symlink_to(index, target_is_directory=True)
    except FileExistsError:
        if not index_link.is_symlink() or index_link.resolve() != index:
            raise ValueError(f"Expected {index_link} to point to {index}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--full-recall", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("runs/lite"))
    args = parser.parse_args()
    expand(args.full_recall, args.base, Path(read_config(args.config)["output"]))


if __name__ == "__main__":
    main()
