"""Prepare V3 data without requests that would be truncated by Qwen."""

import argparse
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .data import PARTITIONS, positives
from .io import artifact, file_hash, jsonl, write_json
from .product import PROFILE_SCHEMA, field_text, request_contexts


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
HISTORY_FIELDS = ("session_id", "user_id", "time_index", "clicked_item_ids", "purchased_item_ids")


def query_lengths(tokenizer, queries):
    return np.asarray(tokenizer(queries, add_special_tokens=False, truncation=False,
                                return_length=True)["length"])


def filter_split(source, target, tokenizer, limit, catalog, prior_exposure, split):
    parquet = pq.ParquetFile(source)
    seen = Counter()
    kept = Counter()
    sessions = set()
    with pq.ParquetWriter(target, parquet.schema_arrow) as writer:
        for batch in parquet.iter_batches(batch_size=8192):
            lengths = query_lengths(tokenizer, batch.column("query").to_pylist())
            mask = lengths <= limit
            selected = batch.filter(pa.array(mask))
            writer.write_batch(selected)
            seen["requests"] += len(lengths)
            seen["removed_requests"] += int((~mask).sum())
            seen["max_query_tokens"] = max(seen["max_query_tokens"], int(lengths.max()))
            for row in selected.to_pylist():
                sessions.add(row["session_id"])
                relevant = positives(row)
                kept["positive_requests"] += bool(relevant)
                kept["positive_pairs"] += len(relevant)
                kept["covered_positive_pairs"] += len(relevant & catalog)
                if split in ("stats", "train"):
                    prior_exposure.update(row["impressed_item_ids"])
                else:
                    kept["previously_exposed_positive_pairs"] += len(relevant & prior_exposure)
    count = seen["requests"] - seen["removed_requests"]
    if len(sessions) != count:
        raise ValueError(f"Duplicate retained request in {split}.")
    return sessions, {"requests": count, "retained_requests": count, **kept}, {
        "input_requests": seen["requests"], "retained_requests": count,
        "removed_requests": seen["removed_requests"], "max_query_tokens": seen["max_query_tokens"],
    }


def filter_recall(source, tokenizer, limit):
    kept, removed = [], []
    rows = jsonl(source)
    while batch := list(islice(rows, 8192)):
        lengths = query_lengths(tokenizer, [row["query"] for row in batch])
        for row, length in zip(batch, lengths, strict=True):
            if length <= limit:
                kept.append({key: row[key] for key in HISTORY_FIELDS})
            else:
                removed.append(row["session_id"])
    return kept, np.asarray(sorted(removed), dtype=np.int64)


def prepare_query_filtered(cfg):
    root = Path(cfg["output"]) / "prepared"
    source = Path(cfg["v3_fixed_run"]) / "prepared"
    recall = Path(cfg["v3_recall"])
    profiles_file = Path(cfg["data"]) / "users_lite/train.jsonl"
    model = Path(cfg["qwen"])
    limit = cfg["query_tokens"]
    if limit < 1:
        raise ValueError("query_tokens must be positive.")
    manifest = {
        "protocol": "v3_query_token_filter_v1", "source": file_hash(source / "manifest.json"),
        "recall": file_hash(recall), "profiles": file_hash(profiles_file), "query_tokens": limit,
        "tokenizer": {name: file_hash(model / name) for name in TOKENIZER_FILES if (model / name).is_file()},
    }
    with artifact(root, manifest) as out:
        if out is None:
            return
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        for name in ("catalog.parquet", "item_ids.npy"):
            (out / name).symlink_to((source / name).resolve(strict=True))
        catalog = set(np.load(source / "item_ids.npy").tolist())
        prior_exposure, requested = set(), set()
        summary, audit = {}, {"catalog_items": len(catalog)}
        for split in PARTITIONS:
            name = f"{split}.parquet"
            sessions, audit[split], summary[split] = filter_split(
                source / name, out / name, tokenizer, limit, catalog, prior_exposure, split)
            if split != "stats":
                if not requested.isdisjoint(sessions):
                    raise ValueError(f"Duplicate session across V3 splits at {split}.")
                requested.update(sessions)
            print(f"{split}: retained {len(sessions):,}, removed {summary[split]['removed_requests']:,}", flush=True)
        del prior_exposure
        rows, excluded = filter_recall(recall, tokenizer, limit)
        np.save(out / "excluded_recall_sessions.npy", excluded)
        rows.sort(key=lambda row: (row["time_index"], row["session_id"]))
        profiles = {row["user_id"]: (field_text(row.get("gender")), field_text(row.get("age_bucket")))
                    for row in jsonl(profiles_file)}
        contexts = list(request_contexts(rows, profiles, catalog, requested))
        if len(contexts) != len(requested) or {row["session_id"] for row in contexts} != requested:
            raise ValueError("Filtered Recall history does not match the retained session set.")
        pq.write_table(pa.Table.from_pylist(contexts, schema=PROFILE_SCHEMA), out / "contexts.parquet")
        audit["query_filter"] = {"query_tokens": limit, "splits": summary,
                                 "excluded_raw_recall_requests": len(excluded)}
        audit["v3"] = {"train_requests": audit["train"]["requests"],
                       "train_positive_requests": audit["train"]["positive_requests"], "contexts": len(contexts),
                       "with_profile": sum(bool(row["gender"] or row["age"]) for row in contexts),
                       "with_click_history": sum(bool(row["click_history"]) for row in contexts),
                       "with_purchase_history": sum(bool(row["purchase_history"]) for row in contexts)}
        write_json(out / "audit.json", audit)


def main():
    from .exp import read_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True)
    args = parser.parse_args()
    cfg = read_config(*args.config)
    if cfg.get("v3_index") != "rebuilt" or not cfg.get("v3_filter_queries"):
        parser.error("Use the rebuilt V3 configuration with query filtering enabled.")
    prepare_query_filtered(cfg)


if __name__ == "__main__":
    main()
