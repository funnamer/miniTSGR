"""Build seed-42 preference pairs from training-window logs and frozen DPO candidates."""

import argparse
import random
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .data import requests
from .index import device
from .io import artifact, file_hash, read_json, stable_hash, write_json
from .train import V3_DPO_TOP20_LONG, batch_contexts, load_run, run_path


PAIR_SCHEMA = pa.schema([
    ("session_id", pa.int64()), ("chosen_item", pa.int64()), ("rejected_item", pa.int64()),
    ("chosen_behavior", pa.int8()), ("rejected_model_rank", pa.int16()),
])
TAIL_CUTOFF = 100
TARGET = Path("dpo_behavior_pairs")


def clicked_preferences(row, seed):
    clicked = row["clicked_item_ids"]
    purchased = set(row["purchased_item_ids"])
    pure_exposure = sorted(set(row["impressed_item_ids"]) - set(clicked) - purchased)
    if not clicked or not pure_exposure:
        return []
    rng = random.Random(stable_hash(seed, "click_over_exposure", row["session_id"]))
    # Cover distinct exposures before repeating one for another click.
    sample = rng.sample(pure_exposure, min(len(clicked), len(pure_exposure)))
    return [(row["session_id"], item, sample[i % len(sample)], 3 if item in purchased else 2, None)
            for i, item in enumerate(clicked)]


def exposure_preferences(row, candidates, seed):
    exposed = row["impressed_item_ids"]
    if not exposed:
        return []
    known = set(exposed)
    tail = [(rank, item) for rank, (item, *_) in enumerate(candidates, 1)
            if rank > TAIL_CUTOFF and item not in known]
    if not tail:
        return []
    rng = random.Random(stable_hash(seed, "exposure_over_tail", row["session_id"]))
    sample = rng.sample(tail, min(len(tail), len(exposed)))
    clicked, purchased = set(row["clicked_item_ids"]), set(row["purchased_item_ids"])
    pairs = []
    for i, chosen in enumerate(exposed):
        rank, rejected = sample[i % len(sample)]
        grade = 3 if chosen in purchased else 2 if chosen in clicked else 1
        pairs.append((row["session_id"], chosen, rejected, grade, rank))
    return pairs


class PairWriter:
    def __init__(self, writer):
        self.writer, self.pending = writer, []

    def extend(self, pairs):
        self.pending.extend(pairs)
        if len(self.pending) >= 65536:
            self.flush()

    def flush(self):
        if self.pending:
            columns = dict(zip(PAIR_SCHEMA.names, zip(*self.pending, strict=True), strict=True))
            self.writer.write_table(pa.Table.from_pydict(columns, schema=PAIR_SCHEMA))
            self.pending.clear()


def preparation_metadata(prepared, seed):
    return {"seed": seed, "split": "train", "train": file_hash(prepared / "train.parquet")}


def build_logged(cfg, seed):
    root = Path(cfg["output"])
    prepared = root / "prepared"
    previous = root / "dpo_pairs_top20/train.parquet"
    meta = {**preparation_metadata(prepared, seed), "protocol": "logged_behavior_pairs_v1",
            "purchase_pairs": file_hash(previous)}
    with artifact(root / TARGET / "logged", meta) as out:
        if out is None:
            return
        # The prior file contains the complete purchase-vs-click pairs and their frozen reference scores.
        (out / "purchase_over_click.parquet").symlink_to(previous.resolve(strict=True))
        counts = Counter(requests=0, clicks=0, click_requests=0, click_over_exposure_pairs=0,
                         clicks_without_pure_exposure=0)
        with pq.ParquetWriter(out / "click_over_exposure.parquet", PAIR_SCHEMA, compression="zstd") as output:
            writer = PairWriter(output)
            for row in requests(prepared, "train"):
                counts["requests"] += 1
                n = len(row["clicked_item_ids"])
                if not n:
                    continue
                pairs = clicked_preferences(row, seed)
                counts["clicks"] += n
                counts["click_requests"] += 1
                counts["click_over_exposure_pairs"] += len(pairs)
                counts["clicks_without_pure_exposure"] += n - len(pairs)
                writer.extend(pairs)
            writer.flush()
        audit = {"purchase_over_click_pairs": pq.ParquetFile(previous).metadata.num_rows,
                 **counts, "chosen_behavior": {"exposure": 1, "click": 2, "purchase": 3}}
        write_json(out / "audit.json", audit)
        print(f"Logged preference pairs: {audit}", flush=True)


def shard_rows(path, shard, shards):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
        ids = batch.column("session_id").to_numpy()
        yield from batch.filter(pa.array(ids % shards == shard)).to_pylist()


def tail_metadata(cfg, seed, shards):
    root = Path(cfg["output"])
    model = run_path(root, V3_DPO_TOP20_LONG, seed)
    return {**preparation_metadata(root / "prepared", seed), "protocol": "exposure_over_unexposed_tail_v1",
            "candidate_model": V3_DPO_TOP20_LONG, "candidate_checkpoint": file_hash(model / "checkpoint.json"),
            "index": file_hash(root / "index/manifest.json"),
            "contexts": file_hash(root / "prepared/contexts.parquet"), "shards": shards,
            "beams": cfg["beams"], "tail_cutoff": TAIL_CUTOFF}


@torch.inference_mode()
def build_tail(cfg, seed, shard, shards):
    if device().type != "cuda":
        raise RuntimeError("CUDA is required for full training-window candidate inference.")
    if cfg["beams"][-1] <= TAIL_CUTOFF:
        raise ValueError("Beam search must return candidates after the top-100 cutoff.")
    root = Path(cfg["output"])
    prepared = root / "prepared"
    parent = root / TARGET / f"tail_{shards:02d}"
    meta = {**tail_metadata(cfg, seed, shards), "shard": shard}
    with artifact(parent / f"shard-{shard:02d}", meta) as out:
        if out is None:
            return
        model, book, _ = load_run(cfg, V3_DPO_TOP20_LONG, seed)
        model.model.eval()
        contexts = {row["session_id"]: row for row in shard_rows(prepared / "contexts.parquet", shard, shards)}
        training = shard_rows(prepared / "train.parquet", shard, shards)
        counts = Counter(requests=0, exposed_items=0, exposure_over_tail_pairs=0,
                         requests_without_eligible_tail=0, exposures_without_eligible_tail=0,
                         pure_exposure_pairs=0, clicked_pairs=0, purchased_pairs=0)
        started = perf_counter()
        with pq.ParquetWriter(out / "exposure_over_tail.parquet", PAIR_SCHEMA, compression="zstd") as output:
            writer = PairWriter(output)
            while batch := list(islice(training, cfg["retrieval_batch"])):
                context = batch_contexts(model, book, contexts, batch)
                pools = model.search([row["query"] for row in batch], book, cfg["beams"], context)
                for row, pool in zip(batch, pools, strict=True):
                    pairs = exposure_preferences(row, pool, seed)
                    n = len(row["impressed_item_ids"])
                    counts["exposed_items"] += n
                    counts["exposure_over_tail_pairs"] += len(pairs)
                    if not pairs and n:
                        counts["requests_without_eligible_tail"] += 1
                        counts["exposures_without_eligible_tail"] += n
                    for pair in pairs:
                        counts[("pure_exposure_pairs", "clicked_pairs", "purchased_pairs")[pair[3] - 1]] += 1
                    writer.extend(pairs)
                counts["requests"] += len(batch)
                if counts["requests"] % 2000 < len(batch):
                    print(f"Shard {shard}/{shards}: {counts['requests']:,} requests, "
                          f"{counts['exposure_over_tail_pairs']:,} pairs", flush=True)
            writer.flush()
        write_json(out / "audit.json", {**counts, "seconds": perf_counter() - started})


def summarize(cfg, seed, shards):
    root = Path(cfg["output"])
    parent = root / TARGET / f"tail_{shards:02d}"
    expected = tail_metadata(cfg, seed, shards)
    total = Counter()
    for shard in range(shards):
        folder = parent / f"shard-{shard:02d}"
        if read_json(folder / "manifest.json") != {**expected, "shard": shard}:
            raise ValueError(f"Candidate shard metadata mismatch: {folder}")
        audit = read_json(folder / "audit.json")
        total.update({key: value for key, value in audit.items() if key != "seconds"})
    if total["exposure_over_tail_pairs"] + total["exposures_without_eligible_tail"] != total["exposed_items"]:
        raise ValueError("Every exposure needs either a preference pair or a recorded skip.")
    logged = read_json(root / TARGET / "logged/audit.json")
    if total["requests"] != logged["requests"]:
        raise ValueError("Candidate shards do not cover the full training window.")
    write_json(parent / "audit.json", {**expected, **total})
    print(f"Full preference audit: {dict(total)}", flush=True)


if __name__ == "__main__":
    from .exp import read_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("logged", "tail", "summarize"))
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--seed", type=int, choices=(42,), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards.")
    cfg = read_config(*args.config)
    if cfg["seed"] != 42 or cfg["seeds"] != [42]:
        parser.error("Behavior preferences use seed 42 only.")
    if args.stage == "logged":
        build_logged(cfg, args.seed)
    elif args.stage == "tail":
        build_tail(cfg, args.seed, args.shard, args.shards)
    else:
        summarize(cfg, args.seed, args.shards)
