"""Export restartable train-split candidate shards from V3 SFT step 2800."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch

from .exp import read_config
from .io import artifact, file_hash, parquet_rows, read_json, write_json
from .retrieve import generated, write_candidates
from .train import load_contexts, load_run, run_path


MODE = "v3_sft_presft"
STEP = 2800
SHARD_SIZE = 4096


def export_metadata(cfg, seed):
    root = Path(cfg["output"])
    prepared = root / "prepared"
    model = run_path(root, MODE, seed)
    checkpoint = read_json(model / "manifest.json")
    if checkpoint.get("step") != STEP or checkpoint.get("seed") != seed:
        raise ValueError(f"Expected SFT step {STEP}, seed {seed} at {model}.")
    return {
        "protocol": "v3_sft_train_candidates_v1", "split": "train", "mode": MODE,
        "seed": seed, "sft_step": STEP, "backbone": file_hash(model / "backbone.pt"),
        "checkpoint": checkpoint["checkpoint"], "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "train": file_hash(prepared / "train.parquet"), "contexts": file_hash(prepared / "contexts.parquet"),
        "index": file_hash(root / "index/manifest.json"), "qwen": cfg["qwen"],
        "query_tokens": cfg["query_tokens"], "beams": cfg["beams"],
        "retrieval_batch": cfg["retrieval_batch"], "shard_size": SHARD_SIZE,
        "requests": pq.ParquetFile(prepared / "train.parquet").metadata.num_rows,
    }


def shards(target, metadata):
    for start in range(0, metadata["requests"], SHARD_SIZE):
        shard = start // SHARD_SIZE
        stop = min(start + SHARD_SIZE, metadata["requests"])
        path = target / f"shard-{shard:04d}"
        yield path, {**metadata, "shard": shard, "start": start, "stop": stop}


def export_worker(cfg, seed, target, metadata, worker, workers, memory_fraction):
    if not torch.cuda.is_available():
        raise RuntimeError("Train-split candidate export requires CUDA.")
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    prepared = Path(cfg["output"]) / "prepared"
    todo = []
    for path, meta in shards(target, metadata):
        if meta["shard"] % workers != worker:
            continue
        if (path / "manifest.json").is_file():
            if read_json(path / "manifest.json") != meta or not (path / "candidates.parquet").is_file():
                raise ValueError(f"Invalid completed candidate shard at {path}.")
        else:
            todo.append((path, meta))
    if not todo:
        print(f"Worker {worker}: all assigned shards are ready.", flush=True)
        return
    queries = pq.read_table(prepared / "train.parquet", columns=["session_id", "query"])
    contexts = load_contexts(prepared)
    model, book, _ = load_run(cfg, MODE, seed)
    model.model.eval()
    print(f"Worker {worker}: {len(todo)} pending shards for SFT step {STEP}.", flush=True)
    for path, meta in todo:
        with artifact(path, meta) as out:
            if out is None:
                continue
            start, stop = meta["start"], meta["stop"]
            rows = queries.slice(start, stop - start).to_pylist()
            started = perf_counter()
            counts = Counter()
            results = generated(cfg, model, book, None, None, rows, context_rows=contexts)

            def progress():
                for row, candidates, ranked in results:
                    counts["requests"] += 1
                    counts["candidates"] += len(candidates)
                    if counts["requests"] % 512 == 0:
                        print(f"{path.name}: {counts['requests']:,}/{len(rows):,} requests", flush=True)
                    yield row, candidates, ranked

            write_candidates(out, progress())
            if counts["requests"] != len(rows):
                raise ValueError(f"Wrong request count in {path}.")
            write_json(out / "timing.json", {**counts, "seconds": perf_counter() - started})


def summarize(cfg, target, metadata):
    prepared = Path(cfg["output"]) / "prepared"
    query_ids = pq.read_table(prepared / "train.parquet", columns=["session_id"])[0]
    totals = Counter()
    for path, meta in shards(target, metadata):
        if read_json(path / "manifest.json") != meta:
            raise ValueError(f"Invalid candidate manifest at {path}.")
        ids = pq.read_table(path / "candidates.parquet", columns=["session_id"])[0]
        start, stop = meta["start"], meta["stop"]
        if not ids.equals(query_ids.slice(start, stop - start)):
            raise ValueError(f"Wrong session ordering in {path}.")
        audit = read_json(path / "timing.json")
        if audit["requests"] != len(ids):
            raise ValueError(f"Wrong request count in {path}.")
        totals.update(shards=1, requests=len(ids), candidates=audit["candidates"])
    write_json(target / "manifest.json", {**metadata, **totals})
    print(f"Export complete: {dict(totals)} at {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("worker", "summarize"))
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--seed", type=int, choices=(42,), required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--memory-fraction", type=float, default=0.2)
    args = parser.parse_args()
    cfg = read_config(*args.config)
    if (cfg["seed"] != args.seed or cfg["seeds"] != [args.seed] or args.batch_size < 1
            or not 0 <= args.worker < args.workers or not 0 < args.memory_fraction <= 1):
        parser.error("Invalid seed, worker assignment, batch size or CUDA memory fraction.")
    cfg["retrieval_batch"] = args.batch_size
    meta = export_metadata(cfg, args.seed)
    if args.stage == "worker":
        export_worker(cfg, args.seed, args.target, meta, args.worker, args.workers, args.memory_fraction)
    else:
        summarize(cfg, args.target, meta)


if __name__ == "__main__":
    main()
