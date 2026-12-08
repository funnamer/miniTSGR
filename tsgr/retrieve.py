import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from .data import positives, requests
from .index import Embedder, device, residual_index_path, terms
from .io import artifact, file_hash, parquet_rows, write_json
from .train import (V3, V3_RANK, batch_contexts, batches, load_contexts, load_run, ranking_inputs, run_path,
                    v3_rank_features)


BASELINES = ("bm25", "bge")
RRF_K = 60
CANDIDATES = pa.schema([
    ("session_id", pa.int64()),
    ("items", pa.list_(pa.int64())), ("scores", pa.list_(pa.float32())),
    ("branches", pa.list_(pa.int8())),
    ("reranked", pa.list_(pa.int64())), ("ranker_scores", pa.list_(pa.float32())),
])


def result_path(root, mode, seed, split):
    name = mode if mode in BASELINES else f"{mode}-{seed}"
    return root / "retrieval" / split / name


def fts_token(word):
    return "w" + word.encode().hex()


def bm25_index(root):
    prepared = root / "prepared"
    index = root / "bm25"
    meta = {"prepared": file_hash(prepared / "manifest.json")}
    with artifact(index, meta) as out:
        if out is not None:
            with sqlite3.connect(out / "titles.sqlite") as db:
                db.execute("CREATE VIRTUAL TABLE titles USING fts5(title)")
                db.executemany("INSERT INTO titles(rowid, title) VALUES (?, ?)",
                               ((r["item_id"], " ".join(map(fts_token, terms(r["item_title"]))))
                                for r in parquet_rows(prepared / "catalog.parquet", ["item_id", "item_title"])))
    return index / "titles.sqlite"


def bm25_search(db, query, limit):
    words = sorted(set(terms(query)))
    if not words:
        return []
    match = " OR ".join(map(fts_token, words))
    rows = db.execute("SELECT rowid, rank FROM titles WHERE titles MATCH ? ORDER BY rank, rowid LIMIT ?",
                      (match, limit))
    return [(item, -score, -1) for item, score in rows]


@torch.inference_mode()
def bge_candidates(cfg, book_ids, embeddings, queries):
    embedder = Embedder(cfg["bge"])
    # Keep the static 512-D half-precision matrix on the GPU and stream query batches.
    dtype = torch.float16 if device().type == "cuda" else torch.float32
    matrix = torch.empty(embeddings.shape, dtype=dtype, device=device())
    for start in range(0, len(embeddings), 32768):
        end = min(start + 32768, len(embeddings))
        matrix[start:end] = torch.from_numpy(np.array(embeddings[start:end], copy=True))
    instruction = "为这个句子生成表示以用于检索相关文章："
    for batch in batches(queries, max(16, cfg["retrieval_batch"])):
        features = embedder.encode([instruction + row["query"] for row in batch]).to(dtype)
        logits = (torch.mm(features, matrix.T, out_dtype=torch.float32) if device().type == "cuda"
                  else features @ matrix.T)
        scores, rows = logits.topk(min(len(book_ids), cfg["beams"][-1]), dim=-1)
        for row, indices, values in zip(batch, rows.cpu().numpy(), scores.cpu().tolist()):
            candidates = sorted(zip(book_ids[indices].tolist(), values), key=lambda pair: (-pair[1], pair[0]))
            yield row, [(item, score, -1) for item, score in candidates], []


def candidate_rows(rows):
    for row in rows:
        pairs = zip(row["items"], row["scores"], row["branches"])
        yield row["session_id"], list(pairs)


def reciprocal_rank_fusion(rankings, limit):
    scores = {}
    for items in rankings:
        if len(items) != len(set(items)):
            raise ValueError("RRF requires unique items within each input ranking.")
        for rank, item in enumerate(items, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + rank)
    ordered = sorted(scores, key=lambda item: (-scores[item], item))[:limit]
    return [(item, scores[item], -1) for item in ordered]


def fused_candidates(weighted_path, bge_path, limit):
    columns = ["session_id", "items"]
    weighted = parquet_rows(weighted_path, columns)
    dense = parquet_rows(bge_path, columns)
    for left, right in zip(weighted, dense, strict=True):
        if left["session_id"] != right["session_id"]:
            raise ValueError("RRF input rankings cover different requests or request order.")
        yield left, reciprocal_rank_fusion((left["items"], right["items"]), limit), []


@torch.inference_mode()
def rank_candidates(retriever, ranker, book, embeddings, queries, candidate_items, contexts=None, static=None):
    rows = [[book.row(item) for item in items] for items in candidate_items]
    if any(index is None for row in rows for index in row):
        raise ValueError("Cannot rerank an item outside the catalog.")
    if not any(rows):
        return [[] for _ in rows]
    if contexts is not None:
        tokens, features, side, _ = v3_rank_features(retriever, book, embeddings, static, queries, rows)
        scores = ranker(retriever, queries, tokens, features, side, contexts).sigmoid().cpu().tolist()
        return [values[:len(row)] for values, row in zip(scores, rows)]
    tokens, vectors, _ = ranking_inputs(retriever, book, embeddings, queries, rows)
    scores = ranker(retriever, queries, tokens, vectors).sigmoid().cpu().tolist()
    return [values[:len(row)] for values, row in zip(scores, rows)]


def generated(cfg, retriever, book, ranker, embeddings, queries, frozen=None, context_rows=None, static=None):
    for batch in batches(queries, cfg["retrieval_batch"]):
        texts = [row["query"] for row in batch]
        contexts = batch_contexts(retriever, book, context_rows, batch)
        if frozen is None:
            candidates = (retriever.search(texts, book, cfg["beams"], contexts) if contexts is not None else
                          retriever.search(texts, book, cfg["beams"]))
        else:
            candidates = []
            for row in batch:
                session, items = next(frozen)
                if row["session_id"] != session:
                    raise ValueError("Frozen candidates and current evaluation requests differ.")
                candidates.append(items)
        if ranker is None:
            ranking = [[] for _ in batch]
        else:
            items = [[item for item, *_ in row] for row in candidates]
            scores = rank_candidates(retriever, ranker, book, embeddings, texts, items, contexts, static)
            if contexts is not None:
                scores = [[ctr * cvr for ctr, cvr in row] for row in scores]
            ranking = [sorted(zip(row, values), key=lambda pair: (-pair[1], pair[0]))
                       for row, values in zip(items, scores)]
        yield from zip(batch, candidates, ranking)


def exposure_auc(cfg, retriever, ranker, book, embeddings, all_rows):
    outputs, labels, covered = [], [], 0
    total = 0
    for batch in batches(all_rows, cfg["retrieval_batch"]):
        items = [[item for item in row["impressed_item_ids"] if book.row(item) is not None] for row in batch]
        logits = rank_candidates(retriever, ranker, book, embeddings, [r["query"] for r in batch], items)
        for row, row_items, scores in zip(batch, items, logits):
            clicked = set(row["clicked_item_ids"])
            labels.extend(item in clicked for item in row_items)
            outputs.extend(scores)
            covered += len(row_items)
            total += len(row["impressed_item_ids"])
    auc = float(roc_auc_score(labels, outputs)) if len(set(labels)) == 2 else None
    return {"auc": auc, "scored_exposures": covered, "logged_exposures": total}


def probability_report(labels, outputs):
    count = len(labels)
    positives_count = sum(labels)
    both = 0 < positives_count < count
    return {"pairs": count, "positives": positives_count,
            "positive_rate": positives_count / count if count else None,
            "auc": float(roc_auc_score(labels, outputs)) if both else None,
            "logloss": float(log_loss(labels, outputs, labels=[0, 1])) if count else None,
            "pr_auc_average_precision": float(average_precision_score(labels, outputs)) if both else None}


def dual_exposure_metrics(cfg, retriever, ranker, book, embeddings, all_rows, context_rows, static):
    ctr_labels, cvr_labels, ctr_scores, cvr_scores = [], [], [], []
    for batch in batches(all_rows, cfg["retrieval_batch"]):
        items = [[item for item in row["impressed_item_ids"] if book.row(item) is not None] for row in batch]
        contexts = batch_contexts(retriever, book, context_rows, batch)
        values = rank_candidates(retriever, ranker, book, embeddings, [row["query"] for row in batch],
                                 items, contexts, static)
        for row, exposed, scores in zip(batch, items, values, strict=True):
            clicks, purchases = set(row["clicked_item_ids"]), set(row["purchased_item_ids"])
            for item, (ctr, cvr) in zip(exposed, scores, strict=True):
                clicked = item in clicks
                ctr_scores.append(ctr)
                ctr_labels.append(clicked)
                if clicked:
                    cvr_scores.append(cvr)
                    cvr_labels.append(item in purchases)
    return {"ctr": probability_report(ctr_labels, ctr_scores), "cvr_given_click": probability_report(
        cvr_labels, cvr_scores), "logged_exposures": sum(len(row["impressed_item_ids"]) for row in all_rows)}


def write_candidates(out, results, name="candidates.parquet"):
    buffer = []
    with pq.ParquetWriter(out / name, CANDIDATES) as writer:
        for row, candidates, ranked in results:
            buffer.append({"session_id": row["session_id"], "items": [x[0] for x in candidates],
                           "scores": [x[1] for x in candidates], "branches": [x[2] for x in candidates],
                           "reranked": [x[0] for x in ranked], "ranker_scores": [x[1] for x in ranked]})
            if len(buffer) == 128:
                writer.write_table(pa.Table.from_pylist(buffer, schema=CANDIDATES))
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=CANDIDATES))


def retrieve(cfg, mode, seed, split):
    if cfg["profile"] == "smoke" and split == "test":
        raise ValueError("The smoke configuration only supports validation retrieval.")
    root = Path(cfg["output"])
    prepared = root / "prepared"
    path = result_path(root, mode, seed, split)
    meta = {"config": cfg, "mode": mode, "split": split,
            "index": file_hash(root / "index/manifest.json")}
    frozen_path = None
    comparison_path = None
    if mode == "rrf":
        inputs = [result_path(root, source, seed, split) / "candidates.parquet" for source in ("weighted", "bge")]
        meta.update(seed=seed, rank_constant=RRF_K, inputs={str(file): file_hash(file) for file in inputs})
    elif mode not in BASELINES:
        meta.update(seed=seed, checkpoint=file_hash(run_path(root, mode, seed) / "manifest.json"))
        if mode == "rqvae":
            meta["rqvae_index"] = file_hash(residual_index_path(root, seed) / "manifest.json")
        if mode == "vrm_frozen":
            frozen_path = result_path(root, "weighted", seed, split) / "candidates.parquet"
            meta["fixed_candidates"] = file_hash(frozen_path)
        if mode in V3_RANK and cfg.get("v3_joint_parent", "v3_sft") == "v3_sft":
            comparison_path = result_path(root, "v3_sft", seed, split) / "candidates.parquet"
            meta["common_stage1_candidates"] = file_hash(comparison_path)
    with artifact(path, meta) as out:
        if out is None:
            return
        all_rows = list(requests(prepared, split))
        queries = [row for row in all_rows if positives(row)]
        ranker = None
        start_time = perf_counter()
        if mode == "rrf":
            write_candidates(out, fused_candidates(*inputs, cfg["beams"][-1]))
        elif mode == "bm25":
            index = bm25_index(root)
            start_time = perf_counter()
            with sqlite3.connect(index) as db:
                matches = ((r, bm25_search(db, r["query"], cfg["beams"][-1]), []) for r in queries)
                write_candidates(out, matches)
        elif mode == "bge":
            embeddings = np.load(root / "index/embeddings.npy", mmap_mode="r")
            ids = np.load(prepared / "item_ids.npy", mmap_mode="r")
            write_candidates(out, bge_candidates(cfg, ids, embeddings, queries))
        else:
            retriever, book, ranker = load_run(cfg, mode, seed)
            retriever.model.eval()
            embeddings = None
            context_rows = load_contexts(prepared) if mode in V3 else None
            static = None
            if ranker is not None:
                ranker.eval()
                directory = "multifield" if mode == "v3_joint_static" else "index"
                embeddings = np.load(root / directory / "embeddings.npy", mmap_mode="r")
                if mode == "v3_joint_static":
                    static = np.load(root / "products/static.npy", mmap_mode="r")
            frozen = candidate_rows(parquet_rows(frozen_path)) if frozen_path is not None else None
            start_time = perf_counter()
            write_candidates(out, generated(cfg, retriever, book, ranker, embeddings, queries, frozen,
                                            context_rows, static))
        elapsed = perf_counter() - start_time
        if comparison_path is not None:
            fixed = candidate_rows(parquet_rows(comparison_path))
            write_candidates(out, generated(cfg, retriever, book, ranker, embeddings, queries, fixed,
                                            context_rows, static), "stage1_reranked.parquet")
        write_json(out / "timing.json", {"retrieval_seconds": elapsed, "mean_seconds_per_query": elapsed / len(queries)})
        if ranker is not None:
            if mode in V3:
                results = dual_exposure_metrics(cfg, retriever, ranker, book, embeddings, all_rows, context_rows, static)
            else:
                results = exposure_auc(cfg, retriever, ranker, book, embeddings, all_rows)
            write_json(out / "exposure_auc.json", results)
