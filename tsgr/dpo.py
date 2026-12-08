"""Offline DPO on same-request purchase and click preferences."""

import math
import random
import uuid
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup

from .data import requests
from .index import device, terms
from .io import artifact, file_hash, parquet_rows, read_json, write_json
from .train import (PARENTS, V3_DPO, V3_DPO_TOP20, V3_DPO_TOP20_LONG, batch_contexts, batches, load_contexts, load_run,
                    parent_checkpoint, run_path, save_training_checkpoint)


PAIR_SCHEMA = pa.schema([
    ("session_id", pa.int64()), ("query", pa.string()), ("context", pa.list_(pa.int64())),
    ("chosen_item", pa.int64()), ("rejected_item", pa.int64()),
    ("chosen_sid", pa.list_(pa.int64(), 3)), ("rejected_sid", pa.list_(pa.int64(), 3)),
    ("chosen_rank", pa.int32()), ("rejected_rank", pa.int32()),
    ("reference_margin", pa.float32()),
])


PAIR_DATASETS = {V3_DPO: "dpo_pairs", V3_DPO_TOP20: "dpo_pairs_top20",
                 V3_DPO_TOP20_LONG: "dpo_pairs_top20"}


def top20_priority(chosen_rank, rejected_rank):
    if rejected_rank <= 20 < chosen_rank <= 50:
        return 0
    if rejected_rank < chosen_rank <= 20:
        return 1
    return 2


def closest_pair(candidates, bought, clicked_only, rank_gap=100, prefer_top20=False):
    # Ranks are one-based and follow the frozen generator's original order.
    positives, negatives = [], []
    for rank, (item, *_) in enumerate(candidates, 1):
        if item in bought:
            positives.append((rank, item))
        elif item in clicked_only:
            negatives.append((rank, item))
    if not positives or not negatives:
        return None, bool(positives), bool(negatives)

    def sort_key(pair):
        chosen_rank, rejected_rank = pair[0][0], pair[1][0]
        gap = abs(chosen_rank - rejected_rank)
        priority = top20_priority(chosen_rank, rejected_rank) if prefer_top20 and gap <= rank_gap else 2
        return priority, gap, min(chosen_rank, rejected_rank), pair

    return min(((a, b) for a in positives for b in negatives), key=sort_key), True, True


def pair_margins(retriever, rows):
    queries, contexts, sids = [], [], []
    for row in rows:
        queries.extend((row["query"], row["query"]))
        contexts.extend((row["context"], row["context"]))
        sids.extend((row["chosen_sid"], row["rejected_sid"]))
    # target_loss averages the per-level NLL. DPO uses total sequence log probabilities.
    log_probs = -len(retriever.levels) * retriever.target_loss(
        queries, ["query"] * len(queries), sids, contexts)
    chosen, rejected = log_probs.reshape(-1, 2).unbind(dim=1)
    return chosen - rejected


def dpo_loss(policy_margin, reference_margin, beta):
    return -F.logsigmoid(beta * (policy_margin - reference_margin))


def pair_metadata(cfg, seed, mode=V3_DPO):
    root = Path(cfg["output"])
    return {
        "protocol": ("purchase_vs_click_top20_priority_v1" if mode != V3_DPO
                     else "purchase_vs_click_same_beam_pool_v1"),
        "seed": seed,
        "parent": file_hash(parent_checkpoint(root, mode, seed, cfg)),
        "prepared": file_hash(root / "prepared/manifest.json"),
        "train": file_hash(root / "prepared/train.parquet"),
        "contexts": file_hash(root / "prepared/contexts.parquet"),
        "index": file_hash(root / "index/manifest.json"),
        "qwen": cfg["qwen"], "query_tokens": cfg["query_tokens"],
        "beams": cfg["beams"], "rank_gap": cfg["dpo_pair_rank_gap"],
    }


@torch.inference_mode()
def prepare_pairs(cfg, seed, mode=V3_DPO):
    root = Path(cfg["output"])
    prepared = root / "prepared"
    meta = pair_metadata(cfg, seed, mode)
    rank_gap = meta["rank_gap"]
    if type(rank_gap) is not int or rank_gap <= 0:
        raise ValueError("dpo_pair_rank_gap must be a positive integer.")
    pair_microbatch = cfg["microbatch"] // 2
    if pair_microbatch < 1:
        raise ValueError("Reference scoring needs a microbatch of at least two SID sequences.")
    with artifact(root / PAIR_DATASETS[mode], meta) as out:
        if out is None:
            return
        rows = []
        for row in requests(prepared, "train"):
            bought = set(row["purchased_item_ids"])
            if bought:
                clicked_only = set(row["clicked_item_ids"]) - bought
                if clicked_only:
                    rows.append({"session_id": row["session_id"], "query": row["query"],
                                 "bought": bought, "clicked_only": clicked_only})
        retriever, book, _ = load_run(cfg, PARENTS[mode], seed)
        retriever.model.eval()
        context_rows = load_contexts(prepared)
        counts = Counter(eligible_requests=len(rows), purchase_recalled=0, clicked_only_recalled=0,
                         both_recalled=0, outside_rank_gap=0, identical_sid=0, pairs=0, purchase_below=0)
        priorities = Counter(cross_top20=0, inverted_within_top20=0, fallback=0)
        gaps = []
        started = perf_counter()
        with pq.ParquetWriter(out / "train.parquet", PAIR_SCHEMA) as writer:
            buffer = []
            processed = 0
            for batch in batches(rows, cfg["retrieval_batch"]):
                contexts = batch_contexts(retriever, book, context_rows, batch)
                candidates = retriever.search([row["query"] for row in batch], book, cfg["beams"], contexts)
                for row, context, pool in zip(batch, contexts, candidates, strict=True):
                    pair, hit_buy, hit_click = closest_pair(pool, row["bought"], row["clicked_only"], rank_gap,
                                                           prefer_top20=mode != V3_DPO)
                    counts["purchase_recalled"] += hit_buy
                    counts["clicked_only_recalled"] += hit_click
                    if pair is None:
                        continue
                    counts["both_recalled"] += 1
                    (buy_rank, chosen), (click_rank, rejected) = pair
                    gap = abs(buy_rank - click_rank)
                    if gap > rank_gap:
                        counts["outside_rank_gap"] += 1
                        continue
                    query_terms = frozenset(terms(row["query"]))
                    chosen_sid = book.encode(book.row(chosen), query_terms)
                    rejected_sid = book.encode(book.row(rejected), query_terms)
                    if chosen_sid == rejected_sid:
                        counts["identical_sid"] += 1
                        continue
                    buffer.append({"session_id": row["session_id"], "query": row["query"], "context": context,
                                   "chosen_item": chosen, "rejected_item": rejected, "chosen_sid": chosen_sid,
                                   "rejected_sid": rejected_sid, "chosen_rank": buy_rank, "rejected_rank": click_rank})
                    counts["pairs"] += 1
                    counts["purchase_below"] += buy_rank > click_rank
                    category = ("cross_top20", "inverted_within_top20", "fallback")
                    priorities[category[top20_priority(buy_rank, click_rank)]] += 1
                    gaps.append(gap)
                processed += len(batch)
                if len(buffer) >= 256 or (processed == len(rows) and buffer):
                    ready = []
                    for micro in batches(buffer, pair_microbatch):
                        margins = pair_margins(retriever, micro)
                        if not torch.isfinite(margins).all():
                            raise ValueError("Non-finite frozen reference margin.")
                        for pair, margin in zip(micro, margins.tolist(), strict=True):
                            ready.append({**pair, "reference_margin": margin})
                    writer.write_table(pa.Table.from_pylist(ready, schema=PAIR_SCHEMA))
                    buffer.clear()
                if processed % 2000 < len(batch) or processed == len(rows):
                    print(f"DPO pairs: {processed:,}/{len(rows):,} requests, kept={counts['pairs']:,}", flush=True)
        audit = {**counts, **priorities, "expected_updates": math.ceil(counts["pairs"] / cfg["effective_batch"]),
                 "max_rank_gap": rank_gap, "median_rank_gap": float(np.median(gaps)) if gaps else None,
                 "seconds": perf_counter() - started}
        write_json(out / "audit.json", audit)
        print(f"DPO pair audit: {audit}", flush=True)


def fit_dpo(cfg, seed, mode=V3_DPO):
    root = Path(cfg["output"])
    pair_path = root / PAIR_DATASETS[mode]
    meta = pair_metadata(cfg, seed, mode)
    if read_json(pair_path / "manifest.json") != meta:
        raise ValueError("DPO pair metadata differs from this configuration. Rebuild the pairs first.")
    rows = list(parquet_rows(pair_path / "train.parquet"))
    if not rows:
        raise ValueError(f"No DPO pairs passed the filters. Inspect {pair_path / 'audit.json'}.")
    beta = cfg["dpo_beta"]
    rate = cfg["dpo_learning_rate"]
    if not (math.isfinite(beta) and beta > 0 and math.isfinite(rate) and rate > 0):
        raise ValueError("DPO beta and learning rate must be positive and finite.")
    effective, micro = cfg["effective_batch"], cfg["microbatch"] // 2
    if micro < 1:
        raise ValueError("DPO needs a microbatch of at least two SID sequences.")
    steps_per_epoch = math.ceil(len(rows) / effective)
    if steps_per_epoch < 2:
        raise ValueError(f"Too few DPO pairs for a usable pilot. Inspect {pair_path / 'audit.json'}.")
    epochs = cfg.get("dpo_epochs", 1)
    if type(epochs) is not int or (epochs < 2 if mode == V3_DPO_TOP20_LONG else epochs != 1):
        raise ValueError("Expected multiple DPO passes for top20-long, or one for the original modes.")
    steps = steps_per_epoch * epochs
    path = run_path(root, mode, seed)
    meta.update(mode=mode, config=cfg, pairs=file_hash(pair_path / "train.parquet"))
    with artifact(path, meta) as out:
        if out is None:
            return
        retriever, _, _ = load_run(cfg, mode, seed, require_checkpoint=False)
        model = retriever.model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=device().type == "cuda")
        warmup = min(cfg["warmup_steps"], steps_per_epoch // 10)
        checkpoints = path.parent / "checkpoints" / path.name / uuid.uuid4().hex
        checkpoints.mkdir(parents=True)
        print(f"DPO training: {len(rows):,} pairs, {epochs} passes, {steps} updates. Checkpoints: {checkpoints}",
              flush=True)
        rng = random.Random(seed)
        history = []
        for epoch in range(1, epochs + 1):
            # Repeat the original one-pass LR schedule while keeping AdamW's state.
            schedule = get_cosine_schedule_with_warmup(optimizer, warmup, steps_per_epoch)
            rng.shuffle(rows)
            for batch_step, batch in enumerate(batches(rows, effective), 1):
                step = (epoch - 1) * steps_per_epoch + batch_step
                optimizer.zero_grad(set_to_none=True)
                loss_total = torch.zeros((), device=device())
                for pairs in batches(batch, micro):
                    policy = pair_margins(retriever, pairs)
                    reference = policy.new_tensor([row["reference_margin"] for row in pairs])
                    loss = dpo_loss(policy, reference, beta).sum() / len(batch)
                    loss.backward()
                    loss_total += loss.detach()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                record = {"step": step, "epoch": epoch, "loss": loss_total.item(), "grad_norm": norm.item()}
                history.append(record)
                if step == 1 or step % 10 == 0 or batch_step == steps_per_epoch:
                    print(f"{mode} seed={seed} step={step}/{steps} loss={record['loss']:.6f}", flush=True)
                if step % cfg.get("checkpoint_steps", 700) == 0 or batch_step == steps_per_epoch:
                    save_training_checkpoint(checkpoints / f"step-{step}.pt", model, None, record)
        torch.save(model.state_dict(), out / "backbone.pt")
        retriever.tokenizer.save_pretrained(out / "tokenizer")
        write_json(out / "training.json", history)
        write_json(out / "checkpoint.json", {"step": steps, "hashes": {"backbone.pt": file_hash(out / "backbone.pt")}})
