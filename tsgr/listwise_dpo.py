"""Build same-request preference lists and train the V3 retriever."""

import math
import random
import uuid
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import get_cosine_schedule_with_warmup

from .data import positives, requests
from .dpo_rewards import SCALE_COLUMN, WEIGHTED_DATASET, prepare_reward_weights, reward_metadata
from .evaluate import measures, purchase_measures
from .index import Codebook, device, terms
from .io import artifact, file_hash, read_json, stable_hash, write_json
from .retrieve import generated
from .train import (batch_contexts, batches, load_contexts, load_run, parent_checkpoint, run_path,
                    save_training_checkpoint)


RELATIONS = ("purchase_over_click", "click_over_exposure")
DATASET = "dpo_listwise"
SID = pa.list_(pa.int64(), 3)
SCHEMA = pa.schema([
    ("session_id", pa.int64()), ("query", pa.string()), ("chosen_item", pa.int64()),
    ("rejected_items", pa.list_(pa.int64())), ("chosen_sid", SID), ("rejected_sids", pa.list_(SID)),
])
ROLLOUT_SCHEMA = SCHEMA.append(pa.field("chosen_rank", pa.int32())).append(
    pa.field("rejected_ranks", pa.list_(pa.int32())))
PURCHASE_RANK_BANDS = ("21-50", "51-100", "1-20", "101-1000")


def rollout_inputs(cfg, seed):
    from .export_train_candidates import export_metadata, shards

    source = Path(cfg["dpo_listwise_rollout"])
    manifest = read_json(source / "manifest.json")
    expected = export_metadata({**cfg, "retrieval_batch": manifest["retrieval_batch"]}, seed)
    parts = list(shards(source, expected))
    if manifest != {**expected, "shards": len(parts), "candidates": expected["requests"] * 1000}:
        raise ValueError("The train rollout must match the SFT checkpoint, prepared data and index.")
    if cfg["dpo_listwise_parent_step"] != expected["sft_step"] or cfg.get("dpo_listwise_reward_weighted"):
        raise ValueError("Rollout DPO requires the rollout's SFT checkpoint and unweighted preferences.")
    return expected, parts


def dataset_metadata(cfg, seed):
    root = Path(cfg["output"])
    limit = cfg["dpo_listwise_max_negatives"]
    if type(limit) is not int or limit < 2:
        raise ValueError("dpo_listwise_max_negatives must be an integer of at least two.")
    metadata = {
        "protocol": "logged_listwise_dpo_v1", "split": "train", "seed": seed, "max_negatives": limit,
        "train": file_hash(root / "prepared/train.parquet"),
        "contexts": file_hash(root / "prepared/contexts.parquet"),
        "index": file_hash(root / "index/manifest.json"),
    }
    if "dpo_listwise_rollout" in cfg:
        rollout, _ = rollout_inputs(cfg, seed)
        metadata.update(protocol="rollout_purchase_listwise_dpo_v1",
                        rollout=file_hash(Path(cfg["dpo_listwise_rollout"]) / "manifest.json"),
                        sft_step=rollout["sft_step"], backbone=rollout["backbone"])
    return metadata


def request_lists(row, book, seed, limit):
    clicked = set(row["clicked_item_ids"])
    if not clicked:
        return
    purchased = set(row["purchased_item_ids"])
    clicked_only = clicked - purchased
    exposed_only = set(row["impressed_item_ids"]) - clicked - purchased
    query_terms = frozenset(terms(row["query"]))
    encoded = {}

    def sid(item):
        if item not in encoded:
            index = book.row(item)
            encoded[item] = book.encode(index, query_terms) if index is not None else None
        return encoded[item]

    for relation, positives, negatives in zip(RELATIONS, (purchased, clicked), (clicked_only, exposed_only)):
        pool = sorted(negatives)
        if not pool:
            continue
        for chosen in sorted(positives):
            chosen_sid = sid(chosen)
            if chosen_sid is None:
                continue
            rng = random.Random(stable_hash(seed, relation, row["session_id"], chosen))
            sampled = rng.sample(pool, min(limit, len(pool)))
            seen = {chosen_sid}
            items, sids = [], []
            for item in sampled:
                code = sid(item)
                if code is not None and code not in seen:
                    items.append(item)
                    sids.append(code)
                    seen.add(code)
            # Fill any slots lost to catalog coverage or SID collisions.
            if len(items) < min(limit, len(pool)):
                for item in pool:
                    code = sid(item)
                    if code is not None and code not in seen:
                        items.append(item)
                        sids.append(code)
                        seen.add(code)
                        if len(items) == limit:
                            break
            if items:
                yield relation, {
                    "session_id": row["session_id"], "query": row["query"], "chosen_item": chosen,
                    "rejected_items": items, "chosen_sid": chosen_sid, "rejected_sids": sids,
                }


def prepare_listwise(cfg, seed):
    root = Path(cfg["output"])
    meta = dataset_metadata(cfg, seed)
    with artifact(root / DATASET, meta) as out:
        if out is None:
            return
        book = Codebook(root, "c", seed)
        counts = {relation: Counter() for relation in RELATIONS}
        buffers = {relation: [] for relation in RELATIONS}
        with ExitStack() as stack:
            writers = {relation: stack.enter_context(
                pq.ParquetWriter(out / f"{relation}.parquet", SCHEMA, compression="zstd"))
                for relation in RELATIONS}
            for request_count, row in enumerate(requests(root / "prepared", "train"), 1):
                for relation, example in request_lists(row, book, seed, meta["max_negatives"]):
                    counts[relation][len(example["rejected_items"])] += 1
                    buffer = buffers[relation]
                    buffer.append(example)
                    if len(buffer) == 8192:
                        writers[relation].write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                        buffer.clear()
                if request_count % 100_000 == 0:
                    print(f"Listwise DPO: {request_count:,} training requests scanned", flush=True)
            for relation, buffer in buffers.items():
                if buffer:
                    writers[relation].write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
        audit = {relation: {"groups": sum(histogram.values()), "negatives_per_group": dict(sorted(histogram.items()))}
                 for relation, histogram in counts.items()}
        if any(not stats["groups"] for stats in audit.values()):
            raise ValueError(f"Both preference relations require examples: {audit}")
        write_json(out / "audit.json", {"training_requests": request_count, **audit})


def prepare_training_lists(cfg, seed):
    if "dpo_listwise_rollout" in cfg:
        return prepare_rollout_lists(cfg, seed)
    prepare_listwise(cfg, seed)
    if cfg.get("dpo_listwise_reward_weighted"):
        dataset = Path(cfg["output"]) / DATASET
        prepare_reward_weights(cfg, seed, [dataset / f"{relation}.parquet" for relation in RELATIONS])


def purchase_rank_priority(rank):
    if 21 <= rank <= 50:
        return 0
    if 51 <= rank <= 100:
        return 1
    return 2 if rank <= 20 else 3


def rollout_purchase_list(row, candidates, book, limit):
    purchased = set(row["purchased_item_ids"])
    if not purchased:
        return None
    clicked_only = set(row["clicked_item_ids"]) - purchased
    negatives = [(rank, item) for rank, item in enumerate(candidates[:20], 1) if item in clicked_only]
    if not negatives:
        return None
    choices = [(rank, item) for rank, item in enumerate(candidates, 1)
               if item in purchased and rank > negatives[0][0]]
    if not choices:
        return None
    query_terms = frozenset(terms(row["query"]))
    encoded_negatives = [(rank, item, book.encode(index, query_terms)) for rank, item in negatives
                         if (index := book.row(item)) is not None]
    for rank, item in sorted(choices, key=lambda choice: (purchase_rank_priority(choice[0]), choice[0])):
        index = book.row(item)
        if index is None:
            continue
        chosen_sid = book.encode(index, query_terms)
        seen = {chosen_sid}
        rejected = []
        for negative_rank, negative_item, sid in encoded_negatives:
            if negative_rank >= rank or len(rejected) == limit:
                break
            if sid not in seen:
                rejected.append((negative_rank, negative_item, sid))
                seen.add(sid)
        if rejected:
            ranks, items, sids = zip(*rejected)
            return {"session_id": row["session_id"], "query": row["query"], "chosen_item": item,
                    "rejected_items": items, "chosen_sid": chosen_sid, "rejected_sids": sids,
                    "chosen_rank": rank, "rejected_ranks": ranks}
    return None


def prepare_rollout_lists(cfg, seed):
    root = Path(cfg["output"])
    meta = dataset_metadata(cfg, seed)
    rollout, parts = rollout_inputs(cfg, seed)
    with artifact(root / DATASET, meta) as out:
        if out is None:
            return
        book = Codebook(root, "c", seed)
        training = pq.read_table(root / "prepared/train.parquet",
                                 columns=["session_id", "query", "clicked_item_ids", "purchased_item_ids"])
        rank_bands, negatives = Counter(), Counter()
        with pq.ParquetWriter(out / f"{RELATIONS[0]}.parquet", ROLLOUT_SCHEMA, compression="zstd") as writer:
            for path, shard in parts:
                if read_json(path / "manifest.json") != shard:
                    raise ValueError(f"Rollout shard metadata differs at {path}.")
                candidates = pq.read_table(path / "candidates.parquet", columns=["session_id", "items"])
                labels = training.slice(shard["start"], shard["stop"] - shard["start"])
                if not candidates[0].equals(labels[0]):
                    raise ValueError(f"Rollout session IDs differ from training data at {path}.")
                rows = []
                for i, row in enumerate(labels.to_pylist()):
                    if not row["purchased_item_ids"] or not row["clicked_item_ids"]:
                        continue
                    example = rollout_purchase_list(row, candidates[1][i].as_py(), book, meta["max_negatives"])
                    if example:
                        rank_bands[PURCHASE_RANK_BANDS[purchase_rank_priority(example["chosen_rank"])]] += 1
                        negatives[len(example["rejected_items"])] += 1
                        rows.append(example)
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=ROLLOUT_SCHEMA))
                if (shard["shard"] + 1) % 40 == 0:
                    print(f"Rollout DPO: {shard['stop']:,} training requests scanned", flush=True)
        groups = sum(negatives.values())
        if not groups:
            raise ValueError("No eligible purchase preferences in the rollout.")
        write_json(out / "audit.json", {"training_requests": rollout["requests"], RELATIONS[0]: {
            "groups": groups, "pairs": sum(size * count for size, count in negatives.items()),
            "negatives_per_group": dict(sorted(negatives.items())), "chosen_rank_bands": dict(rank_bands)},
            "optimizer_steps_per_epoch": math.ceil(groups / cfg["effective_batch"])})


def sequence_batches(rows, weights, capacity):
    """Keep each positive and its negatives in the same forward pass."""
    start, used = 0, 0
    for i, row in enumerate(rows):
        size = 1 + len(row["rejected_sids"])
        if size > capacity:
            raise ValueError("A preference list cannot fit in a training microbatch.")
        if used + size > capacity:
            yield rows[start:i], weights[start:i]
            start, used = i, 0
        used += size
    if used:
        yield rows[start:], weights[start:]


def listwise_loss(policy_logps, reference_logps, sizes, beta, reward_scales=None):
    scores = beta * (policy_logps - reference_logps)
    lists = pad_sequence(scores.split(sizes), batch_first=True, padding_value=-torch.inf)
    if reward_scales is not None:
        width = lists.size(1) - 1
        scales = scores.new_tensor([values + [1.0] * (width - len(values)) for values in reward_scales])
        margins = (lists[:, 1:] - lists[:, :1]) * scales
        return torch.logsumexp(torch.cat((torch.zeros_like(lists[:, :1]), margins), dim=1), dim=1)
    return torch.logsumexp(lists, dim=1) - lists[:, 0]


@torch.inference_mode()
def listwise_validation(cfg, policy, book, rows, context_rows):
    totals = Counter()
    purchase_count = 0
    for row, candidates, _ in generated(cfg, policy, book, None, None, rows, context_rows=context_rows):
        items = [item for item, *_ in candidates]
        targets = measures(items, positives(row), (50, 1000))
        for metric in ("Recall@50", "HR@1000"):
            totals[metric] += targets[metric]
        if purchased := set(row["purchased_item_ids"]):
            totals.update(purchase_measures(items[:20], purchased, (20,)))
            purchase_count += 1
    return {metric: total / (purchase_count if metric.startswith("Purchase") else len(rows))
            for metric, total in totals.items()}


def fit_listwise(cfg, seed, mode):
    root = Path(cfg["output"])
    dataset = root / DATASET
    data_meta = dataset_metadata(cfg, seed)
    if read_json(dataset / "manifest.json") != data_meta:
        raise ValueError("Listwise dataset metadata differs from this configuration. Rebuild the dataset.")
    relations = RELATIONS[:1] if "dpo_listwise_rollout" in cfg else RELATIONS
    files = [dataset / f"{relation}.parquet" for relation in relations]
    columns = ["session_id", "query", "chosen_sid", "rejected_sids"]
    reward_weighted = cfg.get("dpo_listwise_reward_weighted", False)
    if reward_weighted:
        weighted = root / WEIGHTED_DATASET
        if read_json(weighted / "manifest.json") != reward_metadata(cfg, seed, files):
            raise ValueError("Reward data differs from this configuration. Rebuild the reward scales.")
        files = [weighted / path.name for path in files]
        columns.append(SCALE_COLUMN)
    tables = [pq.read_table(path, columns=columns) for path in files]
    counts = [table.num_rows for table in tables]
    if min(counts) == 0:
        raise ValueError("Each configured preference relation requires examples.")
    examples = pa.concat_tables(tables).combine_chunks()
    # Give each active relation equal total weight across the epoch.
    relation_weights = [1 / len(relations)] * len(relations)
    weights = np.repeat(len(examples) / (len(relations) * np.asarray(counts)), counts).astype(np.float32)
    beta, rate = cfg["dpo_beta"], cfg["dpo_learning_rate"]
    effective, micro = cfg["effective_batch"], cfg["microbatch"]
    epochs = cfg["dpo_epochs"]
    if type(epochs) is not int or epochs <= 0 or micro <= data_meta["max_negatives"]:
        raise ValueError("Listwise DPO requires positive epochs and a microbatch large enough for a full list.")
    if not (math.isfinite(beta) and beta > 0 and math.isfinite(rate) and rate > 0):
        raise ValueError("Listwise DPO beta and learning rate must be positive and finite.")
    schedule_steps = math.ceil(len(examples) / effective) * epochs
    steps = cfg.get("dpo_max_steps", schedule_steps)
    interval = cfg.get("dpo_validation_every")
    if type(steps) is not int or not 0 < steps <= schedule_steps:
        raise ValueError("DPO step limit must be within the full training schedule.")
    if "dpo_validation_steps" in cfg:
        validation_steps = cfg["dpo_validation_steps"]
        if (interval is not None or not isinstance(validation_steps, list) or not validation_steps
                or any(type(step) is not int or not 1 <= step <= steps for step in validation_steps)
                or validation_steps != sorted(set(validation_steps)) or validation_steps[-1] != steps):
            raise ValueError("DPO validation steps must be increasing, include the final step, "
                             "and be configured without a validation interval.")
    elif interval is None:
        validation_steps = sorted({step * steps // 7 for step in range(1, 8)} - {0})
    else:
        if type(interval) is not int or interval <= 0:
            raise ValueError("DPO validation interval must be a positive integer.")
        validation_steps = [*range(interval, steps, interval), steps]
    path = run_path(root, mode, seed)
    parent = parent_checkpoint(root, mode, seed, cfg)
    parent_step = cfg["dpo_listwise_parent_step"]
    if read_json(parent.with_name("manifest.json")).get("step") != parent_step:
        raise ValueError(f"Expected SFT step {parent_step} at {parent}.")
    prepared = root / "prepared"
    meta = {**data_meta, "mode": mode, "config": cfg, "data": {p.name: file_hash(p) for p in files},
            "parent": file_hash(parent), "parent_step": parent_step, "relation_weights": relation_weights,
            "validation": file_hash(prepared / "validation.parquet"), "validation_steps": validation_steps,
            "selection_metric": "PurchaseNDCG@20"}
    with artifact(path, meta) as out:
        if out is None:
            return
        validation = [row for row in requests(prepared, "validation") if positives(row)]
        validation_purchases = sum(bool(row["purchased_item_ids"]) for row in validation)
        if not validation_purchases or cfg["beams"][-1] < 1000:
            raise ValueError("Listwise validation needs purchase requests and 1,000 candidates.")
        policy, book, _ = load_run(cfg, mode, seed, require_checkpoint=False)
        reference = deepcopy(policy)
        reference.model.eval().requires_grad_(False)
        policy.model.train()
        context_rows = load_contexts(prepared)
        optimizer = torch.optim.AdamW(policy.model.parameters(), lr=rate, fused=device().type == "cuda")
        warmup = min(cfg["warmup_steps"], schedule_steps // 10)
        schedule = get_cosine_schedule_with_warmup(optimizer, warmup, schedule_steps)
        rng = np.random.default_rng(seed)
        history = []
        checkpoints = path.parent / "checkpoints" / path.name / uuid.uuid4().hex
        best_record, stale_validations = None, 0
        completed_validations = 0
        stopped_early = False
        print(f"{mode}: {dict(zip(relations, counts))}, {steps:,} updates. Checkpoints: {checkpoints}",
              flush=True)
        print(f"Validation steps: {validation_steps}; {len(validation):,} requests "
              f"({validation_purchases:,} with purchases); SFT start: step {parent_step}", flush=True)
        if steps < schedule_steps:
            print(f"Training ends at step {steps}; learning-rate schedule spans {schedule_steps} steps.", flush=True)
        for epoch in range(1, epochs + 1):
            for indices in batches(rng.permutation(len(examples)), effective):
                rows = examples.take(indices).to_pylist()
                optimizer.zero_grad(set_to_none=True)
                loss_total = torch.zeros((), device=device())
                for group, group_weights in sequence_batches(rows, weights[indices], micro):
                    queries = [row["query"] for row in group]
                    contexts = batch_contexts(policy, book, context_rows, group)
                    labels = [[tuple(sid) for sid in (row["chosen_sid"], *row["rejected_sids"])]
                              for row in group]
                    sizes = [len(sids) for sids in labels]
                    with torch.no_grad():
                        ref = -len(reference.levels) * reference.packed_target_loss(queries, contexts, labels)
                    logps = -len(policy.levels) * policy.packed_target_loss(queries, contexts, labels)
                    scales = [row[SCALE_COLUMN] for row in group] if reward_weighted else None
                    losses = listwise_loss(logps, ref, sizes, beta, scales)
                    loss = (losses * torch.as_tensor(group_weights, device=device())).sum() / len(rows)
                    loss.backward()
                    loss_total += loss.detach()
                norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                step = len(history) + 1
                record = {"step": step, "epoch": epoch, "loss": loss_total.item(), "grad_norm": norm.item()}
                history.append(record)
                if step == 1 or step % 10 == 0 or step == steps:
                    print(f"{mode} seed={seed} step={step}/{steps} loss={record['loss']:.6f}", flush=True)
                if step in validation_steps:
                    policy.model.eval()
                    started = perf_counter()
                    metrics = listwise_validation(cfg, policy, book, validation, context_rows)
                    record["validation"] = metrics
                    record["validation_seconds"] = perf_counter() - started
                    values = " ".join(f"{key}={value:.6f}" for key, value in metrics.items())
                    print(f"{mode} step={step}/{steps} validation {values} "
                          f"seconds={record['validation_seconds']:.1f}", flush=True)
                    checkpoints.mkdir(parents=True, exist_ok=True)
                    save_training_checkpoint(checkpoints / f"step-{step}.pt", policy.model, None, record)
                    score = metrics["PurchaseNDCG@20"]
                    if best_record is None or score > best_record["validation"]["PurchaseNDCG@20"]:
                        best_record, stale_validations = record, 0
                    else:
                        stale_validations += 1
                    completed_validations += 1
                    if step < steps and completed_validations >= 6 and stale_validations >= 2:
                        stopped_early = True
                        print(f"Early stop at step {step}; best validation step {best_record['step']}", flush=True)
                        break
                    policy.model.train()
                if step == steps:
                    break
            if stopped_early or step == steps:
                break
        best_path = checkpoints / f"step-{best_record['step']}.pt"
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        torch.save(best["backbone"], out / "backbone.pt")
        policy.tokenizer.save_pretrained(out / "tokenizer")
        write_json(out / "training.json", history)
        write_json(out / "checkpoint.json", {
            "step": best_record["step"], "last_step": step, "max_steps": steps, "stopped_early": stopped_early,
            "selection_metric": meta["selection_metric"], "validation": best_record["validation"],
            "hashes": {"backbone.pt": file_hash(out / "backbone.pt")},
        })
        print(f"Exported step {best_record['step']} after {step} updates "
              f"with PurchaseNDCG@20={best_record['validation']['PurchaseNDCG@20']:.6f}", flush=True)
