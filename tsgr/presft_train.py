"""Train the rebuilt-SID model on a shuffled union of the five Pre-SFT tasks."""

import json
import math
import os
import uuid
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup

from .data import positives, requests
from .index import device, terms
from .io import artifact, directory_hash, file_hash, parquet_rows, stable_hash, write_json
from .presft_v3 import TASKS


class Tasks:
    def __init__(self, retriever, book, prepared, item_ids):
        self.retriever, self.book = retriever, book
        self.tokenizer = retriever.tokenizer
        self.contexts = {r["session_id"]: r for r in parquet_rows(prepared / "contexts.parquet")}
        self.titles = {r["item_id"]: r["item_title"]
                       for r in parquet_rows(prepared / "catalog.parquet", ["item_id", "item_title"])
                       if r["item_id"] in item_ids and r["item_title"]}
        self.limit = int(retriever.cfg["query_tokens"])
        self.collaboration = self.encode("购买过此商品的用户也购买了：", None)
        self.recommendation = self.encode("根据历史行为推荐商品。", None)
        self.title_suffix = self.encode("\n商品标题：", None)

    def encode(self, text, limit):
        return self.tokenizer.encode(text, add_special_tokens=False,
                                     truncation=limit is not None, max_length=limit)

    def sid(self, item, query=None):
        row = self.book.row(item)
        return self.book.encode(row, frozenset(terms(query)) if query is not None else ())

    def example(self, row):
        r = self.retriever
        task, item = row["task"], row["target"]
        if task == "encoding":
            return r.prefix["title"] + self.encode(self.titles[item], self.limit) + r.suffix, self.sid(item)
        if task == "retrieval":
            q = row["query"]
            return r.prefix["query"] + self.encode(q, self.limit) + r.suffix, self.sid(item, q)
        if task == "collaboration":
            trigger = row["trigger"]
            sid = [r.token_ids[level][value] for level, value in enumerate(self.sid(trigger))]
            title = self.titles.get(trigger)
            text = self.encode(title, self.limit) if title else []
            target_title = self.encode(self.titles.get(item) or "", self.limit)
            return (r.prefix["title"] + text + sid + self.collaboration + target_title + r.suffix,
                    self.sid(item))
        context = r.context_tokens(self.contexts[row["session_id"]], self.book)
        if task == "recommendation":
            return self.recommendation + context + r.suffix, self.sid(item)
        prompt = r.prefix["query"] + self.encode(row["query"], self.limit) + context + self.title_suffix
        return prompt, self.encode(self.titles[item], self.limit) + [self.tokenizer.eos_token_id]

    def outputs(self, sequences):
        batch = self.tokenizer.pad({"input_ids": sequences}, return_tensors="pt").to(device())
        batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        return self.retriever.model.model(**batch, use_cache=False).last_hidden_state

    def sid_loss(self, examples):
        r = self.retriever
        sequences = [prompt + [r.token_ids[level][value] for level, value in enumerate(sid[:-1])]
                     for prompt, sid in examples]
        hidden = self.outputs(sequences)[:, -len(r.levels):]
        target = torch.tensor([sid for _, sid in examples], device=device())
        logits = [r.logits(hidden[:, level], level) for level in range(len(r.levels))]
        loss = torch.stack([F.cross_entropy(score, target[:, level], reduction="none")
                            for level, score in enumerate(logits)]).mean(dim=0)
        return loss, torch.stack([score.argmax(dim=-1) for score in logits], dim=1) == target

    def title_loss(self, examples):
        sequences = [prompt + title[:-1] for prompt, title in examples]
        hidden = self.outputs(sequences)
        target_hidden = torch.cat([row[-len(title):] for row, (_, title) in zip(hidden, examples, strict=True)])
        targets = torch.tensor([token for _, title in examples for token in title], device=device())
        scores = self.retriever.model.get_output_embeddings()(target_hidden)
        losses = F.cross_entropy(scores.float(), targets, reduction="none")
        return torch.stack([chunk.mean() for chunk in losses.split([len(title) for _, title in examples])])


def task_batches(table, indices, tasks, microbatch):
    from .train import batches

    for micro in batches(indices, microbatch):
        grouped = defaultdict(list)
        for row in table.take(pa.array(micro)).to_pylist():
            grouped[row["task"]].append(tasks.example(row))
        for task, examples in grouped.items():
            for group in batches(examples, 8 if task == "personalization" else microbatch):
                yield task, group


@torch.inference_mode()
def validate(cfg, tasks, table, rows):
    from .train import batches

    summaries = defaultdict(lambda: {"examples": 0, "loss": 0.0})
    diagnostics = (task_batches(table, np.arange(len(table)), tasks, cfg["microbatch"])
                   if table is not None else ())
    for task, examples in diagnostics:
        summary = summaries[task]
        summary["examples"] += len(examples)
        if task == "personalization":
            loss = tasks.title_loss(examples)
        else:
            loss, hits = tasks.sid_loss(examples)
            summary.setdefault("layer_hits", np.zeros(hits.shape[1], dtype=np.int64))
            summary["layer_hits"] += hits.sum(dim=0).cpu().numpy()
            summary["exact_hits"] = summary.get("exact_hits", 0) + hits.all(dim=1).sum().item()
        summary["loss"] += loss.sum().item()
    for summary in summaries.values():
        count = summary["examples"]
        summary["loss"] /= count
        if "layer_hits" in summary:
            summary["teacher_forced_layer_accuracy"] = (summary.pop("layer_hits") / count).tolist()
            summary["sid_exact_match"] = summary.pop("exact_hits") / count

    recall, hit, buy_hit, buy_count = 0.0, 0, 0, 0
    for batch in batches(rows, cfg["retrieval_batch"]):
        candidates = tasks.retriever.search([row["query"] for row in batch], tasks.book, cfg["beams"])
        for row, output in zip(batch, candidates, strict=True):
            items = [item for item, *_ in output]
            relevant, bought = positives(row), set(row["purchased_item_ids"])
            recall += len(relevant.intersection(items[:50])) / len(relevant)
            hit += not relevant.isdisjoint(items[:1000])
            buy_hit += not bought.isdisjoint(items[:1000])
            buy_count += bool(bought)
    return {"tasks": dict(summaries), "requests": len(rows),
            "Recall@50": recall / len(rows), "HR@1000": hit / len(rows),
            "PurchaseHR@1000": buy_hit / buy_count if buy_count else None}


def validation_subset(rows, count, seed):
    if count >= len(rows):
        return rows
    ordered = sorted(rows, key=lambda row: (row["time_index"], row["session_id"]))
    strata = defaultdict(list)
    for i, row in enumerate(ordered):
        strata[i * 4 // len(ordered), bool(row["purchased_item_ids"])].append(row)
    quotas = {key: divmod(count * len(group), len(rows)) for key, group in strata.items()}
    remainder = count - sum(size for size, _ in quotas.values())
    extra = set(sorted(quotas, key=lambda key: (-quotas[key][1], key))[:remainder])
    selected = []
    for key, group in strata.items():
        ranked = sorted(group, key=lambda row: (stable_hash(seed, row["session_id"]), row["session_id"]))
        selected.extend(ranked[:quotas[key][0] + (key in extra)])
    return sorted(selected, key=lambda row: (row["time_index"], row["session_id"]))


def validation_score(metrics):
    return metrics["HR@1000"], metrics["Recall@50"]


def run_validation(cfg, tasks, table, rows, record, steps, scope):
    start = perf_counter()
    metrics = validate(cfg, tasks, table, rows)
    metrics["seconds"] = perf_counter() - start
    record["validation" if scope == "full" else "validation_subset"] = metrics
    print(f"v3_presft seed={cfg['seed']} step={record['step']}/{steps} validation_{scope} "
          f"{json.dumps(metrics)}", flush=True)
    return metrics


def sample_tasks(table, size_for_task, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for task in TASKS:
        indices = pc.indices_nonzero(pc.equal(table["task"], task)).to_numpy()
        if not len(indices):
            raise ValueError(f"No Pre-SFT examples for {task}.")
        count = min(len(indices), max(1, size_for_task(task, len(indices))))
        selected.append(rng.choice(indices, size=count, replace=False))
    return table.take(pa.array(np.sort(np.concatenate(selected))))


def sample_training(table, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("v3_presft_train_fraction must be in (0, 1].")
    if fraction == 1:
        return table
    return sample_tasks(table, lambda _, size: math.floor(size * fraction), seed)


def task_counts(table):
    return {row["values"]: row["counts"] for row in pc.value_counts(table["task"]).to_pylist()}


def sample_diagnostics(table, train_counts, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("v3_presft_diagnostic_fraction must be in (0, 1].")
    return sample_tasks(table, lambda task, _: math.floor(train_counts[task] * fraction + 0.5), seed)


def fit_presft(cfg, mode, seed):
    from .train import batches, load_run, run_path, save_training_checkpoint

    root = Path(cfg["output"])
    prepared, samples = root / "prepared", root / "presft_data"
    path = run_path(root, mode, seed)
    meta = {"mode": mode, "seed": seed, "config": cfg, "samples": file_hash(samples / "manifest.json"),
            "validation_protocol": "fixed_subset_then_full_retrieval_comparison_v2",
            "model_hashes": directory_hash(Path(cfg["qwen"])), "index": file_hash(root / "index/manifest.json")}
    with artifact(path, meta) as out:
        if out is None:
            return
        checkpoints = path.parent / "checkpoints" / path.name / uuid.uuid4().hex
        checkpoints.mkdir(parents=True)
        print(f"Training checkpoints: {checkpoints}", flush=True)
        retriever, book, _ = load_run(cfg, mode, seed, require_checkpoint=False)
        model = retriever.model
        train = sample_training(pq.read_table(samples / "train.parquet"),
                                cfg.get("v3_presft_train_fraction", 1.0), seed)
        train_counts = task_counts(train)
        validation = pq.read_table(samples / "validation.parquet")
        if "v3_presft_diagnostic_fraction" in cfg:
            validation = sample_diagnostics(validation, train_counts, cfg["v3_presft_diagnostic_fraction"], seed)
        validation_rows = [row for row in requests(prepared, "validation") if positives(row)]
        quick_rows = validation_subset(validation_rows, cfg.get("v3_presft_validation_requests", 5000), seed)
        item_ids = set()
        for table in (train, validation):
            item_ids.update(pc.unique(table["target"]).to_pylist())
            item_ids.update(pc.unique(table["trigger"]).drop_null().to_pylist())
        tasks = Tasks(retriever, book, prepared, item_ids)
        effective = cfg["effective_batch"]
        epochs = cfg["v3_presft_epochs"]
        checkpoint_steps = cfg.get("checkpoint_steps", 1000)
        steps = math.ceil(len(train) / effective) * epochs
        print(f"{mode} seed={seed} training examples={len(train)} tasks={json.dumps(train_counts)} "
              f"steps={steps}", flush=True)
        print(f"{mode} seed={seed} validation retrieval subset={len(quick_rows)} "
              f"retrieval full={len(validation_rows)} diagnostics={json.dumps(task_counts(validation))}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], fused=device().type == "cuda")
        schedule = get_cosine_schedule_with_warmup(optimizer, cfg["warmup_steps"], steps)
        rng = np.random.default_rng(seed)
        best, step, history = (-1.0, -1.0), 0, []
        best_record = None
        best_path = checkpoints / "best.pt"
        for epoch in range(1, epochs + 1):
            model.train()
            for indices in batches(rng.permutation(len(train)), effective):
                step += 1
                optimizer.zero_grad(set_to_none=True)
                loss_total = 0.0
                for task, examples in task_batches(train, indices, tasks, cfg["microbatch"]):
                    loss = tasks.title_loss(examples) if task == "personalization" else tasks.sid_loss(examples)[0]
                    loss = loss.sum() / len(indices)
                    loss.backward()
                    loss_total += loss.detach().item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                record = {"step": step, "epoch": epoch, "loss": loss_total}
                history.append(record)
                if step == 1 or step % 10 == 0 or step == steps:
                    print(f"{mode} seed={seed} step={step}/{steps} loss={loss_total:.5f}", flush=True)
                if step % checkpoint_steps == 0:
                    save_training_checkpoint(checkpoints / f"step-{step}.pt", model, None, record)
                if step % cfg["v3_validation_steps"] == 0 and step < steps:
                    model.eval()
                    metrics = run_validation(cfg, tasks, None, quick_rows, record, steps, "subset")
                    score = validation_score(metrics)
                    if score > best:
                        best = score
                        best_record = record
                        save_training_checkpoint(best_path, model, None, record)
                    model.train()
        model.eval()
        final_record = history[-1]
        final_metrics = run_validation(cfg, tasks, validation, validation_rows, final_record, steps, "full")
        if best_record is None:
            save_training_checkpoint(best_path, model, None, final_record)
        else:
            finalist = checkpoints / "final-candidate.pt"
            save_training_checkpoint(finalist, model, None, final_record)
            previous = torch.load(best_path, map_location="cpu", weights_only=True)
            model.load_state_dict(previous["backbone"])
            del previous
            best_metrics = run_validation(cfg, tasks, validation, validation_rows, best_record, steps, "full")
            if validation_score(final_metrics) > validation_score(best_metrics):
                os.replace(finalist, best_path)
            else:
                save_training_checkpoint(best_path, model, None, best_record)
                finalist.unlink()
        state = torch.load(best_path, map_location="cpu", weights_only=True)
        print(f"Selected Pre-SFT step {state['step']} on full validation: {best_path}", flush=True)
        torch.save(state["backbone"], out / "backbone.pt")
        write_json(out / "checkpoint.json", {"step": state["step"],
                   "validation": state["validation"], "hashes": {"backbone.pt": file_hash(out / "backbone.pt")}})
        write_json(out / "training.json", history)
        retriever.tokenizer.save_pretrained(out / "tokenizer")
