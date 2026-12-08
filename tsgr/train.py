import math
import os
import uuid
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
import random
import torch
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup

from .data import positives, requests, single_target
from .index import FORGE_MAX_ITEMS_PER_SID, Codebook, ResidualCodebook, device, residual_index_path, terms
from .io import artifact, directory_hash, file_hash, parquet_rows, read_json, stable_hash, write_json
from .model import DualValueRanker, Retriever, ValueRanker


ABLATIONS = ("a", "b", "c", "d")
WEIGHTED_ABLATIONS = ("b_weighted", "c_weighted")
EXPOSURE_ABLATIONS = ("b_exposure", "c_exposure", "rqvae")
PRESFT = ("presft_control", "presft")
MULTI = ("single", "equal", "weighted")
VRM = ("vrm_frozen", "vrm_control", "vrm_joint")
V3_RANK = ("v3_joint_title", "v3_joint_static")
V3_PRESFT = "v3_presft"
V3_DPO = "v3_dpo"
V3_DPO_TOP20 = "v3_dpo_top20"
V3_DPO_TOP20_LONG = "v3_dpo_top20_long"
V3_DPO_LISTWISE = "v3_dpo_listwise"
DPO_MODES = (V3_DPO, V3_DPO_TOP20, V3_DPO_TOP20_LONG, V3_DPO_LISTWISE)
V3 = ("v3_sft", "v3_sft_presft", V3_PRESFT) + DPO_MODES + V3_RANK
MODES = ABLATIONS + WEIGHTED_ABLATIONS + EXPOSURE_ABLATIONS + PRESFT + MULTI + VRM + V3
WEIGHTED_LABEL_MODES = WEIGHTED_ABLATIONS + EXPOSURE_ABLATIONS + ("weighted", "vrm_joint", "vrm_control")
PARENTS = {"v3_sft_presft": V3_PRESFT, **dict.fromkeys(DPO_MODES, "v3_sft_presft"),
           **dict.fromkeys(MULTI, "presft"), **dict.fromkeys(VRM, "weighted"),
           **dict.fromkeys(V3_RANK, "v3_sft")}


def batches(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def initialize(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device().type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True


def run_path(root, mode, seed):
    return root / "models" / f"{mode}-{seed}"


def parent_checkpoint(root, mode, seed, cfg=None):
    filename = "pretrained.pt" if mode in MULTI else "backbone.pt"
    parent = (cfg or {}).get("v3_joint_parent", PARENTS[mode]) if mode in V3_RANK else PARENTS[mode]
    return run_path(root, parent, seed) / filename


def load_run(cfg, mode, seed, require_checkpoint=True):
    initialize(seed)
    root = Path(cfg["output"])
    prefix = mode.split("_", 1)[0]
    book = (ResidualCodebook(root, seed) if mode == "rqvae"
            else Codebook(root, prefix if prefix in ABLATIONS else "c", seed))
    retriever = Retriever(cfg, book.sizes)
    ranker = ValueRanker(retriever.model.config.hidden_size, 512).to(device()) if mode in (
        "vrm_frozen", "vrm_joint") else None
    if mode in V3_RANK:
        sizes = read_json(root / "products/static_sizes.json") if mode == "v3_joint_static" else []
        ranker = DualValueRanker(retriever.model.config.hidden_size, 512, sizes).to(device())
    path = run_path(root, mode, seed)
    backbone = None
    if require_checkpoint and mode != "vrm_frozen":
        backbone = path / "backbone.pt"
    elif mode in PARENTS:
        backbone = parent_checkpoint(root, mode, seed, cfg)
    if backbone is not None:
        retriever.model.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
    if require_checkpoint and ranker is not None:
        ranker.load_state_dict(torch.load(path / "ranker.pt", map_location="cpu", weights_only=True))
    return retriever, book, ranker


def row_labels(row, mode, book, seed):
    if row.get("task") == "title":
        return [(row["text"], "title", book.encode(row["row"], ()), 1.0)]
    if mode in V3:
        clicks, purchases = set(row["clicked_item_ids"]), set(row["purchased_item_ids"])
        weights = [(index, 3 if item in purchases else 2 if item in clicks else 1)
                   for item in sorted(set(row["impressed_item_ids"]))
                   if (index := book.row(item)) is not None]
        terms_for_query = frozenset(terms(row["query"]))
        total = sum(weight for _, weight in weights)
        return [(row["query"], "query", book.encode(index, terms_for_query), weight / total)
                for index, weight in weights]
    targets = positives(row)
    choices = [(item, book.row(item)) for item in sorted(targets)]
    present = {item: index for item, index in choices if index is not None}
    if not present:
        return []
    if mode not in WEIGHTED_LABEL_MODES and mode != "equal":
        item = single_target(row, present, seed)
        present = {item: present[item]}
    weights = ([3 if item in row["purchased_item_ids"] else 2 for item in present]
               if mode in WEIGHTED_LABEL_MODES else [1] * len(present))
    if mode in EXPOSURE_ABLATIONS:
        weak_items = set(row["impressed_item_ids"]) - targets
        for item in sorted(weak_items, key=lambda item: (stable_hash(seed, row["session_id"], item), item)):
            index = book.row(item)
            if index is not None:
                present[item] = index
                weights.append(1)
                break
    query_terms = frozenset(terms(row["query"]))
    total = sum(weights)
    return [(row["query"], "query", book.encode(index, query_terms), weight / total)
            for index, weight in zip(present.values(), weights)]


def title_rows(prepared, rows, book):
    observed = set()
    for row in rows:
        observed.update(positives(row))
    return [{"task": "title", "text": row["item_title"], "row": index}
            for index, row in enumerate(parquet_rows(prepared / "catalog.parquet", ["item_id", "item_title"]))
            if row["item_id"] in observed and book.ids[index] == row["item_id"]]


def ranking_rows(row, book, seed):
    clicks = set(row["clicked_item_ids"])
    items = [item for item in row["impressed_item_ids"] if book.row(item) is not None]
    negative = sorted((item for item in items if item not in clicks),
                      key=lambda item: (stable_hash(seed, row["session_id"], item), item))[:16]
    return [(book.row(item), int(item in clicks)) for item in items if item in clicks] + [
        (book.row(item), 0) for item in negative]


def ranking_inputs(retriever, book, title_vectors, queries, rows):
    width = max(map(len, rows))
    indices = np.zeros((len(rows), width), dtype=np.int64)
    mask = np.zeros(indices.shape, dtype=bool)
    sid_values = np.zeros((*indices.shape, 3), dtype=np.int64)
    for index, (query, items) in enumerate(zip(queries, rows)):
        if not items:
            continue
        query_terms = frozenset(terms(query))
        indices[index, :len(items)] = items
        mask[index, :len(items)] = True
        sid_values[index, :len(items)] = [book.encode(item, query_terms) for item in items]
    positions = torch.tensor(sid_values, device=device())
    tokens = torch.stack([tokens[positions[..., layer]] for layer, tokens in enumerate(retriever.levels)], dim=-1)
    features = torch.as_tensor(title_vectors[indices], dtype=torch.float32, device=device())
    return tokens, features, torch.as_tensor(mask, device=device())


def rank_loss(retriever, ranker, book, vectors, examples):
    queries, pairs = zip(*examples)
    items = [[item for item, _ in row] for row in pairs]
    tokens, features, mask = ranking_inputs(retriever, book, vectors, queries, items)
    target = [label for row in pairs for _, label in row]
    logits = ranker(retriever, queries, tokens, features)
    return F.binary_cross_entropy_with_logits(logits[mask], torch.tensor(target, dtype=torch.float32,
                                                                           device=device()), reduction="sum")


def load_contexts(prepared):
    return {row["session_id"]: row for row in parquet_rows(prepared / "contexts.parquet")}


def batch_contexts(retriever, book, context_rows, rows):
    if context_rows is None:
        return None
    return [retriever.context_tokens(context_rows[row["session_id"]], book) for row in rows]


def v3_rank_features(retriever, book, vectors, static, queries, rows):
    tokens, features, mask = ranking_inputs(retriever, book, vectors, queries, rows)
    side = None
    if static is not None:
        values = np.zeros((*mask.shape, static.shape[-1]), dtype=np.int32)
        for i, row in enumerate(rows):
            values[i, :len(row)] = static[row]
        side = torch.as_tensor(values, device=device())
    return tokens, features, side, mask


def v3_rank_examples(rows, book):
    examples = []
    for row in rows:
        clicks, purchases = set(row["clicked_item_ids"]), set(row["purchased_item_ids"])
        pairs = [(index, item in clicks, item in purchases)
                 for item in sorted(set(row["impressed_item_ids"]))
                 if (index := book.row(item)) is not None]
        examples.append(pairs)
    return examples


def v3_rank_loss(retriever, ranker, book, vectors, static, rows, pairs, contexts, totals):
    queries = [row["query"] for row in rows]
    indices = [[index for index, _, _ in items] for items in pairs]
    tokens, features, side, mask = v3_rank_features(retriever, book, vectors, static, queries, indices)
    logits = ranker(retriever, queries, tokens, features, side, contexts)[mask]
    labels = logits.new_tensor([(click, purchase) for items in pairs for _, click, purchase in items])
    ctr = F.binary_cross_entropy_with_logits(logits[:, 0], labels[:, 0], reduction="sum") / totals[0]
    clicked = labels[:, 0].bool()
    cvr = F.binary_cross_entropy_with_logits(logits[clicked, 1], labels[clicked, 1], reduction="sum")
    return ctr + cvr / max(1, totals[1])


def validation_metrics(cfg, retriever, book, validation, context_rows=None):
    recall_sum = 0.0
    hit_count = 0
    for batch in batches(validation, cfg["retrieval_batch"]):
        queries = [row["query"] for row in batch]
        contexts = batch_contexts(retriever, book, context_rows, batch)
        results = retriever.search(queries, book, cfg["beams"], contexts) if contexts is not None else (
            retriever.search(queries, book, cfg["beams"]))
        for row, candidates in zip(batch, results):
            target = positives(row)
            items = [item for item, *_ in candidates[:1000]]
            recall_sum += len(target.intersection(items[:50])) / len(target)
            hit_count += not target.isdisjoint(items)
    return recall_sum / len(validation), hit_count / len(validation)


@torch.inference_mode()
def validation_loss(cfg, retriever, book, validation, mode, seed):
    # Compare the exposure and weighted runs on the same click/purchase targets.
    if mode in EXPOSURE_ABLATIONS:
        mode = "weighted"
    total_loss = 0.0
    request_count = 0
    batch_size = cfg["microbatch"]
    for batch in batches(validation, batch_size):
        targets = [labels for row in batch if (labels := row_labels(row, mode, book, seed))]
        request_count += len(targets)
        flat = [example for labels in targets for example in labels]
        for micro in batches(flat, batch_size):
            texts, tasks, labels, weights = zip(*micro)
            losses = retriever.target_loss(list(texts), list(tasks), labels)
            total_loss += (losses * losses.new_tensor(weights)).sum().item()
    if not request_count:
        raise ValueError("Validation loss requires at least one target in the catalog.")
    return total_loss / request_count, request_count


@torch.inference_mode()
def joint_validation(cfg, retriever, ranker, book, vectors, static, rows, contexts):
    from .evaluate import purchase_measures
    from .retrieve import generated

    recall, coverage = 0.0, 0
    totals = {"PurchaseNDCG@20": 0.0, "PurchaseHR@20": 0.0, "PurchaseHR@1000": 0.0}
    purchase_count = 0
    for row, candidates, ranked in generated(cfg, retriever, book, ranker, vectors, rows,
                                             context_rows=contexts, static=static):
        items = [item for item, *_ in candidates]
        relevant = positives(row)
        recall += len(relevant.intersection(items[:50])) / len(relevant)
        coverage += not relevant.isdisjoint(items[:1000])
        if purchased := set(row["purchased_item_ids"]):
            purchase_count += 1
            top = [item for item, *_ in ranked[:20]]
            result = purchase_measures(top, purchased, (20,))
            totals["PurchaseNDCG@20"] += result["PurchaseNDCG@20"]
            totals["PurchaseHR@20"] += result["PurchaseHR@20"]
            totals["PurchaseHR@1000"] += not purchased.isdisjoint(items[:1000])
    if not purchase_count:
        raise ValueError("Joint validation needs requests with purchases.")
    return {"Recall@50": recall / len(rows), "HR@1000": coverage / len(rows),
            **{key: value / purchase_count for key, value in totals.items()}}


def save_training_checkpoint(path, model, ranker, record):
    temp = path.with_suffix(".tmp")
    try:
        state = {**record, "backbone": model.state_dict()}
        if ranker is not None:
            state["ranker"] = ranker.state_dict()
        torch.save(state, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fit(cfg, mode, seed):
    if mode == V3_DPO_LISTWISE:
        from .listwise_dpo import fit_listwise

        return fit_listwise(cfg, seed, mode)
    if mode in DPO_MODES:
        from .dpo import fit_dpo

        return fit_dpo(cfg, seed, mode)
    if mode == V3_PRESFT:
        from .presft_train import fit_presft

        return fit_presft(cfg, mode, seed)
    root = Path(cfg["output"])
    prepared = root / "prepared"
    path = run_path(root, mode, seed)
    base = Path(cfg["qwen"])
    meta = {"mode": mode, "seed": seed, "config": cfg, "model_hashes": directory_hash(base),
            "index": file_hash(root / "index/manifest.json")}
    if mode == "a":
        meta["random_order_protocol"] = "seeded_permutation_of_item_ids"
    if mode == "d":
        meta.update(random_order_protocol="seeded_permutation_with_circular_assignment",
                    max_items_per_sid=FORGE_MAX_ITEMS_PER_SID)
    if mode in PRESFT:
        meta["pretraining_protocol"] = "mixed_pretraining_then_query_sft"
    if mode in PARENTS:
        meta["parent"] = file_hash(parent_checkpoint(root, mode, seed, cfg))
    if mode in WEIGHTED_ABLATIONS + EXPOSURE_ABLATIONS:
        meta["prepared"] = file_hash(prepared / "manifest.json")
    if mode in V3:
        meta["prepared"] = file_hash(prepared / "manifest.json")
        if mode == "v3_joint_static":
            meta["multifield"] = file_hash(root / "multifield/manifest.json")
            meta["products"] = file_hash(root / "products/manifest.json")
    if mode == "rqvae":
        meta["rqvae_index"] = file_hash(residual_index_path(root, seed) / "manifest.json")
    with artifact(path, meta) as out:
        if out is None:
            return
        checkpoints = path.parent / "checkpoints" / path.name / uuid.uuid4().hex
        checkpoints.mkdir(parents=True)
        best_checkpoint = checkpoints / "best.pt"
        print(f"Training checkpoints: {checkpoints}", flush=True)
        retriever, book, ranker = load_run(cfg, mode, seed, require_checkpoint=False)
        model = retriever.model
        if mode == "vrm_frozen":
            model.requires_grad_(False).eval()
        else:
            model.train()
        params = [param for param in model.parameters() if param.requires_grad]
        if ranker is not None:
            params.extend(ranker.parameters())
        optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], fused=device().type == "cuda")
        rows = list(requests(prepared, "train", ranking=mode in VRM))
        if mode not in VRM + V3:
            rows = [row for row in rows if positives(row)]
        context_rows = load_contexts(prepared) if mode in V3 else None
        ranking = None
        if ranker is not None and mode not in V3:
            ranking = {}
            for row in rows:
                if items := ranking_rows(row, book, seed):
                    ranking[row["session_id"]] = (row["query"], items)
            if mode == "vrm_frozen":
                rows = [row for row in rows if row["session_id"] in ranking]
        vector_dir = "multifield" if mode == "v3_joint_static" else "index"
        vectors = np.load(root / vector_dir / "embeddings.npy", mmap_mode="r") if ranker is not None else None
        static = np.load(root / "products/static.npy", mmap_mode="r") if mode == "v3_joint_static" else None
        validation = [r for r in requests(prepared, "validation") if positives(r)]
        title_data = title_rows(prepared, rows, book) if mode == "presft" else []
        if mode == "presft" and not title_data:
            raise ValueError("Pre-SFT requires at least one observed title.")
        effective = cfg["effective_batch"]
        checkpoint_steps = cfg.get("checkpoint_steps", 1000)
        epoch_steps = math.ceil(len(rows) / effective)
        steps = epoch_steps * cfg["epochs"]
        validation_steps = cfg.get("rqvae_validation_steps") if mode == "rqvae" else None
        if mode in V3:
            validation_steps = cfg.get("v3_validation_steps")
            if cfg.get("v3_validation_requests"):
                validation = sorted(validation, key=lambda row: stable_hash(seed, row["session_id"]))[
                    :cfg["v3_validation_requests"]]
        steps = min(steps, cfg.get("max_steps", steps))
        selection_step = cfg.get("v3_control_selection_step") if mode == "v3_sft_presft" else None
        if selection_step is not None and not 0 < selection_step <= steps:
            raise ValueError("The control selection step must fall within training.")
        if mode in PRESFT and steps <= epoch_steps:
            raise ValueError("Pre-SFT comparison requires updates in both training phases.")
        schedule = get_cosine_schedule_with_warmup(optimizer, cfg["warmup_steps"], steps)
        step, best = 0, -1.0
        history = []
        rng = random.Random(seed)
        title_rng = random.Random(seed)
        for epoch in range(cfg["epochs"]):
            rng.shuffle(rows)
            epoch_rows = rows
            if mode == "presft" and epoch == 0:
                epoch_rows = [title_data[title_rng.randrange(len(title_data))] if index % 2 == 0 else row
                              for index, row in enumerate(rows)]
            for batch_step, batch in enumerate(batches(epoch_rows, effective), start=1):
                step += 1
                optimizer.zero_grad(set_to_none=True)
                loss_total = 0.0
                if mode != "vrm_frozen":
                    contexts = batch_contexts(retriever, book, context_rows, batch)
                    labels_by_request = [row_labels(row, mode, book, seed) for row in batch]
                    target_count = sum(map(bool, labels_by_request))
                    flat = [(request_number, example) for request_number, labels in enumerate(labels_by_request)
                            for example in labels]
                    for micro in batches(flat, cfg["microbatch"]):
                        texts, tasks, labels, weights = zip(*(example for _, example in micro))
                        if contexts is None:
                            losses = retriever.target_loss(list(texts), list(tasks), labels)
                        else:
                            grouped = [(number, [entry[2] for _, entry in examples])
                                       for number, examples in groupby(micro, key=lambda pair: pair[0])]
                            losses = retriever.packed_target_loss(
                                [batch[number]["query"] for number, _ in grouped],
                                [contexts[number] for number, _ in grouped], [sids for _, sids in grouped])
                        loss = (losses * torch.tensor(weights, device=device())).sum() / target_count
                        loss.backward()
                        loss_total += loss.detach().item()
                if ranking is not None:
                    examples = [ranking[row["session_id"]] for row in batch if row["session_id"] in ranking]
                    count = sum(len(items) for _, items in examples)
                    for micro in batches(examples, cfg["microbatch"]):
                        loss = rank_loss(retriever, ranker, book, vectors, micro) / count
                        loss.backward()
                        loss_total += loss.detach().item()
                if mode in V3_RANK:
                    pairs = v3_rank_examples(batch, book)
                    totals = (sum(map(len, pairs)), sum(click for items in pairs for _, click, _ in items))
                    width = min(cfg["microbatch"], cfg.get("v3_rank_microbatch", 16))
                    for start in range(0, len(batch), width):
                        stop = start + width
                        if not any(pairs[start:stop]):
                            continue
                        loss = v3_rank_loss(retriever, ranker, book, vectors, static, batch[start:stop],
                                            pairs[start:stop], contexts[start:stop], totals)
                        loss = cfg.get("rank_weight", 1.0) * loss
                        loss.backward()
                        loss_total += loss.detach().item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                schedule.step()
                history.append({"step": step, "epoch": epoch + 1, "loss": loss_total})
                if step == 1 or step % 10 == 0 or step == steps:
                    print(f"{mode} seed={seed} step={step}/{steps} loss={loss_total:.5f}", flush=True)
                if step % checkpoint_steps == 0 or step == selection_step:
                    save_training_checkpoint(checkpoints / f"step-{step}.pt", model, ranker, history[-1])
                if validation_steps:
                    should_validate = step % validation_steps == 0
                else:
                    should_validate = batch_step == epoch_steps
                if should_validate or step == steps or step == selection_step:
                    model.eval()
                    start_validation = perf_counter()
                    if mode == "presft" and epoch == 0:
                        torch.save(model.state_dict(), out / "pretrained.pt")
                    if mode == "vrm_frozen":
                        # Frozen mode keeps the parent's generator and selects the final click head.
                        score = float(epoch)
                    elif ranker is not None and mode in V3_RANK and cfg.get("v3_purchase_validation"):
                        ranker.eval()
                        metrics = joint_validation(cfg, retriever, ranker, book, vectors, static,
                                                   validation, context_rows)
                        ranker.train()
                        score = metrics["PurchaseNDCG@20"]
                        history[-1]["validation"] = metrics
                        values = " ".join(f"{name}={value:.6f}" for name, value in metrics.items())
                        print(f"{mode} seed={seed} step={step}/{steps} validation {values} "
                              f"seconds={perf_counter() - start_validation:.1f}", flush=True)
                    else:
                        score, hr_at_1000 = validation_metrics(cfg, retriever, book, validation, context_rows)
                        history[-1]["validation_recall_at_50"] = score
                        message = f"{mode} seed={seed} validation Recall@50={score:.6f}"
                        if validation_steps:
                            message += f" step={step}/{steps}"
                        if cfg["beams"][-1] >= 1000:
                            history[-1]["validation_hr_at_1000"] = hr_at_1000
                            message += f" HR@1000={hr_at_1000:.6f}"
                        if cfg.get("log_validation_loss", False) and mode not in V3:
                            loss, request_count = validation_loss(cfg, retriever, book, validation, mode, seed)
                            history[-1].update(val_loss=loss, val_loss_requests=request_count)
                            message += f" val_loss={loss:.6f} val_loss_requests={request_count}"
                        print(message, flush=True)
                    if score > best and (mode not in PRESFT or epoch > 0):
                        save_training_checkpoint(best_checkpoint, model, ranker, {**history[-1], "score": score})
                        best = score
                        best_step = step
                        print(f"Saved best checkpoint at step {step}: {best_checkpoint}", flush=True)
                    if mode != "vrm_frozen" and step < steps:
                        model.train()
                if step >= steps:
                    break
            if step >= steps:
                break
        # Keep the completed artifact format used by retrieval and downstream training.
        exported_checkpoint = (checkpoints / f"step-{selection_step}.pt"
                               if selection_step is not None else best_checkpoint)
        state = torch.load(exported_checkpoint, map_location="cpu", weights_only=True)
        if mode != "vrm_frozen":
            torch.save(state["backbone"], out / "backbone.pt")
        if ranker is not None:
            torch.save(state["ranker"], out / "ranker.pt")
        write_json(out / "training.json", history)
        checkpoint_meta = {"step": state["step"], "hashes": {
            file.name: file_hash(file) for file in sorted(out.glob("*.pt"))}}
        if selection_step is not None:
            checkpoint_meta["best_validation_step"] = best_step
            print(f"Exporting matched comparison checkpoint from step {selection_step}: {exported_checkpoint}",
                  flush=True)
        write_json(out / "checkpoint.json", checkpoint_meta)
        retriever.tokenizer.save_pretrained(out / "tokenizer")
