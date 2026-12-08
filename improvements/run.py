"""Validation-only runner. Full evaluation delegates to the original TSGR scorer."""

import argparse
from pathlib import Path

import numpy as np

from tsgr.data import positives
from tsgr.evaluate import evaluate, paired_interval
from tsgr.exp import read_config
from tsgr.io import artifact, file_hash, parquet_rows, read_json, stable_hash, write_json
from tsgr.retrieve import result_path, retrieve, write_candidates

from .fusion import VARIANTS, build_history, fused_order, query_key, rank_components


SOURCE = Path("runs/lite")
OUTPUT = Path("runs/improvements/fusion-v1")
SEED = 42
GR_MODE = "vrm_joint"
LIMIT = 1000
METRICS = ("Recall@50", "HR@1000")
CANDIDATE_COLUMNS = ["session_id", "items"]


def link_inputs(source, root, split="validation"):
    for folder, names in (
        ("prepared", (f"{split}.parquet", "audit.json", "manifest.json", "item_ids.npy")),
        ("index", ("manifest.json", "embeddings.npy", "prefixes.npy", "offsets.npy",
                   "group_of.npy", "orders.npy", "ranks.npy", "routing.json", "clicks.npy")),
    ):
        target = root / folder
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            link = target / name
            actual = (source / folder / name).resolve(strict=True)
            if link.is_symlink() and link.resolve() == actual:
                continue
            link.symlink_to(actual)


def labeled_requests(root, split="validation"):
    columns = ["session_id", "user_id", "query", "clicked_item_ids", "purchased_item_ids"]
    return [row for row in parquet_rows(root / f"prepared/{split}.parquet", columns) if positives(row)]


def candidate_lists(requests, dense_path, gr_path):
    dense = parquet_rows(dense_path, CANDIDATE_COLUMNS)
    gr = parquet_rows(gr_path, CANDIDATE_COLUMNS)
    for request, a, b in zip(requests, dense, gr, strict=True):
        if a["session_id"] != request["session_id"] or b["session_id"] != request["session_id"]:
            raise ValueError("Candidate sessions do not match evaluation requests.")
        if len(a["items"]) != LIMIT or len(b["items"]) != LIMIT:
            raise ValueError("Expected 1,000 input candidates per source.")
        yield request, a["items"], b["items"]


def choose_variant(rows, is_tuning, dense_path, gr_path, history):
    # The confirmation half never participates in selecting a configuration.
    tuned = {name: [] for name in VARIANTS}
    for use, (request, dense, gr) in zip(is_tuning, candidate_lists(rows, dense_path, gr_path), strict=True):
        if not use:
            continue
        target = list(positives(request))
        ids, components = rank_components((dense, gr, history.get(query_key(request["query"]), ())))
        relevant = np.isin(ids, target)
        for name, weights in VARIANTS.items():
            order, _ = fused_order(components, weights, LIMIT)
            hits = relevant[order]
            tuned[name].append((float(hits[:50].sum()) / len(target), float(hits.any())))
    means = {name: dict(zip(METRICS, np.mean(metric_rows, axis=0).tolist()))
             for name, metric_rows in tuned.items()}
    eligible = [name for name in VARIANTS if means[name]["HR@1000"] >= means["bge"]["HR@1000"]]
    winner = max(eligible, key=lambda name: (means[name]["Recall@50"], means[name]["HR@1000"]))
    return winner, means


def emit(path, metadata, rows):
    with artifact(path, metadata) as out:
        if out is not None:
            write_candidates(out, rows)


def generate(rows, dense_path, gr_path, history, weights=None):
    for row, dense, gr in candidate_lists(rows, dense_path, gr_path):
        if weights is None:
            output = [(item, -rank, -1) for rank, item in enumerate(gr, 1)]
        else:
            ids, components = rank_components((dense, gr, history.get(query_key(row["query"]), ())))
            order, scores = fused_order(components, weights, LIMIT)
            output = [(int(item), float(score), -1) for item, score in zip(ids[order], scores)]
        yield row, output, []


def confirmation(root, report_path, rows, is_tuning, history, chosen, means):
    bge = list(parquet_rows(report_path / "bge.parquet"))
    chosen_rows = list(parquet_rows(report_path / f"{chosen}.parquet"))
    ids = [row["session_id"] for row in rows]
    if ids != [row["session_id"] for row in bge] or ids != [row["session_id"] for row in chosen_rows]:
        raise ValueError("Confirmation metrics do not match request order.")
    users = np.array([row["user_id"] for row in rows])
    seen = np.array([query_key(row["query"]) in history for row in rows])
    report = {"selected_on": "deterministic validation user bucket 0",
              "holdout": "deterministic validation user bucket 1", "chosen": chosen,
              "weights": VARIANTS[chosen], "tuning_requests": int(is_tuning.sum()),
              "confirmation_requests": int((~is_tuning).sum()), "tuning_grid": means,
              "official_validation_report": str(report_path / "metrics.json"), "confirmation_metrics": {}}
    for key, mask in (("all", ~is_tuning), ("with_history", (~is_tuning) & seen),
                      ("without_history", (~is_tuning) & ~seen)):
        if not mask.any():
            continue
        block = {"requests": int(mask.sum())}
        for metric in (*METRICS, "NDCG@20"):
            left = np.array([row[metric] for row in bge])[mask]
            right = np.array([row[metric] for row in chosen_rows])[mask]
            delta = (right - left) * 100
            block[metric] = {"bge": float(left.mean()), "fusion": float(right.mean()),
                             "difference_pp": float(delta.mean()),
                             "user_clustered_95ci_pp": paired_interval(delta, users[mask], 2000, SEED)}
        report["confirmation_metrics"][key] = block
    write_json(root / "selection.json", report)
    print(f"Confirmation report {root / 'selection.json'}", flush=True)


def run(stage):
    root = OUTPUT
    link_inputs(SOURCE, root)
    cfg = read_config("configs/lite_ablations_seed42.yaml")
    cfg["output"] = str(root)
    if stage in ("bge", "all"):
        retrieve(cfg, "bge", SEED, "validation")
    if stage == "bge":
        return
    rows = labeled_requests(root)
    dense = result_path(root, "bge", SEED, "validation") / "candidates.parquet"
    gr = result_path(SOURCE, GR_MODE, SEED, "validation") / "candidates.parquet"
    with artifact(root / "history", {"files": {
            name: file_hash(SOURCE / "prepared" / name) for name in ("stats.parquet", "train.parquet")
    }, "train_time_index_last": 841123, "history_depth": 100, "purchase_weight": 2}) as out:
        if out is not None:
            write_json(out / "index.json", build_history(SOURCE / "prepared"))
    histfile = root / "history/index.json"
    history = read_json(histfile)
    tuning = np.array([stable_hash(SEED, row["user_id"]) % 2 == 0 for row in rows])
    winner, scores = choose_variant(rows, tuning, dense, gr, history)
    print(f"Selected {winner} on tuning subset", flush=True)
    inputs = {"validation": file_hash(root / "prepared/validation.parquet"),
              "dense": file_hash(dense), "gr": file_hash(gr), "history": file_hash(histfile)}
    emit(result_path(root, "tsgr", SEED, "validation"), inputs, generate(rows, dense, gr, history))
    modes = ["bge", "tsgr"]
    if winner != "bge":
        weights = VARIANTS[winner]
        emit(result_path(root, winner, SEED, "validation"), {**inputs, "weights": weights, "rrf_k": 60},
             generate(rows, dense, gr, history, weights))
        modes.append(winner)
    evaluate(cfg, modes, [SEED], "validation")
    reports = list((root / "reports/validation").glob("*/metrics.json"))
    report = next(path.parent for path in reports if set(read_json(path)["summary"]) == set(modes))
    chosen = "bge" if winner == "bge" else f"{winner}-{SEED}"
    confirmation(root, report, rows, tuning, history, chosen, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bge", "fusion", "all"))
    run(parser.parse_args().stage)
