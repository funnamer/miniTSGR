import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import positives, requests
from .index import Codebook, ResidualCodebook, terms
from .io import artifact, file_hash, parquet_rows, read_json, write_json
from .retrieve import BASELINES, result_path
from .train import V3


def measures(items, target, cuts):
    relevant = np.fromiter((item in target for item in items), dtype=bool)
    metrics = {}
    for k in cuts:
        found = int(relevant[:k].sum())
        metrics[f"HR@{k}"] = float(found > 0)
        metrics[f"Recall@{k}"] = found / len(target)
    weights = 1 / np.log2(np.arange(2, 22))
    metrics["NDCG@20"] = float(np.dot(relevant[:20], weights[:min(len(items), 20)])
                               / weights[:min(len(target), 20)].sum())
    return metrics


def purchase_measures(items, target, cuts):
    relevance = np.fromiter((item in target for item in items), dtype=bool)
    discounts = 1 / np.log2(np.arange(2, max(cuts) + 2))
    metrics = {}
    for k in cuts:
        flags = relevance[:k]
        metrics[f"PurchaseHR@{k}"] = float(flags.any())
        metrics[f"PurchaseNDCG@{k}"] = float((flags * discounts[:len(flags)]).sum() /
                                            discounts[:min(k, len(target))].sum())
    return metrics


def metrics_for_run(path, queries, book, cuts, target_groups, clicks, purchase_metrics=False):
    per_request = []
    reranked = []
    branch_counts = Counter()
    prefix_total = 0
    category_total = 0
    candidate_total = 0
    exposure = path / "exposure_auc.json"
    has_exposure = exposure.exists()
    purchase_rows = {"generated": [], "reranked": []}
    labeled_candidates, all_candidates = 0, 0
    found_by_frequency = {name: [0, 0] for name in ("0", "1-4", "5+")}
    for start, (row, candidates) in enumerate(zip(queries, parquet_rows(path / "candidates.parquet"), strict=True)):
        session = row["session_id"]
        items = candidates["items"]
        if candidates["session_id"] != session or len(items) != len(set(items)):
            raise ValueError(f"Misaligned session or duplicate candidate at {path}, session {session}")
        indices = np.searchsorted(book.ids, items)
        if len(indices) and (indices.max() >= len(book.ids) or np.any(book.ids[indices] != items)):
            raise ValueError(f"Out-of-catalog candidate at {path}, session {session}")
        target = positives(row)
        candidate_groups = book.group_of[indices]
        prefix_total += bool(target_groups[start].intersection(candidate_groups))
        target_categories = {book.prefixes[group, 0] for group in target_groups[start]}
        category_total += bool(target_categories.intersection(book.prefixes[candidate_groups, 0]))
        candidate_total += len(items)
        branch_counts.update(candidates["branches"])
        record = {"session_id": session, **measures(items, target, cuts)}
        per_request.append(record)
        ordered = candidates["reranked"]
        if ordered or has_exposure:
            if len(ordered) != len(items) or set(ordered) != set(items):
                raise ValueError(f"Rerank candidate pool changed at {path}, session {session}")
            reranked.append({"session_id": session, **measures(ordered, target, cuts)})
        if purchase_metrics:
            exposed = set(row["impressed_item_ids"])
            labeled_candidates += len(exposed.intersection(items))
            all_candidates += len(items)
            if purchased := set(row["purchased_item_ids"]):
                for variant, ranking in (("generated", items), ("reranked", ordered)):
                    if variant == "reranked" and not has_exposure:
                        continue
                    purchase_rows[variant].append(purchase_measures(ranking, purchased, cuts))
        retrieved = set(candidates["items"][:50])
        for item in positives(row):
            position = book.row(item)
            count = clicks[position] if position is not None else 0
            bucket = "0" if count == 0 else ("1-4" if count < 5 else "5+")
            found_by_frequency[bucket][0] += int(item in retrieved)
            found_by_frequency[bucket][1] += 1
    report = {"candidate_mean": candidate_total / len(queries),
              "prefix_hit_rate_at_level_1": category_total / len(queries),
              "prefix_hit_rate_at_level_2": prefix_total / len(queries),
              "branch_counts": dict(sorted(branch_counts.items()))}
    elapsed = path / "timing.json"
    if elapsed.exists():
        report.update(read_json(elapsed))
    if has_exposure:
        report["logged_exposure_auc"] = read_json(exposure)
    if purchase_metrics:
        report["candidate_exposure_coverage"] = (labeled_candidates / all_candidates if all_candidates else None)
        fixed = path / "stage1_reranked.parquet"
        if fixed.exists():
            purchase_rows.update({"stage1_generated": [], "stage1_reranked": []})
            for row, result in zip(queries, parquet_rows(fixed), strict=True):
                items, ordered = result["items"], result["reranked"]
                if row["session_id"] != result["session_id"] or len(items) != len(set(items)) or (
                        len(ordered) != len(items) or set(items) != set(ordered)):
                    raise ValueError(f"Misaligned shared Stage 1 pool at {path}.")
                if purchased := set(row["purchased_item_ids"]):
                    purchase_rows["stage1_generated"].append(purchase_measures(items, purchased, cuts))
                    purchase_rows["stage1_reranked"].append(purchase_measures(ordered, purchased, cuts))
        report["logged_purchase_retrieval"] = {
            variant: {"requests": len(rows), "metrics": {
                metric: float(np.mean([row[metric] for row in rows])) for metric in rows[0]}}
            for variant, rows in purchase_rows.items() if rows}
    report["positive_recall_at_50_by_stats_clicks"] = {
        key: {"recall": found / count if count else None, "positive_pairs": count}
        for key, (found, count) in found_by_frequency.items()}
    return per_request, reranked, report


def metric_array(rows):
    names = list(rows[0])[1:]
    return names, np.asarray([[row[name] for name in names] for row in rows], dtype=np.float64)


def paired_interval(delta, users, samples, seed):
    unique, inverse = np.unique(users, return_inverse=True)
    sums = np.zeros(len(unique))
    np.add.at(sums, inverse, delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(samples):
        take = rng.integers(0, len(unique), size=len(unique))
        result.append(float(sums[take].sum() / counts[take].sum()))
    return np.percentile(result, [2.5, 97.5]).tolist()


def pool_overlap(left, right):
    count = identical = 0
    overlap_sum = 0.0
    left_rows = parquet_rows(left / "candidates.parquet", ["session_id", "items"])
    right_rows = parquet_rows(right / "candidates.parquet", ["session_id", "items"])
    for a, b in zip(left_rows, right_rows, strict=True):
        if a["session_id"] != b["session_id"]:
            raise ValueError("Candidate pools cover different requests.")
        first, second = set(a["items"]), set(b["items"])
        union = first | second
        overlap_sum += len(first & second) / len(union) if union else 1.0
        identical += first == second
        count += 1
    return {"mean_jaccard": overlap_sum / count, "identical_pools": identical, "requests": count}


def compare_purchase(control, treatment, queries, cuts, cfg, fixed_stage1=False):
    filename = "stage1_reranked.parquet" if fixed_stage1 else "candidates.parquet"
    ranking = "reranked" if fixed_stage1 else "items"
    columns = ["session_id", "items"] + (["reranked"] if fixed_stage1 else [])
    sources = [parquet_rows(path / filename, columns) for path in (control, treatment)]
    users, deltas = [], []
    for row, before, after in zip(queries, *sources, strict=True):
        if row["session_id"] != before["session_id"] or row["session_id"] != after["session_id"]:
            raise ValueError("Purchase comparisons must cover the same requests.")
        if fixed_stage1 and before["items"] != after["items"]:
            raise ValueError("V3 ranking variants must share the same Stage 1 purchase candidate pool.")
        if purchased := set(row["purchased_item_ids"]):
            a = purchase_measures(before[ranking], purchased, cuts)
            b = purchase_measures(after[ranking], purchased, cuts)
            users.append(row["user_id"])
            deltas.append([(b[key] - a[key]) * 100 for key in a])
    if not deltas:
        return {"purchase_requests": 0, "metrics": {}}
    return {"purchase_requests": len(deltas), "metrics": {
        key: {"difference_pp": float(values.mean()), "user_clustered_95ci_pp": paired_interval(
            values, users, cfg["bootstrap_samples"], cfg["seed"])}
        for key, values in zip(a, np.asarray(deltas).T, strict=True)}}


def preference_win_rates(paths, queries, rank_gap):
    from .dpo import closest_pair, top20_priority

    def candidate_rows(path):
        file = pq.ParquetFile(path / "candidates.parquet")
        for batch in file.iter_batches(batch_size=512, columns=["session_id", "items"]):
            yield from batch.to_pylist()

    tally = {mode: Counter(both_recalled=0, wins=0, targeted_purchase_top20=0) for mode in paths}
    modes = list(paths)
    baseline = modes.index("v3_sft_presft")
    pairs = targeted = 0
    for query, *candidates in zip(queries, *(candidate_rows(path) for path in paths.values()), strict=True):
        if any(row["session_id"] != query["session_id"] for row in candidates):
            raise ValueError("Preference comparisons must cover the same requests.")
        bought = set(query["purchased_item_ids"])
        clicked_only = set(query["clicked_item_ids"]) - bought
        if not bought or not clicked_only:
            continue
        pair, _, _ = closest_pair(((item,) for item in candidates[baseline]["items"]),
                                  bought, clicked_only, rank_gap, prefer_top20=True)
        if pair is None:
            continue
        (chosen_rank, chosen), (rejected_rank, rejected) = pair
        if abs(chosen_rank - rejected_rank) > rank_gap:
            continue
        pairs += 1
        is_targeted = top20_priority(chosen_rank, rejected_rank) < 2
        targeted += is_targeted
        for mode, row in zip(modes, candidates, strict=True):
            ranks = {item: i for i, item in enumerate(row["items"], 1) if item in (chosen, rejected)}
            if chosen in ranks and rejected in ranks:
                tally[mode]["both_recalled"] += 1
                tally[mode]["wins"] += ranks[chosen] < ranks[rejected]
            if is_targeted:
                tally[mode]["targeted_purchase_top20"] += ranks.get(chosen, 1001) <= 20
    return {"pairs": pairs, "targeted_pairs": targeted, "runs": {
        mode: {**counts, "win_rate": counts["wins"] / pairs if pairs else None,
               "win_rate_when_both_recalled": (
                   counts["wins"] / counts["both_recalled"] if counts["both_recalled"] else None)}
        for mode, counts in tally.items()}}


def evaluate(cfg, modes, seeds, split):
    root = Path(cfg["output"])
    chosen = [(mode, seed) for mode in modes for seed in (seeds[:1] if mode in BASELINES else seeds)]
    paths = {(mode, seed): result_path(root, mode, seed, split) for mode, seed in chosen}
    inputs = {str(p): file_hash(p / "candidates.parquet") for p in paths.values()}
    for mode, seed in chosen:
        if mode in V3:
            for name in ("exposure_auc.json", "stage1_reranked.parquet"):
                extra = paths[mode, seed] / name
                if extra.exists():
                    inputs[str(extra)] = file_hash(extra)
    meta = {"config": cfg, "split": split, "candidate_inputs": inputs,
            "metrics_schema": 3 if any(mode in V3 for mode in modes) else 2}
    tag = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
    with artifact(root / "reports" / split / tag, meta) as out:
        if out is None:
            return
        book = Codebook(root, "c", cfg["seed"])
        clicks = np.load(root / "index/clicks.npy", mmap_mode="r")
        queries = [row for row in requests(root / "prepared", split) if positives(row)]
        if not queries:
            raise ValueError(f"No positive requests in {split}.")
        users = [row["user_id"] for row in queries]
        cuts = [k for k in (10, 20, 50, 100, 1000) if k <= cfg["beams"][-1]] or [cfg["beams"][-1]]
        groups, branch_matching, target_rows_by_query = [], [], []
        for row in queries:
            target_rows = [index for item in positives(row) if (index := book.row(item)) is not None]
            target_rows_by_query.append(target_rows)
            target_groups = {int(book.group_of[r]) for r in target_rows}
            groups.append(target_groups)
            words = frozenset(terms(row["query"]))
            branch_matching.append(any(book.branch(words, group) for group in target_groups))
        branch_matching = np.array(branch_matching)
        arrays = {}
        runs = {}
        for (mode, seed), path in paths.items():
            if mode == "rqvae":
                run_book = ResidualCodebook(root, seed)
                run_groups = [set(run_book.group_of[rows]) for rows in target_rows_by_query]
            else:
                run_book, run_groups = book, groups
            results, ranked, detail = metrics_for_run(path, queries, run_book, cuts, run_groups, clicks, mode in V3)
            if mode == "vrm_frozen" and ("weighted", seed) in paths:
                raw = parquet_rows(paths["weighted", seed] / "candidates.parquet")
                rerank = parquet_rows(path / "candidates.parquet")
                if any(a["items"] != b["items"] for a, b in zip(raw, rerank, strict=True)):
                    raise ValueError("Frozen ranker does not share the weighted model candidate pool.")
            for variant, per_request in ((mode, results), (f"{mode}_reranked", ranked)):
                if not per_request:
                    continue
                names, values = metric_array(per_request)
                arrays.setdefault(variant, {})[seed] = values
                key = variant if mode in BASELINES else f"{variant}-{seed}"
                runs[key] = {"metrics": dict(zip(names, values.mean(axis=0).tolist())), **detail}
                runs[key]["query_branch_strata"] = {
                    label: {"requests": int(mask.sum()), "metrics": (
                        dict(zip(names, values[mask].mean(axis=0).tolist())) if mask.any() else None)}
                    for label, mask in (("matched", branch_matching), ("default", ~branch_matching))}
                pq.write_table(pa.Table.from_pylist(per_request), out / f"{key}.parquet")

        summary = {}
        for mode, data in arrays.items():
            means = np.array([a.mean(axis=0) for a in data.values()])
            summary[mode] = {name: {"mean": float(mean), "seed_std": float(sd)}
                             for name, mean, sd in zip(names, means.mean(0), means.std(0, ddof=int(len(means) > 1)))}
        comparisons = {}
        pairs = (("b", "a"), ("c", "b"), ("d", "a"), ("c", "d"), ("presft", "presft_control"), ("equal", "single"),
                 ("weighted", "equal"), ("vrm_frozen_reranked", "weighted"),
                 ("vrm_joint_reranked", "vrm_joint"), ("vrm_joint", "vrm_control"),
                 ("b_weighted", "b"), ("c_weighted", "c"), ("b_exposure", "b_weighted"),
                 ("c_exposure", "c_weighted"), ("c_weighted", "b_weighted"), ("c_exposure", "b_exposure"),
                 ("b_exposure", "rqvae"), ("c_exposure", "rqvae"),
                 ("v3_joint_title", "v3_sft"), ("v3_joint_static", "v3_sft"),
                 ("v3_joint_static", "v3_sft_presft"),
                 ("v3_dpo", "v3_sft_presft"),
                 ("v3_dpo_top20", "v3_sft_presft"), ("v3_dpo_top20", "v3_dpo"),
                 ("v3_dpo_top20_long", "v3_sft_presft"), ("v3_dpo_top20_long", "v3_dpo_top20"),
                 ("v3_dpo_listwise", "v3_sft_presft"),
                 ("v3_joint_static", "v3_joint_title"),
                 ("v3_joint_static_reranked", "v3_joint_static"),
                 ("rrf", "weighted"), ("rrf", "bge"))
        for treatment, control in pairs:
            shared = arrays.get(treatment, {}).keys() & arrays.get(control, {}).keys()
            if not shared:
                continue
            delta = np.mean([arrays[treatment][seed] - arrays[control][seed] for seed in sorted(shared)], axis=0)
            comparison = {}
            for name in ("Recall@50", "HR@1000", "NDCG@20", "HR@20", "Recall@20"):
                if name in names:
                    values = delta[:, names.index(name)] * 100
                    comparison[name] = {"difference_pp": float(values.mean()),
                                        "user_clustered_95ci_pp": paired_interval(
                                            values, users, cfg["bootstrap_samples"], cfg["seed"])}
            comparisons[f"{treatment}-{control}"] = comparison
        overlap = {f"vrm_joint-{seed}_vs_vrm_control-{seed}": pool_overlap(
            paths["vrm_joint", seed], paths["vrm_control", seed])
            for seed in seeds if ("vrm_joint", seed) in paths and ("vrm_control", seed) in paths}
        coverage = read_json(root / "prepared/audit.json")[split]
        report = {"split": split, "requests": len(queries), "coverage": coverage, "runs": runs,
                  "summary": summary, "paired_comparisons": comparisons, "joint_training_candidate_overlap": overlap}
        if {"v3_joint_title", "v3_joint_static"} <= set(modes):
            report["shared_stage1_purchase_deltas"] = {
                str(seed): compare_purchase(paths["v3_joint_title", seed], paths["v3_joint_static", seed],
                                            queries, cuts, cfg, fixed_stage1=True) for seed in seeds}
        if {"v3_dpo", "v3_sft_presft"} <= set(modes):
            report["dpo_purchase_deltas"] = {
                str(seed): compare_purchase(paths["v3_sft_presft", seed], paths["v3_dpo", seed],
                                            queries, cuts, cfg) for seed in seeds}
        if {"v3_dpo_listwise", "v3_sft_presft"} <= set(modes):
            report["dpo_listwise_purchase_deltas"] = {
                str(seed): compare_purchase(paths["v3_sft_presft", seed], paths["v3_dpo_listwise", seed],
                                            queries, cuts, cfg) for seed in seeds}
        for control, key in (("v3_sft_presft", "dpo_top20_purchase_deltas"),
                             ("v3_dpo", "dpo_top20_vs_original_purchase_deltas")):
            if {"v3_dpo_top20", control} <= set(modes):
                report[key] = {
                    str(seed): compare_purchase(paths[control, seed], paths["v3_dpo_top20", seed],
                                                queries, cuts, cfg) for seed in seeds}
        if {"v3_dpo_top20_long", "v3_sft_presft"} <= set(modes):
            report["dpo_preference_win_rates"] = {
                str(seed): preference_win_rates({mode: paths[mode, seed] for mode in modes if (mode, seed) in paths},
                                                queries, cfg["dpo_pair_rank_gap"]) for seed in seeds}
            for control in ("v3_sft_presft", "v3_dpo_top20"):
                if control in modes:
                    report[f"dpo_top20_long_vs_{control}_purchase_deltas"] = {
                        str(seed): compare_purchase(paths[control, seed], paths["v3_dpo_top20_long", seed],
                                                    queries, cuts, cfg) for seed in seeds}
        write_json(out / "metrics.json", report)
