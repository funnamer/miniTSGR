"""Diagnose and build smoothed query-term tables with frozen semantic prefixes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import STATS_END, positives, requests
from .exp import read_config
from .index import Codebook, click_statistics, representative_terms, terms
from .io import artifact, file_hash, jsonl, read_json, write_json


def full_stats_rows(prepared, source, excluded=()):
    seen = {row["session_id"] for row in requests(prepared, "stats")}
    seen.update(excluded)
    for row in jsonl(source):
        session = row["session_id"]
        if row["split"] == "train" and row["time_index"] <= STATS_END and session not in seen:
            seen.add(session)
            row["clicked_item_ids"] = sorted(set(row["clicked_item_ids"]))
            yield row


def default_order(members, clicks):
    return members[np.lexsort((members, -clicks[members]))]


def term_order(default, clicks, counts, prior_mass):
    values = np.fromiter((counts.get(int(row), 0) for row in default), dtype=np.float64, count=len(default))
    if not prior_mass:
        return default[np.lexsort((default, -values))]
    global_clicks = clicks[default] + 1.0
    scores = values + prior_mass * global_clicks / global_clicks.sum()
    return default[np.argsort(-scores, kind="stable")]


def validation_pairs(root, book):
    probes = defaultdict(list)
    for row in requests(root / "prepared", "validation"):
        targets = positives(row)
        if targets:
            words = frozenset(terms(row["query"]))
            for item in sorted(targets):
                idx = book.row(item)
                if idx is None:
                    raise ValueError(f"Validation target {item} is outside the frozen catalog.")
                probes[int(book.group_of[idx])].append((idx, words))
    return probes


def compare(book, probes, clicks, all_terms, masses):
    measured = 0
    matched = 0
    defaults = []
    ranked = {mass: [] for mass in masses}
    for group, pairs in probes.items():
        start, stop = book.offsets[group:group + 2]
        default = default_order(book.orders[0, start:stop], clicks)
        default_ranks = {row: rank for rank, row in enumerate(default, 1)}
        counts = all_terms.get(group, {})
        selected = representative_terms(counts, len(default))
        destinations = defaultdict(list)
        for row, words in pairs:
            measured += 1
            defaults.append(default_ranks[row])
            term = next((word for word in selected if word in words), None)
            if term is None:
                for values in ranked.values():
                    values.append(default_ranks[row])
            else:
                matched += 1
                destinations[term].append(row)
        for term, rows in destinations.items():
            for mass, values in ranked.items():
                order = term_order(default, clicks, counts[term], mass)
                ranks = {row: rank for rank, row in enumerate(order, 1)}
                values.extend(ranks[row] for row in rows)

    def metrics(ranks):
        ranks = np.asarray(ranks)
        return {"top10": float(np.mean(ranks <= 10)), "mrr": float(np.mean(1 / ranks))}

    return {"pairs": measured, "matched_pairs": matched, "default": metrics(defaults),
            "term_tables": {mass: metrics(values) for mass, values in ranked.items()}}


def ensure_link(dest, target):
    try:
        dest.symlink_to(target, target_is_directory=target.is_dir())
    except FileExistsError:
        if not dest.is_symlink() or dest.resolve() != target.resolve():
            raise ValueError(f"Expected {dest} to point to {target}") from None


def publish(root, base, book, clicks, all_terms, stats_source, prior_mass):
    original = (base / "index").resolve()
    base_b = {}
    if stats_source is None:
        for split in ("validation", "test"):
            target = (base / "retrieval" / split / "b-42").resolve()
            if not (target / "candidates.parquet").is_file():
                raise FileNotFoundError(target / "candidates.parquet")
            base_b[split] = target
    meta = {"protocol": "smoothed_query_terms_v1", "base_index": file_hash(original / "manifest.json"),
            "base_prepared": file_hash(base / "prepared" / "manifest.json"),
            "full_recall": file_hash(stats_source) if stats_source else None, "prior_mass": prior_mass}
    with artifact(root / "index", meta) as out:
        if out is not None:
            for name in ("prefixes.npy", "offsets.npy", "group_of.npy", "embeddings.npy"):
                ensure_link(out / name, original / name)
            orders = np.lib.format.open_memmap(out / "orders.npy", "w+", dtype=np.int32, shape=book.orders.shape)
            ranks = np.lib.format.open_memmap(out / "ranks.npy", "w+", dtype=np.int32, shape=book.ranks.shape)
            routing = []
            for group, (start, stop) in enumerate(zip(book.offsets[:-1], book.offsets[1:])):
                default = default_order(book.orders[0, start:stop], clicks)
                counts = all_terms.get(group, {})
                selected = representative_terms(counts, len(default))
                routing.append(selected)
                branches = [default] + [term_order(default, clicks, counts[word], prior_mass) for word in selected]
                branches.extend([default] * (len(orders) - len(branches)))
                for branch, order in enumerate(branches):
                    orders[branch, start:stop] = order
                    ranks[branch, order] = np.arange(len(order), dtype=np.int32)
            if base_b and not np.array_equal(orders[0], book.orders[0]):
                raise ValueError("Reusing B candidates requires an identical default ordering.")
            orders.flush()
            ranks.flush()
            np.save(out / "clicks.npy", clicks)
            write_json(out / "routing.json", routing)
            summary = read_json(original / "stats.json")
            summary["clusters_with_branches"] = sum(bool(t) for t in routing)
            write_json(out / "stats.json", summary)
    ensure_link(root / "prepared", (base / "prepared").resolve())
    for split, target in base_b.items():
        dest = root / "retrieval" / split / "b-42"
        dest.parent.mkdir(parents=True, exist_ok=True)
        ensure_link(dest, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compare", "prepare"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--base", type=Path, default=Path("runs/lite_expanded_seed42"))
    parser.add_argument("--full-recall", type=Path)
    parser.add_argument("--prior-mass", type=int, default=20)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.seed != 42 or cfg["seed"] != 42 or cfg["seeds"] != [42] or args.prior_mass < 0:
        parser.error("Use seed 42, a single configured seed and a nonnegative prior mass.")
    base = args.base.resolve()
    root = Path(cfg["output"]).resolve()
    if root == base:
        parser.error("Use a separate output directory for the new tables.")
    book = Codebook(base, "c", args.seed)
    extra = full_stats_rows(base / "prepared", args.full_recall) if args.full_recall else ()
    clicks, counts = click_statistics(base / "prepared", book.ids, book.group_of, extra)
    if args.stage == "compare":
        report = compare(book, validation_pairs(base, book), clicks, counts, (0, 5, 20, 50))
        root.mkdir(parents=True, exist_ok=True)
        path = root / ("full_stats_validation.json" if args.full_recall else "lite_stats_validation.json")
        write_json(path, report)
        print(path)
    else:
        publish(root, base, book, clicks, counts, args.full_recall, args.prior_mass)


if __name__ == "__main__":
    main()
