import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
from itertools import chain
from pathlib import Path

import jieba
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

from .data import requests
from .io import artifact, directory_hash, file_hash, parquet_rows, read_json, write_json
from .product import product_text


jieba.dt.cache_file = f"tsgr-jieba-{os.getuid()}.cache"
FORGE_MAX_ITEMS_PER_SID = 5


@lru_cache(maxsize=262144)
def terms(text):
    normalized = unicodedata.normalize("NFKC", text).lower()
    return tuple(word for word in jieba.cut(normalized, HMM=False) if re.search(r"[^\W_]", word))


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def item_row(ids, item):
    offset = int(np.searchsorted(ids, item))
    return offset if offset < len(ids) and ids[offset] == item else None


def residual_index_path(root, seed):
    return root / "rqvae_index" / f"seed-{seed}"


class Embedder:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval().to(device())
        if device().type == "cuda":
            self.model.half()

    @torch.inference_mode()
    def encode(self, texts, max_length=64):
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                                return_tensors="pt").to(device())
        features = self.model(**inputs).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(features, dim=-1)


def embed_titles(cfg, prepared, out):
    embedder = Embedder(cfg["bge"])
    size = pq.ParquetFile(prepared / "catalog.parquet").metadata.num_rows
    path = out / "embeddings.npy"
    target = np.lib.format.open_memmap(path, "w+", np.float16,
                                      (size, embedder.model.config.hidden_size))
    offset = 0
    next_progress = 500000
    for batch in pq.ParquetFile(prepared / "catalog.parquet").iter_batches(
            batch_size=cfg["embedding_batch"], columns=["item_title"]):
        vectors = embedder.encode(batch.column(0).to_pylist())
        target[offset:offset + len(vectors)] = vectors.cpu().numpy()
        offset += len(vectors)
        if offset >= next_progress or offset == size:
            print(f"Embedded {offset:,}/{size:,} titles", flush=True)
            next_progress += 500000
    target.flush()
    return target


def split_clusters(rows, embeddings, capacity, seed):
    if len(rows) <= capacity:
        yield rows
        return
    k = min(16, math.ceil(len(rows) / capacity))
    training = np.asarray(embeddings[rows[::max(1, len(rows) // 16384)]], dtype=np.float32)
    if np.all(training == training[0]):
        for start in range(0, len(rows), capacity):
            yield rows[start:start + capacity]
        return
    model = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=1, batch_size=1024, max_iter=30)
    model.fit(training)
    labels = np.empty(len(rows), dtype=np.int32)
    for start in range(0, len(rows), 16384):
        stop = start + 16384
        labels[start:stop] = model.predict(embeddings[rows[start:stop]].astype(np.float32))
    if labels.min() == labels.max():
        for start in range(0, len(rows), capacity):
            yield rows[start:start + capacity]
        return
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    for group in np.split(order, np.flatnonzero(np.diff(sorted_labels)) + 1):
        yield from split_clusters(rows[group], embeddings, capacity, seed)


def semantic_groups(prepared, embeddings, capacity, seed):
    columns = [f"category_level{i}_id" for i in (1, 2, 3)]
    meta = pq.read_table(prepared / "catalog.parquet", columns=columns)
    keys = np.column_stack([meta[col].to_numpy() for col in columns])
    # Full paths disambiguate category IDs. Zero denotes the missing suffix.
    _, cats = np.unique(keys, axis=0, return_inverse=True)
    cats = cats.reshape(-1)
    order = np.argsort(cats, kind="stable")
    boundaries = np.flatnonzero(np.diff(cats[order])) + 1
    groups = []
    prefixes = []
    with threadpool_limits(limits=2):
        for first, rows in enumerate(np.split(order, boundaries)):
            for second, cluster in enumerate(split_clusters(rows, embeddings, capacity, seed)):
                prefixes.append((first, second))
                groups.append(np.sort(cluster).astype(np.int32))
    return groups, np.asarray(prefixes, dtype=np.int32)


def click_statistics(prepared, ids, group_of, extra_rows=()):
    clicks = np.zeros(len(ids), dtype=np.int32)
    word_counts = defaultdict(lambda: defaultdict(Counter))
    for row in chain(requests(prepared, "stats"), extra_rows):
        targets = row["clicked_item_ids"]
        if not targets:
            continue
        query_terms = set(terms(row["query"]))
        for item, index in zip(targets, np.searchsorted(ids, targets)):
            if index == len(ids) or ids[index] != item:
                continue
            clicks[index] += 1
            for word in query_terms:
                word_counts[int(group_of[index])][word][int(index)] += 1
    return clicks, word_counts


def representative_terms(counts, cluster_size):
    return sorted((word for word, count in counts.items() if 5 * len(count) <= 4 * cluster_size),
                  key=lambda word: (-sum(counts[word].values()), word))[:3]


def build_multifield_embeddings(cfg):
    root = Path(cfg["output"])
    source = root / "products/products.parquet"
    model = Path(cfg["bge"])
    limit = cfg["product_tokens"]
    meta = {"protocol": "title_category_brand_v1", "products": file_hash(source),
            "model_hashes": directory_hash(model), "max_tokens": limit}
    with artifact(root / "multifield", meta) as out:
        if out is None:
            return
        embedder = Embedder(model)
        size = pq.ParquetFile(source).metadata.num_rows
        target = np.lib.format.open_memmap(out / "embeddings.npy", "w+", np.float16,
                                         (size, embedder.model.config.hidden_size))
        from itertools import islice
        rows = parquet_rows(source)
        offset = 0
        while batch := list(islice(rows, cfg["embedding_batch"])):
            vectors = embedder.encode([product_text(row) for row in batch], max_length=limit)
            target[offset:offset + len(batch)] = vectors.cpu().numpy()
            offset += len(batch)
            if offset % (cfg["embedding_batch"] * 512) == 0 or offset == size:
                print(f"Embedded {offset:,}/{size:,} multifield products", flush=True)
        target.flush()


def build_index(cfg):
    root = Path(cfg["output"])
    prepared = root / "prepared"
    bge = Path(cfg["bge"])
    if cfg.get("v3_index") == "fixed":
        source = (Path(cfg["v3_base"]) / "index").resolve()
        index = root / "index"
        if not index.exists():
            index.symlink_to(source, target_is_directory=True)
        if index.resolve() != source:
            raise ValueError(f"Expected {index} to use the frozen QP-SID index.")
        build_multifield_embeddings(cfg)
        return
    meta = {"config": cfg, "prepared": file_hash(prepared / "manifest.json"),
            "model_hashes": directory_hash(bge)}
    multifield = root / "multifield"
    if cfg.get("v3_index") == "rebuilt":
        meta["multifield"] = file_hash(multifield / "manifest.json")
    with artifact(root / "index", meta) as out:
        if out is None:
            return
        if "multifield" in meta:
            source = (multifield / "embeddings.npy").resolve()
            (out / "embeddings.npy").symlink_to(source)
            embeddings = np.load(source, mmap_mode="r")
        else:
            embeddings = embed_titles(cfg, prepared, out)
        groups, prefixes = semantic_groups(prepared, embeddings, cfg["cluster_capacity"], cfg["seed"])
        print(f"Built {len(groups):,} semantic clusters", flush=True)
        ids = np.load(prepared / "item_ids.npy", mmap_mode="r")
        offsets = np.r_[0, np.cumsum([len(group) for group in groups])]
        group_of = np.empty(len(ids), dtype=np.int32)
        for number, group in enumerate(groups):
            group_of[group] = number
        stats_rows = ()
        if "multifield" in meta:
            from .smooth_terms import full_stats_rows
            excluded = np.load(prepared / "excluded_recall_sessions.npy") if cfg.get("v3_filter_queries") else ()
            stats_rows = full_stats_rows(prepared, Path(cfg["v3_recall"]), excluded)
        clicks, word_counts = click_statistics(prepared, ids, group_of, stats_rows)
        # Store compact branch permutations. Branches without a term share the global table.
        orders = np.empty((4, len(ids)), dtype=np.int32)
        ranks = np.empty_like(orders)
        routing = []
        for number, group in enumerate(groups):
            start, stop = offsets[number:number + 2]
            default = group[np.lexsort((group, -clicks[group]))]
            counts = word_counts.get(number, {})
            selected = representative_terms(counts, len(group))
            routing.append(selected)
            permutations = [default]
            for word in selected:
                if "multifield" in meta:
                    from .smooth_terms import term_order
                    permutations.append(term_order(default, clicks, counts[word], cfg["v3_prior_mass"]))
                else:
                    values = np.array([counts[word].get(int(item), 0) for item in group])
                    permutations.append(group[np.lexsort((group, -values))])
            permutations.extend([default] * (4 - len(permutations)))
            for branch, permutation in enumerate(permutations):
                orders[branch, start:stop] = permutation
                ranks[branch, permutation] = np.arange(len(permutation), dtype=np.int32)
        for name, array in (("prefixes", prefixes), ("offsets", offsets), ("group_of", group_of),
                            ("orders", orders), ("ranks", ranks), ("clicks", clicks)):
            np.save(out / f"{name}.npy", array)
        write_json(out / "routing.json", routing)
        write_json(out / "stats.json", {"clusters": len(groups), "categories": int(prefixes[-1, 0]) + 1,
                   "clusters_with_branches": sum(bool(r) for r in routing),
                   "cluster_size_quantiles": np.percentile(np.diff(offsets), [0, 50, 90, 99, 100]).tolist()})


class Codebook:
    def __init__(self, root, condition, seed):
        self.ids = np.load(root / "prepared/item_ids.npy", mmap_mode="r")
        source = root / "index"
        self.prefixes, self.offsets, self.group_of, self.orders, self.ranks = (
            np.load(source / f"{name}.npy", mmap_mode="r")
            for name in ("prefixes", "offsets", "group_of", "orders", "ranks"))
        self.routing = read_json(source / "routing.json")
        self.condition = condition
        item_counts = np.diff(self.offsets)
        sid_capacity = FORGE_MAX_ITEMS_PER_SID if condition == "d" else 1
        last_size = math.ceil(int(item_counts.max()) / sid_capacity)
        self.rank_counts = np.minimum(item_counts, last_size)
        self.sizes = (int(self.prefixes[-1, 0]) + 1, int(self.prefixes[:, 1].max()) + 1,
                      last_size)
        self.category_offsets = np.searchsorted(self.prefixes[:, 0], np.arange(self.sizes[0] + 1))
        if condition in ("a", "d"):
            rng = np.random.default_rng(seed)
            self.random_order = np.empty(len(self.ids), dtype=np.int32)
            self.random_rank = np.empty_like(self.random_order)
            for start, stop in zip(self.offsets[:-1], self.offsets[1:]):
                order = rng.permutation(np.sort(self.orders[0, start:stop]))
                self.random_order[start:stop] = order
                # FORGE assigns codes in a circle within each prefix.
                self.random_rank[order] = np.arange(stop - start, dtype=np.int32) % last_size

    def row(self, item):
        return item_row(self.ids, item)

    def branch(self, query_terms, group):
        if self.condition == "c":
            for branch, term in enumerate(self.routing[group], 1):
                if term in query_terms:
                    return branch
        return 0

    def encode(self, row, query_terms):
        group = self.group_of[row]
        first, second = self.prefixes[group]
        rank = (self.random_rank[row] if self.condition in ("a", "d")
                else self.ranks[self.branch(query_terms, group), row])
        return int(first), int(second), int(rank)

    def decode_items(self, group, rank, query_terms):
        if not 0 <= rank < self.rank_counts[group]:
            raise ValueError(f"Out-of-range SID rank {rank} in cluster {group}")
        location = self.offsets[group] + rank
        if self.condition == "d":
            positions = slice(location, self.offsets[group + 1], self.sizes[2])
            return tuple(self.ids[self.random_order[positions]].tolist())
        row = (self.random_order[location] if self.condition == "a"
               else self.orders[self.branch(query_terms, group), location])
        return (int(self.ids[row]),)

    def decode(self, group, rank, query_terms):
        items = self.decode_items(group, rank, query_terms)
        if len(items) != 1:
            raise ValueError("This SID maps to multiple items. Use decode_items.")
        return items[0]


class ResidualCodebook:
    def __init__(self, root, seed):
        source = residual_index_path(root, seed)
        self.ids = np.load(root / "prepared/item_ids.npy", mmap_mode="r")
        self.sizes = tuple(read_json(source / "stats.json")["sizes"])
        self.codes, self.prefixes, self.group_of, self.offsets, self.counts, self.order = (
            np.load(source / f"{name}.npy", mmap_mode="r")
            for name in ("codes", "prefixes", "group_of", "offsets", "counts", "order"))
        self.children = tuple(np.load(source / f"children_{level}.npy", mmap_mode="r") for level in range(3))

    @cached_property
    def search_tables(self):
        return tuple(torch.as_tensor(array.copy(), device=device()) for array in (*self.children, self.counts))

    def row(self, item):
        return item_row(self.ids, item)

    def encode(self, row, query_terms):
        return tuple(self.codes[row].tolist())

    def decode(self, bucket, suffix):
        return int(self.ids[self.order[self.offsets[bucket] + suffix]])
