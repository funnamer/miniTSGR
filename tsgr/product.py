"""Multifield item text, categorical features, and strictly prior search history."""

from collections import Counter, defaultdict, deque
from itertools import groupby, islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import partition, positives
from .io import artifact, file_hash, jsonl, read_json, write_json


CATEGORY_IDS = tuple(f"category_level{i}_id" for i in range(1, 4))
CATEGORY_NAMES = tuple(f"category_level{i}_name" for i in range(1, 4))
STATIC_FIELDS = CATEGORY_IDS + ("brand_id", "seller_id")
PRODUCT_COLUMNS = ("item_id", "item_title", *STATIC_FIELDS, *CATEGORY_NAMES, "brand_name")
PROFILE_SCHEMA = pa.schema([
    ("session_id", pa.int64()), ("gender", pa.string()), ("age", pa.string()),
    ("click_history", pa.list_(pa.int64())), ("purchase_history", pa.list_(pa.int64())),
])
UNKNOWN_TEXT = {"未知", "无", "无品牌", "其他", "其他/other", "other", "none", "null"}


def field_text(value):
    return " ".join(str(value).split()) if value is not None else ""


def product_text(row):
    category = " > ".join(name for key in CATEGORY_NAMES if (name := field_text(row.get(key))))
    brand = field_text(row.get("brand_name"))
    lines = ["商品标题：" + field_text(row["item_title"])]
    if category:
        lines.append("商品类目：" + category)
    if brand and brand.casefold() not in UNKNOWN_TEXT:
        lines.append("品牌：" + brand)
    return "\n".join(lines)


def write_products(source, ids, out):
    schema = pa.schema([(key, pa.int64() if key == "item_id" or key in STATIC_FIELDS else pa.string())
                        for key in PRODUCT_COLUMNS])
    records = (row for row in jsonl(source)
               if len(ids) and ids[0] <= row["item_id"] <= ids[-1])
    chunks = []
    while chunk := list(islice(records, 65536)):
        chunks.append(pa.RecordBatch.from_pylist(chunk, schema=schema))
    table = pa.Table.from_batches(chunks, schema=schema).sort_by("item_id")
    product_ids = table["item_id"].combine_chunks().to_numpy()
    selected = np.searchsorted(product_ids, ids)
    if np.any(selected >= len(product_ids)) or not np.array_equal(product_ids[selected], ids):
        raise ValueError("Multifield catalog does not cover the SID catalog.")
    if len(product_ids) > 1 and np.any(product_ids[1:] == product_ids[:-1]):
        raise ValueError("Duplicate product ID in the source catalog.")
    table = table.take(pa.array(selected))
    pq.write_table(table, out / "products.parquet")
    features = np.zeros((len(ids), len(STATIC_FIELDS)), dtype=np.int32)
    sizes = []
    for i, name in enumerate(STATIC_FIELDS):
        col = table[name].combine_chunks()
        valid = col.is_valid().to_numpy(zero_copy_only=False)
        values, inverse = np.unique(col.fill_null(0).to_numpy()[valid], return_inverse=True)
        features[valid, i] = inverse + 1
        sizes.append(int(len(values) + 1))
    np.save(out / "static.npy", features)
    write_json(out / "static_sizes.json", sizes)


def request_contexts(rows, profiles, catalog, requested):
    history = defaultdict(lambda: (deque(maxlen=5), deque(maxlen=5)))
    for _, group in groupby(rows, key=lambda row: row["time_index"]):
        simultaneous = list(group)
        for row in simultaneous:
            if row["session_id"] not in requested:
                continue
            user = row["user_id"]
            gender, age = profiles.get(user, ("", ""))
            clicks, purchases = history[user]
            yield {"session_id": row["session_id"], "gender": gender, "age": age,
                   "click_history": list(reversed(clicks)), "purchase_history": list(reversed(purchases))}
        for row in simultaneous:
            for past, key in zip(history[row["user_id"]], ("clicked_item_ids", "purchased_item_ids")):
                # Logs have session timestamps, so item ID resolves ties within a session.
                past.extend(sorted(set(row[key]) & catalog))


def prepare_v3(cfg):
    root = Path(cfg["output"])
    if cfg.get("v3_index") == "rebuilt":
        root.mkdir(parents=True, exist_ok=True)
        shared = ("products", "multifield")
        if cfg.get("v3_filter_queries"):
            from .filter_queries import prepare_query_filtered

            prepare_query_filtered(cfg)
        else:
            shared += ("prepared",)
        for name in shared:
            source = (Path(cfg["v3_fixed_run"]) / name).resolve(strict=True)
            path = root / name
            if not path.exists():
                path.symlink_to(source, target_is_directory=True)
            if path.resolve() != source:
                raise ValueError(f"Expected {path} to refer to {source}.")
        return
    base = Path(cfg["v3_base"])
    source = Path(cfg["data"])
    files = {name: source / name / "train.jsonl" for name in ("items_lite", "users_lite")}
    files["recall"] = Path(cfg["v3_recall"])
    old = base / "prepared"
    ids = np.load(old / "item_ids.npy", mmap_mode="r")
    metadata = {"protocol": "v3_products_history_v1", "base": file_hash(old / "manifest.json"),
                **{name: file_hash(path) for name, path in files.items()}}
    with artifact(root / "products", {k: metadata[k] for k in ("protocol", "base", "items_lite")}) as out:
        if out is not None:
            write_products(files["items_lite"], ids, out)
    with artifact(root / "prepared", metadata) as out:
        if out is None:
            return
        for name in ("catalog.parquet", "item_ids.npy", "stats.parquet", "validation.parquet", "test.parquet"):
            (out / name).symlink_to((old / name).resolve())
        catalog = set(ids.tolist())
        base_train = {row["session_id"]: row for row in pq.read_table(old / "train.parquet").to_pylist()}
        source_rows = list(jsonl(files["recall"]))
        source_rows.sort(key=lambda row: (row["time_index"], row["session_id"]))
        seen = {row["session_id"] for row in source_rows}
        if len(seen) != len(source_rows):
            raise ValueError("Recall source session IDs must be unique.")
        counters = Counter()
        train_schema = pq.ParquetFile(old / "train.parquet").schema_arrow
        for row in source_rows:
            if partition(row) == "train" and row["session_id"] not in base_train:
                if not row["query"].strip():
                    continue
                for key in ("impressed_item_ids", "clicked_item_ids", "purchased_item_ids"):
                    row[key] = sorted(set(row[key]) & catalog)
                if row["impressed_item_ids"] and positives(row) <= set(row["impressed_item_ids"]):
                    base_train[row["session_id"]] = row
                    counters["additional_requests"] += 1
        pq.write_table(pa.Table.from_pylist(list(base_train.values()), schema=train_schema), out / "train.parquet")
        required = set(base_train)
        for split in ("validation", "test"):
            required.update(pq.read_table(old / f"{split}.parquet", columns=["session_id"])[0].to_pylist())
        if not required <= seen:
            raise ValueError("Missing raw recall requests for profile/history alignment.")
        profiles = {row["user_id"]: (field_text(row.get("gender")), field_text(row.get("age_bucket")))
                    for row in jsonl(files["users_lite"])}
        contexts = list(request_contexts(source_rows, profiles, catalog, required))
        pq.write_table(pa.Table.from_pylist(contexts, schema=PROFILE_SCHEMA), out / "contexts.parquet")
        counters.update({"train_requests": len(base_train), "train_positive_requests": sum(
            bool(positives(row)) for row in base_train.values()), "contexts": len(contexts),
            "with_profile": sum(bool(row["gender"] or row["age"]) for row in contexts),
            "with_click_history": sum(bool(row["click_history"]) for row in contexts),
            "with_purchase_history": sum(bool(row["purchase_history"]) for row in contexts)})
        audit = read_json(old / "audit.json")
        audit["v3"] = dict(counters)
        audit["train"].update(requests=len(base_train), retained_requests=len(base_train),
                              positive_requests=counters["train_positive_requests"],
                              positive_pairs=sum(len(positives(row)) for row in base_train.values()),
                              covered_positive_pairs=sum(len(positives(row) & catalog) for row in base_train.values()))
        audit["train"].pop("previously_exposed_positive_pairs", None)
        write_json(out / "audit.json", audit)
