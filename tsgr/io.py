import hashlib
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


@lru_cache(maxsize=None)
def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def directory_hash(path):
    return {str(file.relative_to(path)): file_hash(file)
            for file in sorted(path.rglob("*")) if file.is_file() and ".git" not in file.parts}


def stable_hash(*values):
    key = "\x1f".join(map(str, values)).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def jsonl(path):
    with path.open("rb") as stream:
        for row in stream:
            yield json.loads(row)


def parquet_rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.to_pylist()


@contextmanager
def artifact(path, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = json.loads(json.dumps(metadata))
    manifest = path / "manifest.json"
    if manifest.exists():
        if read_json(manifest) != expected:
            raise ValueError(f"Artifact configuration changed at {path}. Choose a new output directory.")
        print(f"Reuse {path}", flush=True)
        yield None
        return

    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.mkdir()
    try:
        yield temp
        write_json(temp / "manifest.json", expected)
        try:
            os.rename(temp, path)
        except OSError:
            if not manifest.exists() or read_json(manifest) != expected:
                raise
        print(f"Ready {path}", flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
