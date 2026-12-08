"""Browse the full local KuaiSearch-Lite JSONL files without loading models."""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REQUESTS = ROOT / "data/kuaisearch/recall_lite/train.jsonl"
ITEMS = ROOT / "data/kuaisearch/items_lite/train.jsonl"
INDEX = ROOT / "runs/kuaisearch_viewer/index.sqlite3"
# Project time cuts from tsgr/data.py.
STATS_END = 192005
TRAIN_END = 841123
PARTITIONS = ("stats", "train", "validation", "test")
LISTS = ("impressed_item_ids", "clicked_item_ids", "purchased_item_ids")
PAGE_SIZE = 24
BEHAVIORS = {
    "all": "1",
    "positive": "(clicks > 0 OR purchases > 0)",
    "purchase": "purchases > 0",
    "click": "clicks > 0 AND purchases = 0",
    "exposure": "exposures > 0 AND clicks = 0 AND purchases = 0",
}
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


def source_version():
    return {
        "index_version": 1,
        "time_cuts": [STATS_END, TRAIN_END],
        "files": {path.parent.name: [path.stat().st_size, path.stat().st_mtime_ns]
                  for path in (REQUESTS, ITEMS)},
    }


def lines_with_offsets(path):
    offset = 0
    with path.open("rb") as source:
        for line in source:
            yield offset, json.loads(line)
            offset += len(line)


def session_entries():
    for offset, row in lines_with_offsets(REQUESTS):
        time = row["time_index"]
        if row["split"] == "test":
            part = "test"
        elif time <= STATS_END:
            part = "stats"
        elif time <= TRAIN_END:
            part = "train"
        else:
            part = "validation"
        yield (row["session_id"], row["user_id"], row["query"], part, offset,
               *(len(set(row[key])) for key in LISTS))


def open_index():
    db = sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def build_index():
    version = source_version()
    if INDEX.is_file():
        try:
            with open_index() as db:
                stored = db.execute("SELECT value FROM metadata WHERE key = 'source'").fetchone()
            if stored and json.loads(stored[0]) == version:
                return
        except (sqlite3.DatabaseError, ValueError):
            pass

    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="build-", dir=INDEX.parent) as temp:
        pending = Path(temp) / INDEX.name
        with closing(sqlite3.connect(pending)) as db:
            db.executescript("""
                PRAGMA journal_mode = OFF;
                PRAGMA cache_size = -65536;
                CREATE TABLE sessions (
                    session_id INTEGER PRIMARY KEY, user_id INTEGER, query TEXT, part TEXT,
                    offset INTEGER, exposures INTEGER, clicks INTEGER, purchases INTEGER
                );
                CREATE TABLE items (item_id INTEGER PRIMARY KEY, offset INTEGER);
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
            """)
            print("正在索引召回会话 …", flush=True)
            db.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", session_entries())
            db.execute("CREATE INDEX sessions_part ON sessions(part)")
            print("正在索引商品 JSONL 的位置 …", flush=True)
            inserted = db.executemany("INSERT INTO items VALUES (?, ?)",
                                      ((row["item_id"], offset) for offset, row in lines_with_offsets(ITEMS)))
            summary = summarize(db, inserted.rowcount, version)
            db.executemany("INSERT INTO metadata VALUES (?, ?)",
                           [(key, json.dumps(value, ensure_ascii=False))
                            for key, value in (("source", version), ("summary", summary))])
            db.commit()
        if source_version() != version:
            raise RuntimeError("索引期间源文件已变动，请重新启动")
        pending.replace(INDEX)
    print(f"数据索引已就绪 · {summary['requests']:,} 个会话 · {summary['items']:,} 件商品", flush=True)


def summarize(db, item_count, version):
    parts = {
        part: {"requests": requests, "positive": positive}
        for part, requests, positive in db.execute("""
            SELECT part, count(*), sum(clicks > 0 OR purchases > 0) FROM sessions GROUP BY part
        """)
    }
    examples = {}
    for behavior in ("purchase", "click", "exposure"):
        example = db.execute(f"""
            SELECT session_id FROM sessions WHERE {BEHAVIORS[behavior]} AND exposures BETWEEN 3 AND 20
            ORDER BY session_id LIMIT 1
        """).fetchone()
        if example:
            examples[behavior] = example[0]
    return {
        "requests": sum(entry["requests"] for entry in parts.values()),
        "items": item_count,
        "users": db.execute("SELECT count(DISTINCT user_id) FROM sessions").fetchone()[0],
        "parts": parts,
        "examples": examples,
        "source_bytes": {key: values[0] for key, values in version["files"].items()},
    }


def session_list(db, params):
    query = params.get("q", [""])[0].strip()
    part = params.get("part", ["all"])[0]
    behavior = params.get("behavior", ["all"])[0]
    page = integer(params.get("page", ["1"])[0], minimum=1)
    if part not in (*PARTITIONS, "all") or behavior not in BEHAVIORS or len(query) > 200:
        raise ValueError("无效的筛选条件")

    conditions = [BEHAVIORS[behavior]]
    values = []
    if part != "all":
        conditions.append("part = ?")
        values.append(part)
    if query:
        conditions.append("(instr(lower(query), lower(?)) > 0 OR session_id = ?)")
        values.extend((query, query))

    where = " AND ".join(conditions)
    total = db.execute(f"SELECT count(*) FROM sessions WHERE {where}", values).fetchone()[0]
    last = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(page, last)
    rows = db.execute(f"""
        SELECT session_id, query, part, exposures, clicks, purchases
        FROM sessions WHERE {where} ORDER BY session_id LIMIT ? OFFSET ?
    """, (*values, PAGE_SIZE, (page - 1) * PAGE_SIZE))
    return {"rows": [dict(row) for row in rows], "total": total, "page": page, "last": last}


def read_at(source, offset):
    source.seek(offset)
    return json.loads(source.readline())


def session_detail(db, session_id):
    entry = db.execute("SELECT part, offset FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    if entry is None:
        return None
    with REQUESTS.open("rb") as source:
        row = read_at(source, entry["offset"])

    exposed, clicked, purchased = [dict.fromkeys(row[key]) for key in LISTS]
    item_ids = list(exposed | clicked | purchased)
    offsets = {}
    # Stay below SQLite's SQL variable limit for unusually long lists.
    for start in range(0, len(item_ids), 500):
        batch = item_ids[start:start + 500]
        placeholders = ",".join("?" for _ in batch)
        offsets.update(db.execute(f"SELECT item_id, offset FROM items WHERE item_id IN ({placeholders})", batch))

    with ITEMS.open("rb") as source:
        products = [
            {"id": item_id, "exposed": item_id in exposed, "clicked": item_id in clicked,
             "purchased": item_id in purchased,
             "item": read_at(source, offsets[item_id]) if item_id in offsets else None}
            for item_id in item_ids
        ]
    return {"raw": row, "part": entry["part"], "products": products}


def integer(text, minimum=0):
    if not text.isascii() or not text.isdecimal() or len(text) > 18 or int(text) < minimum:
        raise ValueError("无效的数字参数")
    return int(text)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json(self, payload, status=200):
        self.reply(status, "application/json", json.dumps(payload, ensure_ascii=False).encode())

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ASSETS:
            filename, mime = ASSETS[url.path]
            self.reply(200, mime, (HERE / filename).read_bytes())
            return

        try:
            with open_index() as db:
                if url.path == "/api/summary":
                    data = db.execute("SELECT value FROM metadata WHERE key = 'summary'").fetchone()[0]
                    self.reply(200, "application/json", data.encode())
                    return
                if url.path == "/api/cases":
                    self.json(session_list(db, parse_qs(url.query)))
                    return
                if url.path.startswith("/api/case/"):
                    case = session_detail(db, integer(url.path.removeprefix("/api/case/")))
                    if case is not None:
                        self.json(case)
                        return
        except ValueError as error:
            self.json({"error": str(error)}, 400)
            return
        self.json({"error": "未找到对应记录"}, 404)


def main():
    # Kept as a thin compatibility entry point: the case browser now lives
    # inside the unified platform served by DataVisualization/server.py.
    target = HERE.parent / "server.py"
    print("Case 浏览已合并到统一平台，正在启动 DataVisualization/server.py …", flush=True)
    os.execv(sys.executable, [sys.executable, str(target), *sys.argv[1:]])


if __name__ == "__main__":
    main()
