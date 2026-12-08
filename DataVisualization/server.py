#!/usr/bin/env python3
"""Serve the TSGR observatory: training, test and KuaiSearch cases.

The server is read-only.  It serves pre-built JSON snapshots and the existing
SQLite case index, and only uses the Python standard library.  Rebuild the
snapshot with build_snapshot.py after new training/evaluation artifacts appear.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = HERE.parent
DATA = HERE / "data"


def project_root(value: str | None) -> Path:
    return Path(value).resolve() if value else DEFAULT_PROJECT


ROOT: Path = DEFAULT_PROJECT


def page_routes() -> dict[str, tuple[Path, str]]:
    return {
        "/": (HERE / "index.html", "text/html"),
        "/index.html": (HERE / "index.html", "text/html"),
        "/training": (HERE / "training/index.html", "text/html"),
        "/training/": (HERE / "training/index.html", "text/html"),
        "/test": (HERE / "test/index.html", "text/html"),
        "/test/": (HERE / "test/index.html", "text/html"),
        "/cases": (HERE / "kuaisearch/index.html", "text/html"),
        "/cases/": (HERE / "kuaisearch/index.html", "text/html"),
        "/site.css": (HERE / "site.css", "text/css"),
        "/common.js": (HERE / "common.js", "text/javascript"),
        "/landing.js": (HERE / "landing.js", "text/javascript"),
        "/training/app.js": (HERE / "training/app.js", "text/javascript"),
        "/test/app.js": (HERE / "test/app.js", "text/javascript"),
        "/cases/style.css": (HERE / "kuaisearch/style.css", "text/css"),
        "/cases/app.js": (HERE / "kuaisearch/app.js", "text/javascript"),
        "/api/snapshot": (DATA / "snapshot.json", "application/json"),
        "/api/summary": (DATA / "summary.json", "application/json"),
    }


def newest_source(root: Path) -> float:
    newest = 0.0
    patterns = (
        "runs/*/models/*/training.json",
        "runs/*/reports/*/*/metrics.json",
        "runs/*/reports/*/*/*.parquet",
        "runs/*/logs/**/*.log",
        "runs/*/*/logs/**/*.log",
    )
    for pattern in patterns:
        for path in root.glob(pattern):
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                pass
    return newest


def has_pyarrow() -> bool:
    try:
        import pyarrow.parquet  # noqa: F401
        return True
    except Exception:
        return False


def builder_python() -> Path | None:
    candidates = []
    if os.environ.get("TSGR_PYTHON"):
        candidates.append(Path(os.environ["TSGR_PYTHON"]).expanduser())
    candidates.append(Path.home() / "miniconda3/envs/tsgr/bin/python")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_snapshot(root: Path, *, distributions: bool) -> None:
    # The server itself only needs the standard library.  Prefer the project's
    # tsgr interpreter so per-request parquet distributions are refreshed too.
    if not distributions:
        python = builder_python()
        if python is not None:
            print(f"使用 {python} 重建完整快照（含逐请求分布）…", flush=True)
            try:
                subprocess.run(
                    [str(python), "-B", str(HERE / "build_snapshot.py"),
                     "--project-root", str(root)],
                    check=True, timeout=180,
                )
                return
            except Exception as error:
                print(f"tsgr 构建失败，回退到标准库构建：{type(error).__name__}: {error}",
                      file=sys.stderr, flush=True)
    sys.path.insert(0, str(HERE))
    import build_snapshot as builder  # type: ignore
    snapshot, overview = builder.build(root, with_distributions=distributions)
    builder.write_outputs(root, snapshot, overview)


BUILD_LOCK = threading.Lock()


def ensure_snapshot(root: Path, *, allow_build: bool = True, force: bool = False) -> bool:
    snapshot = DATA / "snapshot.json"
    newest = newest_source(root)
    stale = force or not snapshot.is_file() or snapshot.stat().st_mtime < newest
    if not stale:
        return True
    if not allow_build:
        print("快照缺失或过期；使用 --no-build 时不会重建。", file=sys.stderr)
        return snapshot.is_file()
    pyarrow = has_pyarrow()
    if not pyarrow:
        print("当前 Python 没有 pyarrow；将尝试用 tsgr 环境重建，失败时保留已有分布。",
              file=sys.stderr)
    try:
        print("正在构建可视化快照 …", flush=True)
        with BUILD_LOCK:
            build_snapshot(root, distributions=pyarrow)
        print("快照已更新。", flush=True)
        return True
    except Exception as error:  # pragma: no cover - startup diagnostics
        print(f"快照构建失败：{type(error).__name__}: {error}", file=sys.stderr)
        return snapshot.is_file()


def import_case_server():
    sys.path.insert(0, str(HERE))
    from kuaisearch import server as case_server  # type: ignore
    # Keep the case index bound to the selected project root (also when the
    # platform is staged in another directory for verification).
    case_server.REQUESTS = ROOT / "data/kuaisearch/recall_lite/train.jsonl"
    case_server.ITEMS = ROOT / "data/kuaisearch/items_lite/train.jsonl"
    case_server.INDEX = ROOT / "runs/kuaisearch_viewer/index.sqlite3"
    return case_server


class Handler(BaseHTTPRequestHandler):
    server_version = "TSGRObservatory/1.0"

    def reply(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith(("text/", "application/json")) else ""))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json(self, payload, status: int = 200) -> None:
        self.reply(status, "application/json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        if url.path != "/api/rebuild":
            self.json({"error": "未找到对应接口"}, 404)
            return
        try:
            print("收到重建快照请求 …", flush=True)
            ok = ensure_snapshot(ROOT, allow_build=True, force=True)
            if not ok:
                self.json({"error": "快照构建失败"}, 500)
                return
            self.json({"ok": True, "generated_at": self.snapshot_time()})
        except Exception as error:  # pragma: no cover - defensive
            self.json({"error": f"重建失败：{type(error).__name__}: {error}"}, 500)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        path = url.path
        routes = page_routes()
        if path in routes:
            file_path, content_type = routes[path]
            if not file_path.is_file():
                self.json({"error": f"缺少文件 {file_path.name}"}, 404)
                return
            self.reply(200, content_type, file_path.read_bytes())
            return
        if path == "/api/health":
            self.json({"ok": True, "generated_at": self.snapshot_time(), "project": str(ROOT)})
            return
        try:
            case_server = import_case_server()
        except Exception as error:
            self.json({"error": f"Case 索引不可用：{type(error).__name__}: {error}"}, 500)
            return
        try:
            with case_server.open_index() as db:
                if path == "/api/cases":
                    self.json(case_server.session_list(db, parse_qs(url.query)))
                    return
                if path == "/api/cases/summary":
                    value = db.execute("SELECT value FROM metadata WHERE key = 'summary'").fetchone()
                    if value is None:
                        self.json({"error": "Case 摘要尚未建立"}, 404)
                    else:
                        self.reply(200, "application/json", value[0].encode("utf-8"))
                    return
                if path.startswith("/api/case/"):
                    try:
                        case_id = case_server.integer(path.removeprefix("/api/case/"))
                    except ValueError as error:
                        self.json({"error": str(error)}, 400)
                        return
                    detail = case_server.session_detail(db, case_id)
                    if detail is None:
                        self.json({"error": "未找到对应会话"}, 404)
                    else:
                        self.json(detail)
                    return
        except ValueError as error:
            self.json({"error": str(error)}, 400)
            return
        except Exception as error:  # pragma: no cover - defensive
            self.json({"error": f"Case 索引读取失败：{type(error).__name__}: {error}"}, 500)
            return
        if path.startswith("/api/"):
            self.json({"error": "未找到对应接口"}, 404)
        else:
            self.reply(404, "text/html", "<h1>404</h1><p><a href=\"/\">TSGR 观察站</a></p>".encode("utf-8"))

    def snapshot_time(self) -> str | None:
        try:
            return json.loads((DATA / "summary.json").read_text(encoding="utf-8")).get("generated_at")
        except Exception:
            return None

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} - {fmt % args}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18768)
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--no-build", action="store_true", help="不自动重建快照")
    parser.add_argument("--no-index", action="store_true", help="不检查/构建 Case SQLite 索引")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    global ROOT
    ROOT = project_root(args.project_root)
    DATA.mkdir(parents=True, exist_ok=True)
    ok = ensure_snapshot(ROOT, allow_build=not args.no_build)
    if args.build_only:
        raise SystemExit(0 if ok else 1)
    if not args.no_index:
        try:
            case_server = import_case_server()
            print("正在检查 Case 索引 …", flush=True)
            case_server.build_index()
        except Exception as error:  # pragma: no cover - startup diagnostics
            print(f"Case 索引不可用：{type(error).__name__}: {error}", file=sys.stderr)
    if not (DATA / "snapshot.json").is_file():
        print("警告：没有快照文件，页面会显示读取失败。运行 build_snapshot.py 后刷新。", file=sys.stderr)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"TSGR 观察站 · http://127.0.0.1:{server.server_port}/", flush=True)
        print(f"  训练与验证: http://127.0.0.1:{server.server_port}/training/", flush=True)
        print(f"  测试评估:   http://127.0.0.1:{server.server_port}/test/", flush=True)
        print(f"  Case 浏览:  http://127.0.0.1:{server.server_port}/cases/", flush=True)
        print(f"  项目根目录: {ROOT}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
