#!/usr/bin/env python3
"""Build a read-only snapshot for the TSGR visualisation platform.

The builder reads saved training histories, validation/test metric files and
per-request parquet reports.  It never loads model weights, never runs
retrieval and never calls an evaluation service.

Typical use (the parquet distribution part needs pyarrow from the tsgr env):

    /path/to/envs/tsgr/bin/python DataVisualization/build_snapshot.py

The web server itself only needs the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = HERE.parent
CUTS = (10, 20, 50, 100, 1000)
CASE_LIMIT = 10
LIVE_LINE = re.compile(r"^(?P<mode>[a-zA-Z_]+)\s+seed=(?P<seed>\d+)\s+step=(?P<step>\d+)/(?P<total>\d+)\s+loss=(?P<loss>[-+0-9.eE]+)\s*$")

MODE_INFO: dict[str, tuple[str, str]] = {
    "a": ("A · 随机末级", "同簇商品固定种子随机排列，末级编码唯一。"),
    "b": ("B · 全局点击排序", "按统计窗口的全局点击数生成末级排序。"),
    "c": ("C · 查询词分支", "在 B 上加入查询词排序；无命中词时回退到默认表。"),
    "d": ("D · FORGE Random-5", "末级使用 52 个编码；同一完整 SID 最多关联 5 件商品。"),
    "presft_control": ("Pre-SFT 对照", "两轮均训练查询 → SID，总更新步数与 presft 对齐。"),
    "presft": ("Pre-SFT", "第一轮混合标题 → SID 与查询 → SID，第二轮训练查询 → SID。"),
    "single": ("单正例 SFT", "每个请求固定取一个正例。"),
    "equal": ("等权多正例", "全部去重正例等权，每个目标独立前向。"),
    "weighted": ("加权多正例", "点击权重 2、购买权重 3，重复商品取最高等级。"),
    "b_weighted": ("B · 加权多正例", "固定 B 的全局点击排序，使用点击 / 购买加权的多正例训练。"),
    "c_weighted": ("C · 加权多正例", "固定 C 的查询词分支，使用点击 / 购买加权的多正例训练。"),
    "vrm_frozen": ("VRM 冻结重排", "冻结 weighted 生成模型，只训练点击头。"),
    "vrm_control": ("VRM 纯 SFT 对照", "从 weighted 继续纯 SFT，与联合训练等步数。"),
    "vrm_joint": ("VRM 联合训练", "生成损失加点击 BCE，同时训练召回与点击头。"),
    "bm25": ("BM25 基线", "同一标题库上的词法检索。"),
    "bge": ("BGE 基线", "同一批标题向量的密集检索。"),
    "rrf": ("RRF 融合", "BGE 与加权生成模型的倒数排名融合。"),
}
STAGE_LABELS = {
    "lite": "主实验 lite",
    "lite_expanded_seed42": "扩展码表",
    "lite_smoothed_terms_seed42": "平滑词项",
    "smoke": "Smoke 冒烟",
    "smoke-pretraining-draft": "Smoke 草稿",
}
REPORT_LABELS: dict[tuple[str, str, str], str] = {
    ("lite", "validation", "a2535b96e55e"): "A/B/C/D · seed 42",
    ("lite", "validation", "f20d4c2d9d74"): "A/B/C · 三种子",
    ("lite", "validation", "cc21f3b94a5f"): "A/B/C · seed 42（早期）",
    ("lite", "validation", "36ca7b5e5e90"): "Pre-SFT 对照 · 三种子",
    ("lite", "validation", "57bb703a38bb"): "多正例 · 三组",
    ("lite", "validation", "612e464b2f9f"): "VRM · 三组",
    ("lite", "validation", "aad122cc15d9"): "BGE / RRF 融合",
    ("lite", "test", "4c124f0506e4"): "全部消融合集（含 VRM）",
    ("lite", "test", "f48c6c7359bc"): "A/B/C/D · seed 42",
    ("lite", "test", "69bd1e554c88"): "A/B/C · 三种子",
    ("lite_expanded_seed42", "validation", "8f7899443508"): "扩展码表 · B/C",
    ("lite_expanded_seed42", "test", "c084c3f7e249"): "扩展码表 · B/C",
    ("lite_smoothed_terms_seed42", "validation", "866b5f9b5aae"): "平滑词项 · B/C",
    ("lite_smoothed_terms_seed42", "test", "5a586034b4e2"): "平滑词项 · B/C",
}
REPORT_LABELS_BY_OUTPUT = {
    ("smoke", "validation"): "Smoke 冒烟",
}

RUN_FIELDS = (
    "metrics", "candidate_mean", "prefix_hit_rate_at_level_1",
    "prefix_hit_rate_at_level_2", "branch_counts", "retrieval_seconds",
    "mean_seconds_per_query", "positive_recall_at_50_by_stats_clicks",
    "query_branch_strata",
)

RECALL50_BINS = (
    (0.0, 0.0, "0"),
    (0.0, 0.05, "0–5%"),
    (0.05, 0.10, "5–10%"),
    (0.10, 0.25, "10–25%"),
    (0.25, 0.50, "25–50%"),
    (0.50, 0.75, "50–75%"),
    (0.75, 1.0 - 1e-12, "75–100%"),
    (1.0 - 1e-12, 1.0000001, "100%"),
)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def iso_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def output_name(output_dir: Path, project: Path) -> str:
    relative = output_dir.resolve().relative_to((project / "runs").resolve())
    return relative.as_posix()


def parse_run_key(key: str) -> tuple[str, int | None]:
    match = re.match(r"^(.*?)-(\d+)$", key)
    if not match:
        return key, None
    return match.group(1), int(match.group(2))


def mode_display(mode: str) -> tuple[str, str]:
    base = mode[:-9] if mode.endswith("_reranked") else mode
    label, description = MODE_INFO.get(base, (base, "已保存的运行记录。"))
    if mode.endswith("_reranked"):
        label = f"{label} · 重排"
        description = description + " 使用 VRM 对生成候选重排。"
    return label, description


def run_label(run: dict) -> str:
    label, _ = mode_display(run["mode"])
    seed = f" · seed {run['seed']}" if run.get("seed") is not None else ""
    stage = STAGE_LABELS.get(run["output_name"], run["output_name"])
    return f"{stage} · {label}{seed}" + (" · 训练中" if run.get("is_live") else "")


def training_summary(history: list[dict]) -> dict:
    losses = [row["loss"] for row in history if finite(row.get("loss"))]
    if not losses:
        return {"steps": len(history)}
    best_index = min(range(len(history)), key=lambda i: history[i].get("loss", math.inf))
    last = history[-1]
    first_loss = losses[0]
    best_loss = losses[best_index]
    last_loss = losses[-1]
    tail = losses[-50:]
    validation = [
        row for row in history
        if any(finite(row.get(key)) for key in ("validation_recall_at_50", "validation_hr_at_1000", "val_loss"))
    ]
    return {
        "steps": len(history),
        "epochs": max((row.get("epoch") or 0) for row in history),
        "first_loss": round(first_loss, 6),
        "best_loss": round(best_loss, 6),
        "best_step": history[best_index]["step"],
        "last_loss": round(last_loss, 6),
        "last_step": last.get("step"),
        "last50_mean": round(sum(tail) / len(tail), 6),
        "decline_pct": (first_loss - best_loss) / first_loss if first_loss else None,
        "validation_points": len(validation),
    }


def load_run(path: Path, project: Path) -> dict:
    output_dir = path.parents[2]
    output = output_name(output_dir, project)
    run_dir = path.parent.name
    mode, seed = parse_run_key(run_dir)
    manifest_path = path.parent / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    checkpoint_path = path.parent / "checkpoint.json"
    checkpoint = read_json(checkpoint_path) if checkpoint_path.is_file() else None
    history = read_json(path)
    cleaned = []
    for row in history:
        item = {
            "step": row.get("step"),
            "epoch": row.get("epoch"),
            "loss": round(row["loss"], 6) if finite(row.get("loss")) else None,
        }
        for key in ("val_loss", "validation_recall_at_50", "validation_hr_at_1000", "val_loss_requests"):
            if finite(row.get(key)):
                item[key] = row[key]
        cleaned.append(item)
    config = manifest.get("config", {})
    label, description = mode_display(mode)
    return {
        "id": f"{output}/{run_dir}",
        "dir": run_dir,
        "output": f"runs/{output}",
        "output_name": output,
        "group": output,
        "group_label": STAGE_LABELS.get(output, output),
        "is_smoke": output.startswith("smoke"),
        "mode": mode,
        "mode_label": label,
        "mode_description": description,
        "seed": seed,
        "label": f"{STAGE_LABELS.get(output, output)} · {label}" + (f" · seed {seed}" if seed is not None else ""),
        "config": config,
        "checkpoint": checkpoint,
        "history": cleaned,
        "summary": training_summary(cleaned),
        "synthetic": False,
        "is_live": False,
        "manifest_path": str(manifest_path.relative_to(project)),
        "modified_at": iso_time(path.stat().st_mtime),
    }


def synthetic_run(output: str, key: str, config: dict) -> dict:
    mode, seed = parse_run_key(key)
    label, description = mode_display(mode)
    return {
        "id": f"{output}/{key}",
        "dir": key,
        "output": f"runs/{output}",
        "output_name": output,
        "group": output,
        "group_label": STAGE_LABELS.get(output, output),
        "is_smoke": output.startswith("smoke"),
        "mode": mode,
        "mode_label": label,
        "mode_description": description,
        "seed": seed,
        "label": f"{STAGE_LABELS.get(output, output)} · {label}" + (f" · seed {seed}" if seed is not None else ""),
        "config": config,
        "checkpoint": None,
        "history": [],
        "summary": {},
        "synthetic": True,
        "is_live": False,
        "manifest_path": None,
        "modified_at": None,
    }


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def recall_bins(values: list[float]) -> list[dict]:
    result = []
    for low, high, label in RECALL50_BINS:
        if label == "0":
            count = sum(1 for value in values if value == 0)
        elif label == "100%":
            count = sum(1 for value in values if value >= 1 - 1e-12)
        else:
            count = sum(1 for value in values if low < value <= high)
        result.append({"label": label, "count": count})
    return result


def session_queries(project: Path, session_ids: Iterable[int]) -> dict[int, dict]:
    index = project / "runs/kuaisearch_viewer/index.sqlite3"
    ids = sorted(set(session_ids))
    if not ids or not index.is_file():
        return {}
    result: dict[int, dict] = {}
    try:
        with sqlite3.connect(index.as_uri() + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            for start in range(0, len(ids), 800):
                batch = ids[start:start + 800]
                placeholders = ",".join("?" for _ in batch)
                for row in db.execute(
                    f"SELECT session_id, query, part, exposures, clicks, purchases "
                    f"FROM sessions WHERE session_id IN ({placeholders})", batch
                ):
                    result[row["session_id"]] = dict(row)
    except sqlite3.DatabaseError:
        return {}
    return result


def parquet_distribution(path: Path, queries: dict[int, dict]) -> dict | None:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except Exception:
        return None
    if not path.is_file():
        return None
    columns = ["session_id", "HR@10", "HR@20", "HR@50", "HR@100", "HR@1000",
               "Recall@50", "Recall@1000", "NDCG@20"]
    try:
        table = pq.read_table(path, columns=columns)
    except Exception:
        return None
    data = {name: table.column(name).to_pylist() for name in columns}
    total = len(data["session_id"])
    if not total:
        return None

    hr = {cut: data[f"HR@{cut}"] for cut in CUTS}
    recall50 = [value if finite(value) else 0.0 for value in data["Recall@50"]]
    recall1000 = [value if finite(value) else 0.0 for value in data["Recall@1000"]]
    ndcg = [value if finite(value) else 0.0 for value in data["NDCG@20"]]

    cumulative = {cut: sum(1 for value in hr[cut] if finite(value) and value >= 0.5) for cut in CUTS}
    first_hit: dict[str, int] = {}
    previous = 0
    for cut in CUTS:
        first_hit[str(cut)] = max(0, cumulative[cut] - previous)
        previous = cumulative[cut]
    first_hit["miss"] = max(0, total - cumulative[1000])
    hit_depth = [
        {"key": str(cut), "label": f"≤{cut}", "count": cumulative[cut]} for cut in CUTS
    ] + [{"key": "miss", "label": "1000 未命中", "count": first_hit["miss"]}]

    miss_rows = [i for i in range(total) if not (hr[1000][i] and hr[1000][i] >= 0.5)]
    late_rows = [
        i for i in range(total)
        if hr[1000][i] and hr[1000][i] >= 0.5 and not (hr[10][i] and hr[10][i] >= 0.5)
    ]
    best_rows = [i for i in range(total) if hr[10][i] and hr[10][i] >= 0.5]
    late_rows.sort(key=lambda i: (hr[100][i] or 0, recall50[i]))
    best_rows.sort(key=lambda i: (ndcg[i], recall50[i]), reverse=True)

    def case_row(index: int) -> dict:
        session_id = data["session_id"][index]
        meta = queries.get(session_id, {})
        return {
            "session_id": session_id,
            "query": meta.get("query"),
            "part": meta.get("part"),
            "exposures": meta.get("exposures"),
            "clicks": meta.get("clicks"),
            "purchases": meta.get("purchases"),
            "recall50": recall50[index],
            "recall1000": recall1000[index],
            "ndcg20": ndcg[index],
            "hr10": hr[10][index],
            "hr100": hr[100][index],
            "hr1000": hr[1000][index],
        }

    return {
        "requests": total,
        "hit_depth": hit_depth,
        "first_hit": first_hit,
        "miss_count": first_hit["miss"],
        "miss_rate": first_hit["miss"] / total,
        "late_count": len(late_rows),
        "recall50": {
            "bins": recall_bins(recall50),
            "mean": sum(recall50) / total,
            "p10": quantile(recall50, 0.10),
            "p25": quantile(recall50, 0.25),
            "p50": quantile(recall50, 0.50),
            "p75": quantile(recall50, 0.75),
            "p90": quantile(recall50, 0.90),
        },
        "recall1000": {
            "bins": recall_bins(recall1000),
            "mean": sum(recall1000) / total,
            "p50": quantile(recall1000, 0.50),
        },
        "ndcg20_mean": sum(ndcg) / total,
        "cases": {
            "miss": [case_row(i) for i in miss_rows[:CASE_LIMIT]],
            "late": [case_row(i) for i in late_rows[:CASE_LIMIT]],
            "best": [case_row(i) for i in best_rows[:CASE_LIMIT]],
        },
    }


def report_label(output: str, split: str, batch: str, run_count: int) -> str:
    if (output, split, batch) in REPORT_LABELS:
        return REPORT_LABELS[(output, split, batch)]
    if (output, split) in REPORT_LABELS_BY_OUTPUT:
        return REPORT_LABELS_BY_OUTPUT[(output, split)]
    stage = STAGE_LABELS.get(output, output)
    return f"{stage} · {run_count} 个运行"


def report_output(path: Path, project: Path) -> tuple[Path, str]:
    output_dir = path.parents[3]
    return output_dir, output_name(output_dir, project)


def discover_report_paths(project: Path) -> list[Path]:
    runs = project / "runs"
    paths = list(runs.glob("*/reports/*/*/metrics.json"))
    paths += list(runs.glob("*/*/reports/*/*/metrics.json"))
    return sorted(set(paths))


def previous_distributions() -> dict[tuple[str, str], tuple[str | None, dict]]:
    """Keep already-built per-request summaries when parquet support is absent."""
    path = HERE / "data/snapshot.json"
    if not path.is_file():
        return {}
    try:
        snapshot = read_json(path)
    except (OSError, ValueError):
        return {}
    result = {}
    for report in snapshot.get("reports", []):
        for key, entry in report.get("runs", {}).items():
            distribution = entry.get("distribution")
            if distribution:
                result[(report["id"], key)] = (report.get("generated_at"), distribution)
    return result


def discover_live_logs(project: Path) -> list[Path]:
    paths = list((project / "runs").glob("*/logs/**/*.log"))
    paths += list((project / "runs").glob("*/*/logs/**/*.log"))
    return sorted(set(paths))


def parse_live_run(path: Path, project: Path, existing: dict[str, dict]) -> dict | None:
    try:
        if path.stat().st_size > 20 * 1024 * 1024:
            return None
        if time.time() - path.stat().st_mtime > 72 * 3600:
            return None
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    points: list[dict] = []
    total_steps = 0
    mode = seed = None
    for line in lines:
        match = LIVE_LINE.match(line.strip())
        if not match:
            continue
        current_mode = match.group("mode")
        current_seed = int(match.group("seed"))
        if mode is not None and (current_mode, current_seed) != (mode, seed):
            points = []
        mode, seed = current_mode, current_seed
        step = int(match.group("step"))
        total_steps = int(match.group("total"))
        if points and step <= points[-1]["step"]:
            points = []
        value = float(match.group("loss"))
        if math.isfinite(value):
            points.append({"step": step, "epoch": None, "loss": round(value, 6)})
    if not points or mode is None or seed is None:
        return None
    relative = path.resolve().relative_to((project / "runs").resolve())
    output = relative.parts[0]
    run_id = f"{output}/{mode}-{seed}"
    if run_id in existing:
        return None
    label, description = mode_display(mode)
    history = points
    summary = training_summary(history)
    last = history[-1]
    summary["steps"] = last["step"]
    summary["logged_points"] = len(history)
    summary["epochs"] = None
    return {
        "id": run_id,
        "dir": f"{mode}-{seed}",
        "output": f"runs/{output}",
        "output_name": output,
        "group": output,
        "group_label": STAGE_LABELS.get(output, output),
        "is_smoke": output.startswith("smoke"),
        "is_live": True,
        "mode": mode,
        "mode_label": label,
        "mode_description": description,
        "seed": seed,
        "label": f"{STAGE_LABELS.get(output, output)} · {label} · seed {seed} · 训练中",
        "config": {},
        "checkpoint": None,
        "history": history,
        "summary": summary,
        "synthetic": False,
        "manifest_path": str(relative),
        "modified_at": iso_time(path.stat().st_mtime),
        "live": {
            "total_steps": total_steps,
            "last_step": last["step"],
            "last_loss": last["loss"],
            "progress": last["step"] / total_steps if total_steps else None,
            "log_path": str(relative),
        },
    }


def build(project: Path, *, with_distributions: bool = True) -> tuple[dict, dict]:
    project = project.resolve()
    old_distributions = previous_distributions()
    runs: dict[str, dict] = {}
    for path in sorted((project / "runs").glob("*/models/*/training.json")):
        run = load_run(path, project)
        if run["is_smoke"]:
            continue
        runs[run["id"]] = run
    for path in discover_live_logs(project):
        run = parse_live_run(path, project, runs)
        if run and not run["is_smoke"]:
            runs[run["id"]] = run

    reports = []
    report_paths = discover_report_paths(project)
    for path in report_paths:
        output_dir, output = report_output(path, project)
        if output.startswith("smoke"):
            continue
        split = path.parents[1].name
        batch = path.parent.name
        manifest_path = path.parent / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        metrics = read_json(path)
        raw_runs = metrics.get("runs", {})
        config = manifest.get("config") or metrics.get("config") or {}
        entry_runs = {}
        for key, raw in raw_runs.items():
            run_id = f"{output}/{key}"
            if run_id not in runs:
                runs[run_id] = synthetic_run(output, key, config)
            item = {field: raw[field] for field in RUN_FIELDS if field in raw}
            item["run_id"] = run_id
            item["distribution"] = None
            if with_distributions and not output.startswith("smoke"):
                item["distribution"] = parquet_distribution(path.parent / f"{key}.parquet", {})
            if item["distribution"] is None:
                old = old_distributions.get((f"{output}/{split}/{batch}", key))
                if old and old[0] == iso_time(path.stat().st_mtime):
                    item["distribution"] = old[1]
            entry_runs[key] = item
        report = {
            "id": f"{output}/{split}/{batch}",
            "output": output,
            "output_name": output,
            "group_label": STAGE_LABELS.get(output, output),
            "is_smoke": output.startswith("smoke"),
            "split": split,
            "batch": batch,
            "label": report_label(output, split, batch, len(entry_runs)),
            "generated_at": iso_time(path.stat().st_mtime),
            "modified_ts": path.stat().st_mtime,
            "config": config,
            "requests": metrics.get("requests"),
            "coverage": metrics.get("coverage"),
            "runs": entry_runs,
            "run_count": len(entry_runs),
            "summary": metrics.get("summary", {}),
            "paired_comparisons": metrics.get("paired_comparisons", {}),
            "joint_training_candidate_overlap": metrics.get("joint_training_candidate_overlap", {}),
        }
        reports.append(report)
    reports.sort(key=lambda item: item["modified_ts"], reverse=True)
    for report in reports:
        report.pop("modified_ts", None)

    # Attach queries to distribution cases after all parquet summaries exist.
    if with_distributions:
        wanted: set[int] = set()
        for report in reports:
            for entry in report["runs"].values():
                distribution = entry.get("distribution")
                if not distribution:
                    continue
                for group in distribution["cases"].values():
                    wanted.update(row["session_id"] for row in group)
        queries = session_queries(project, wanted)
        if queries:
            for report in reports:
                for entry in report["runs"].values():
                    distribution = entry.get("distribution")
                    if not distribution:
                        continue
                    for group in distribution["cases"].values():
                        for row in group:
                            meta = queries.get(row["session_id"], {})
                            row["query"] = meta.get("query")
                            row["part"] = meta.get("part")
                            row["exposures"] = meta.get("exposures")
                            row["clicks"] = meta.get("clicks")
                            row["purchases"] = meta.get("purchases")

    # Latest evaluation seen for each run and split.
    for run in runs.values():
        run["latest_metrics"] = {}
    for report in sorted(reports, key=lambda item: item["generated_at"]):
        for key, entry in report["runs"].items():
            run_id = entry["run_id"]
            run = runs.get(run_id)
            if not run:
                continue
            run["latest_metrics"][report["split"]] = {
                "report_id": report["id"],
                "report_label": report["label"],
                "generated_at": report["generated_at"],
                "metrics": entry.get("metrics", {}),
            }

    run_list = sorted(
        runs.values(),
        key=lambda run: (run["is_smoke"], 0 if run.get("is_live") else 1,
                         run["output_name"], run["mode"], run["seed"] or 0),
    )
    live_runs = [run for run in run_list if run.get("is_live")]
    report_list = reports

    latest: dict[str, str | None] = {}
    recommended: dict[str, str | None] = {}
    for split in ("validation", "test"):
        matching = [report for report in report_list if report["split"] == split]
        latest[split] = matching[0]["id"] if matching else None
        candidates = [report for report in matching if not report["is_smoke"]]
        if not candidates:
            candidates = matching
        if candidates:
            recommended[split] = max(
                candidates, key=lambda report: (report["run_count"], report["generated_at"])
            )["id"]
        else:
            recommended[split] = None

    overview = {
        "generated_at": iso_time(datetime.now().timestamp()),
        "project": str(project),
        "counts": {
            "runs": len(run_list),
            "training_runs": sum(1 for run in run_list if run["history"]),
            "reports": len(report_list),
            "validation_reports": sum(1 for report in report_list if report["split"] == "validation"),
            "test_reports": sum(1 for report in report_list if report["split"] == "test"),
            "training_points": sum(len(run["history"]) for run in run_list),
            "live_runs": len(live_runs),
        },
        "latest": latest,
        "recommended": recommended,
        "best_test": None,
        "latest_training": None,
        "reports": [
            {
                "id": report["id"],
                "split": report["split"],
                "label": report["label"],
                "output": report["output_name"],
                "run_count": report["run_count"],
                "generated_at": report["generated_at"],
            }
            for report in report_list
        ],
    }
    test_id = recommended.get("test")
    test_report = next((report for report in report_list if report["id"] == test_id), None)
    if test_report:
        best = max(
            test_report["runs"].items(),
            key=lambda item: item[1].get("metrics", {}).get("HR@1000", -math.inf),
            default=None,
        )
        if best:
            run = runs.get(best[1]["run_id"])
            overview["best_test"] = {
                "report_id": test_report["id"],
                "report_label": test_report["label"],
                "run_id": best[1]["run_id"],
                "run_label": run_label(run) if run else best[0],
                "metrics": {
                    key: best[1]["metrics"].get(key)
                    for key in ("HR@10", "HR@50", "HR@1000", "Recall@50", "Recall@1000", "NDCG@20")
                },
                "requests": test_report.get("requests"),
            }
    training_runs = [run for run in run_list if run["history"] and not run["is_smoke"]]
    if live_runs:
        latest_run = max(live_runs, key=lambda run: run["history"][-1]["step"])
        overview["latest_training"] = {
            "run_id": latest_run["id"],
            "run_label": run_label(latest_run),
            "steps": latest_run["summary"].get("steps"),
            "last_loss": latest_run["summary"].get("last_loss"),
            "modified_at": latest_run["modified_at"],
            "is_live": True,
            "progress": latest_run["live"].get("progress"),
            "total_steps": latest_run["live"].get("total_steps"),
        }
    elif training_runs:
        latest_run = max(training_runs, key=lambda run: run["history"][-1]["step"])
        overview["latest_training"] = {
            "run_id": latest_run["id"],
            "run_label": run_label(latest_run),
            "steps": latest_run["summary"].get("steps"),
            "last_loss": latest_run["summary"].get("last_loss"),
            "modified_at": latest_run["modified_at"],
            "is_live": False,
        }
    overview["live"] = [
        {
            "run_id": run["id"],
            "run_label": run_label(run),
            "mode": run["mode"],
            "seed": run["seed"],
            "last_step": run["live"]["last_step"],
            "total_steps": run["live"]["total_steps"],
            "progress": run["live"]["progress"],
            "last_loss": run["live"]["last_loss"],
            "log_path": run["live"]["log_path"],
            "modified_at": run["modified_at"],
        }
        for run in live_runs
    ]

    snapshot = {
        "schema_version": 1,
        "generated_at": overview["generated_at"],
        "project": str(project),
        "cuts": list(CUTS),
        "runs": run_list,
        "reports": report_list,
        "recommended": recommended,
        "latest": latest,
        "live_count": len(live_runs),
    }
    return snapshot, overview


def write_outputs(project: Path, snapshot: dict, overview: dict) -> None:
    data = HERE / "data"
    data.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    (data / "snapshot.json.tmp").write_text(payload, encoding="utf-8")
    (data / "snapshot.json.tmp").replace(data / "snapshot.json")
    (data / "summary.json.tmp").write_text(
        json.dumps(overview, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (data / "summary.json.tmp").replace(data / "summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--no-distributions", action="store_true",
                        help="skip per-request parquet summaries (no pyarrow needed)")
    args = parser.parse_args()
    project = args.project_root.resolve()
    snapshot, overview = build(project, with_distributions=not args.no_distributions)
    write_outputs(project, snapshot, overview)
    counts = overview["counts"]
    print(f"snapshot: {counts['runs']} runs, {counts['reports']} reports, "
          f"{counts['training_points']:,} training points")
    print(f"written: {HERE / 'data/snapshot.json'} ({len(json.dumps(snapshot)) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
