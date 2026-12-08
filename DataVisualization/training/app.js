"use strict";
const state = {data: null, run: null, step: null, tab: "overview", mainOnly: false, search: ""};
const isNum = (value) => value != null && Number.isFinite(Number(value));

function historyRuns() {
  return state.data.runs.filter((run) => run.history && run.history.length && !run.is_smoke);
}
function findRun(id) {
  return state.data.runs.find((run) => run.id === id) || null;
}
function setRunAddress(id) {
  const url = new URL(window.location.href);
  url.searchParams.set("run", id);
  history.replaceState(null, "", url);
}
function populatePicker() {
  const groups = new Map();
  for (const run of historyRuns()) {
    if (!groups.has(run.group_label)) groups.set(run.group_label, []);
    groups.get(run.group_label).push(run);
  }
  const order = ["主实验 lite", "扩展码表", "平滑词项", "Smoke 冒烟", "Smoke 草稿"];
  const names = [...groups.keys()].sort((a, b) => {
    const ia = order.indexOf(a), ib = order.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b, "zh-CN");
  });
  $("run-picker").innerHTML = names.map((name) => {
    const options = groups.get(name).sort((a, b) => a.mode.localeCompare(b.mode) || (a.seed ?? 0) - (b.seed ?? 0));
    return `<optgroup label="${esc(name)}">${options.map((run) =>
      `<option value="${esc(run.id)}">${esc(runShort(run))}${run.seed == null ? "" : ""} · ${num(run.summary?.steps)} 步</option>`).join("")}</optgroup>`;
  }).join("");
}

function chooseRun(id, {updateAddress = true} = {}) {
  const run = findRun(id);
  if (!run || !run.history.length) return;
  state.run = run;
  state.step = null;
  $("run-picker").value = run.id;
  if (updateAddress) setRunAddress(run.id);
  renderAll();
}

function overlayRuns() {
  const run = state.run;
  const mode = $("overlay-picker").value;
  let candidates = [run];
  if (mode === "same_mode") {
    candidates = state.data.runs.filter((item) => item.mode === run.mode && item.history.length && !item.is_smoke);
  } else if (mode === "same_stage") {
    candidates = state.data.runs.filter((item) => item.output_name === run.output_name && item.history.length && !item.is_smoke);
  } else if (mode === "abcd") {
    candidates = state.data.runs.filter((item) => item.output_name === "lite" && item.seed === 42 && ["a", "b", "c", "d"].includes(item.mode));
  } else if (mode === "all") {
    candidates = state.data.runs.filter((item) => item.history.length && !item.is_smoke);
  }
  const seen = new Set();
  return candidates.filter((item) => {
    if (seen.has(item.id)) return false;
    seen.add(item.id);
    return true;
  }).sort((a, b) => a.id.localeCompare(b.id));
}

function lineSeries() {
  const run = state.run;
  const windowSize = Number($("smoothing").value);
  const overlays = overlayRuns();
  return overlays.map((item) => {
    let points = item.history.filter((row) => isNum(row.loss)).map((row) => ({x: row.step, y: Number(row.loss)}));
    if (windowSize > 1) points = movingAverage(points, windowSize);
    points = sample(points, 2200);
    const selected = item.id === run.id;
    const dash = !selected && item.seed != null && item.seed !== run.seed ? `${4 + (item.seed % 3) * 2} 4` : "";
    return {
      name: runShort(item),
      color: colorForRun(item),
      points,
      opacity: selected ? 1 : (overlays.length > 8 ? 0.26 : 0.48),
      lineWidth: selected ? 2.6 : 1.4,
      dashed: dash
    };
  });
}

function renderLoss() {
  const run = state.run;
  const series = lineSeries();
  const chosen = series.find((item) => item.name === runShort(run)) || series[0];
  const maxStep = Math.max(...series.flatMap((item) => item.points.map((point) => point.x)), run.summary?.last_step || 1);
  legend("loss-legend", series.slice(0, 12).map((item) => ({name: item.name, color: item.color, dot: false})));
  if (series.length > 12) {
    $("loss-legend").innerHTML += `<span class="muted">… 另 ${series.length - 12} 条</span>`;
  }
  paintLine("loss-chart", series, {
    xMax: maxStep,
    best: run.summary?.best_step,
    bestLabel: `最低 loss · ${num(run.summary?.best_step)}`,
    selectedX: state.step,
    onSelect: (step) => selectStep(step),
    valueFormat: (value) => fixed(value, 4),
    xTitle: "Step",
    yFormat: (value) => value >= 10 ? value.toFixed(1) : value.toFixed(2),
    label: "训练 loss 曲线"
  });
  const summary = run.summary || {};
  const liveInfo = run.is_live ? ` · 训练中 ${num(run.live?.last_step)} / ${num(run.live?.total_steps)} 步` : "";
  $("loss-definition").textContent = `当前运行 ${num(summary.steps)} 步${summary.epochs == null ? "" : ` / ${num(summary.epochs)} epoch`}${liveInfo}；曲线按日志实际记录点绘制。叠加 ${series.length} 条曲线，平滑窗口 ${$("smoothing").value}。`;
  $("loss-badge").textContent = run.mode_label;
  $("loss-comparison").textContent = summary.best_loss == null ? "" :
    `最低 ${fixed(summary.best_loss, 4)}（${num(summary.best_step)} 步） → 末步 ${fixed(summary.last_loss, 4)}（${num(summary.last_step)} 步）`;
}

function selectStep(step) {
  state.step = step;
  const row = state.run.history.find((item) => item.step === step);
  const host = $("step-detail");
  if (!row) {
    host.hidden = true;
  } else {
    const bits = [`Step ${num(row.step)}`, `Epoch ${fixed(row.epoch, 2)}`, `loss ${fixed(row.loss, 4)}`];
    if (isNum(row.validation_recall_at_50)) bits.push(`验证 Recall@50 ${pct(row.validation_recall_at_50)}`);
    if (isNum(row.validation_hr_at_1000)) bits.push(`验证 HR@1000 ${pct(row.validation_hr_at_1000)}`);
    if (isNum(row.val_loss)) bits.push(`验证 loss ${fixed(row.val_loss, 4)}`);
    host.textContent = bits.join(" · ");
    host.hidden = false;
  }
  renderLoss();
}

function validationRows() {
  return state.run.history.filter((row) =>
    isNum(row.validation_recall_at_50) || isNum(row.validation_hr_at_1000) || isNum(row.val_loss));
}

function renderValidation() {
  const rows = validationRows();
  const series = [];
  if (rows.some((row) => isNum(row.validation_recall_at_50))) {
    series.push({name: "验证 Recall@50", color: C.green, dots: true,
      points: rows.filter((row) => isNum(row.validation_recall_at_50)).map((row) => ({x: row.step, y: row.validation_recall_at_50}))});
  }
  if (rows.some((row) => isNum(row.validation_hr_at_1000))) {
    series.push({name: "验证 HR@1000", color: C.blue, dots: true,
      points: rows.filter((row) => isNum(row.validation_hr_at_1000)).map((row) => ({x: row.step, y: row.validation_hr_at_1000}))});
  }
  legend("validation-legend", series);
  $("validation-note").textContent = rows.length
    ? `当前运行记录 ${rows.length} 个验证点；按实际记录步展示。验证 loss 只在明细表与单步详情中展示，避免与 0–1 指标共用纵轴。`
    : "当前运行没有写入训练中验证点；验证集指标请查看右侧“最新验证与测试指标”或“测试评估”页。";
  if (series.length) {
    paintLine("validation-chart", series, {
      xMax: Math.max(state.run.summary?.last_step || 1, ...rows.map((row) => row.step)),
      yMax: 1,
      yFormat: (value) => `${Math.round(value * 100)}%`,
      valueFormat: (value) => pct(value),
      xTitle: "Step",
      dots: true,
      empty: "没有可绘制的验证指标"
    });
  } else if (rows.some((row) => isNum(row.val_loss))) {
    paintLine("validation-chart", [{name: "验证 loss", color: C.orange, dots: true,
      points: rows.filter((row) => isNum(row.val_loss)).map((row) => ({x: row.step, y: row.val_loss}))}], {
      xMax: Math.max(state.run.summary?.last_step || 1, ...rows.map((row) => row.step)),
      valueFormat: (value) => fixed(value, 4),
      xTitle: "Step", dots: true
    });
  } else {
    paintLine("validation-chart", [], {empty: "该运行没有训练中验证点"});
  }
  const tableRows = rows.map((row) => [
    `<b>${num(row.step)}</b>`,
    fixed(row.epoch, 2),
    isNum(row.validation_recall_at_50) ? pct(row.validation_recall_at_50) : "—",
    isNum(row.validation_hr_at_1000) ? pct(row.validation_hr_at_1000) : "—",
    isNum(row.val_loss) ? fixed(row.val_loss, 4) : "—",
    isNum(row.val_loss_requests) ? num(row.val_loss_requests) : "—"
  ]);
  $("validation-points").innerHTML = tableRows.length
    ? table(["Step", "Epoch", "验证 Recall@50", "验证 HR@1000", "验证 loss", "验证请求数"], tableRows)
    : `<p class="empty-plot">没有训练中写入的验证点。</p>`;
}

function reportById(id) {
  return state.data.reports.find((report) => report.id === id) || null;
}

function renderLatest() {
  const run = state.run;
  const rows = [];
  for (const split of ["test", "validation"]) {
    const latest = run.latest_metrics?.[split];
    if (!latest) {
      rows.push(`<tr><td>${split === "test" ? "独立测试" : "验证"}</td><td colspan="7" class="text-right">没有包含此运行的${split === "test" ? "测试" : "验证"}报告</td></tr>`);
      continue;
    }
    const metrics = latest.metrics || {};
    const report = reportById(latest.report_id);
    rows.push(`<tr class="${report?.is_smoke ? "" : ""}"><td>${split === "test" ? "独立测试" : "验证"}<br><span class="pill ${report?.is_smoke ? "warn" : ""}">${esc(report?.label || latest.report_label)}</span></td>` +
      `<td>${esc(timeLabel(latest.generated_at))}</td>` +
      `<td>${pct(metrics["HR@10"])}</td><td>${pct(metrics["HR@50"])}</td><td><b>${pct(metrics["HR@1000"])}</b></td>` +
      `<td><b>${pct(metrics["Recall@50"])}</b></td><td>${pct(metrics["Recall@1000"])}</td><td>${pct(metrics["NDCG@20"])}</td></tr>`);
  }
  $("latest-evaluation").innerHTML = `<table class="data-table"><thead><tr><th>split / 报告</th><th>时间</th><th>HR@10</th><th>HR@50</th><th>HR@1000</th><th>Recall@50</th><th>Recall@1000</th><th>NDCG@20</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

function renderConfig() {
  const run = state.run;
  const config = run.config || {};
  const row = (key, value) => [key, value];
  kv("training-config", [
    row("运行 ID", `<code>${esc(run.id)}</code>`),
    row("stage", esc(run.group_label)),
    row("模式", esc(run.mode_label)),
    row("种子", run.seed == null ? "—" : esc(run.seed)),
    row("输出目录", `<code>${esc(run.output)}</code>`),
    row("profile", esc(config.profile)),
    row("microbatch", esc(config.microbatch)),
    row("effective_batch", esc(config.effective_batch)),
    row("epochs", esc(config.epochs)),
    row("learning_rate", esc(config.learning_rate)),
    row("warmup_steps", esc(config.warmup_steps)),
    row("query_tokens", esc(config.query_tokens)),
    row("beams", esc(Array.isArray(config.beams) ? config.beams.join(" / ") : config.beams)),
    row("retrieval_batch", esc(config.retrieval_batch)),
    row("cluster_capacity", esc(config.cluster_capacity)),
    row("embedding_batch", esc(config.embedding_batch)),
    row("训练中验证 loss", config.log_validation_loss == null ? "—" : (config.log_validation_loss ? "已记录" : "未记录"))
  ]);
  $("config-note").textContent = run.is_live
    ? `训练进程仍在写入；参数与 checkpoint 会在完成后导出。当前日志：${run.manifest_path}`
    : (run.manifest_path ? `参数来自 ${run.manifest_path}` : "合成记录没有独立的训练 manifest。");
  $("mode-badge").textContent = run.mode_label;
  const checkpoint = run.checkpoint;
  kv("checkpoint-config", [
    ["checkpoint step", checkpoint?.step == null ? "—" : esc(checkpoint.step)],
    ["backbone 哈希", checkpoint?.hashes?.["backbone.pt"] ? `<code>${esc(checkpoint.hashes["backbone.pt"].slice(0, 16))}…</code>` : "—"],
    ["文件哈希数", checkpoint?.hashes ? esc(Object.keys(checkpoint.hashes).length) : "—"],
    ["记录更新时间", esc(timeLabel(run.modified_at))],
    ["训练点", num(run.summary?.steps)]
  ]);
  $("mode-description").textContent = run.mode_description || "";
  const configEntries = Object.entries(config);
  $("full-config").innerHTML = configEntries.length
    ? table(["字段", "值"], configEntries.map(([key, value]) => [`<code>${esc(key)}</code>`, `<code>${esc(Array.isArray(value) ? value.join(", ") : value)}</code>`]))
    : `<p class="empty-plot">没有独立配置。</p>`;
  $("raw-config").textContent = JSON.stringify(config, null, 2);
  const peers = state.data.runs.filter((item) => item.output_name === run.output_name && item.id !== run.id);
  const rows = peers.map((item) => [
    `<a href="?run=${encodeURIComponent(item.id)}" data-run="${esc(item.id)}">${esc(runShort(item))}</a>`,
    num(item.summary?.steps),
    fixed(item.summary?.best_loss),
    fixed(item.summary?.last_loss),
    item.checkpoint?.step == null ? "—" : num(item.checkpoint.step)
  ]);
  $("stage-runs").innerHTML = rows.length ? table(["运行", "步数", "最低 loss", "末步 loss", "checkpoint"], rows) : `<p class="empty-plot">同 stage 没有其他运行。</p>`;
}

function renderHeadline() {
  const run = state.run;
  const summary = run.summary || {};
  const live = run.is_live ? (run.live || {}) : null;
  const test = run.latest_metrics?.test;
  const validation = run.latest_metrics?.validation;
  $("run-subtitle").textContent = `${run.label} · ${run.output}`;
  if (live) {
    $("headline-cards").innerHTML = [
      card("最低训练 loss", fixed(summary.best_loss), `Step ${num(summary.best_step)} · 已记录 ${num(summary.logged_points)} 个点`),
      card("最近 loss", fixed(live.last_loss), `Step ${num(live.last_step)} / ${num(live.total_steps)}`),
      card("训练进度", pct(live.progress), `${num(live.last_step)} / ${num(live.total_steps)} 步`),
      card("验证 / 测试", "—", "训练尚未完成；完成后会读取验证与独立测试报告")
    ].join("");
    $("run-summary").textContent = `训练中 · ${num(live.last_step)} / ${num(live.total_steps)} 步 · 最近 loss ${fixed(live.last_loss, 4)} · 日志 ${timeLabel(run.modified_at)}`;
    $("run-status").textContent = `训练中 ${pct(live.progress)}`;
    $("run-status").className = "badge";
    return;
  }
  $("headline-cards").innerHTML = [
    card("最低训练 loss", fixed(summary.best_loss), `Step ${num(summary.best_step)} · ${num(summary.steps)} 步`),
    card("末步训练 loss", fixed(summary.last_loss), `Step ${num(summary.last_step)} · epoch ${summary.epochs == null ? "—" : fixed(summary.epochs, 1)}`),
    card("最新测试 HR@1000", test ? pct(test.metrics?.["HR@1000"]) : "—", test ? `Recall@50 ${pct(test.metrics?.["Recall@50"])} · ${test.report_label}` : "没有包含此运行的测试报告"),
    card("最新验证 Recall@50", validation ? pct(validation.metrics?.["Recall@50"]) : "—", validation ? `HR@1000 ${pct(validation.metrics?.["HR@1000"])} · ${validation.report_label}` : "没有包含此运行的验证报告")
  ].join("");
  const checkpointMismatch = run.checkpoint?.step != null && summary.last_step != null && run.checkpoint.step !== summary.last_step;
  $("run-summary").textContent = `${num(summary.steps)} 步 · ${num(summary.epochs)} epoch · checkpoint ${num(run.checkpoint?.step)}${checkpointMismatch ? "（与末步不同）" : ""} · 更新 ${timeLabel(run.modified_at)}`;
  $("run-status").textContent = run.synthetic ? "仅评测记录" : `已保存 ${num(summary.steps)} 步`;
  $("run-status").className = "badge";
}

function filteredRuns() {
  const query = state.search.trim().toLowerCase();
  return state.data.runs.filter((run) => {
    if (run.is_smoke) return false;
    if (state.mainOnly && run.output_name !== "lite") return false;
    if (!query) return true;
    return [run.id, run.label, run.mode, run.mode_label, String(run.seed ?? ""), run.group_label].join(" ").toLowerCase().includes(query);
  });
}

function renderRunsTable() {
  const rows = filteredRuns();
  const body = rows.map((run) => {
    const test = run.latest_metrics?.test?.metrics;
    const validation = run.latest_metrics?.validation?.metrics;
    return [
      `<b>${esc(runShort(run))}</b>${run.synthetic ? ' <span class="pill">评测</span>' : ""}${run.is_live ? ' <span class="pill">训练中</span>' : ""}`,
      esc(run.group_label),
      esc(run.mode),
      run.seed == null ? "—" : esc(run.seed),
      num(run.summary?.steps),
      fixed(run.summary?.best_loss),
      fixed(run.summary?.last_loss),
      fixed(run.history.find((item) => isNum(item.validation_recall_at_50))?.validation_recall_at_50),
      run.checkpoint?.step == null ? "—" : num(run.checkpoint.step),
      test ? pct(test["HR@1000"]) : "—",
      validation ? pct(validation["Recall@50"]) : "—"
    ];
  });
  $("runs-table").innerHTML = table(
    ["运行", "stage", "模式", "seed", "步数", "最低 loss", "末步 loss", "末步验证 Recall@50", "checkpoint", "测试 HR@1000", "验证 Recall@50"],
    body,
    (index) => `clickable${rows[index].id === state.run?.id ? " selected-row" : ""}`,
    (index) => `data-run="${esc(rows[index].id)}"`
  );
}

function renderLive() {
  const lives = state.data.runs.filter((run) => run.is_live && !run.is_smoke);
  const host = $("live-training");
  if (!lives.length) { host.hidden = true; host.innerHTML = ""; return; }
  host.hidden = false;
  host.innerHTML = `<div class="section-heading"><div><h2>进行中的训练</h2><p>读取训练进程正在写入的日志；点击右上角“刷新快照”更新。完成后会切换为已保存的 training.json / checkpoint。</p></div><span class="badge">${lives.length} 个训练进程</span></div>` +
    `<div class="live-grid">${lives.map((run) => {
      const live = run.live || {};
      const progress = live.progress == null ? 0 : live.progress;
      return `<div class="live-card ${run.id === state.run?.id ? "selected" : ""}" data-live="${esc(run.id)}" tabindex="0" role="button" aria-label="查看 ${esc(runShort(run))} 的实时 loss">` +
        `<div class="head"><div><div class="title">${esc(runShort(run))}</div><div class="stage">${esc(run.group_label)}</div></div><span class="pill">训练中</span></div>` +
        `<div class="nums"><div>步数<b>${num(live.last_step)} / ${num(live.total_steps)}</b></div><div>进度<b>${pct(progress)}</b></div><div>最近 loss<b>${fixed(live.last_loss, 4)}</b></div></div>` +
        `<div class="progress" aria-hidden="true"><span style="width:${(progress * 100).toFixed(2)}%"></span></div>` +
        `<div class="log">${esc(live.log_path || "—")}</div></div>`;
    }).join("")}</div>`;
}

function renderAll() {
  if (!state.run) return;
  renderLive();
  renderHeadline();
  renderLoss();
  renderValidation();
  renderLatest();
  renderConfig();
  renderRunsTable();
  $("snapshot-time").textContent = timeLabel(state.data.generated_at);
}

function downloadCurrentCSV() {
  const run = state.run;
  const headers = ["step", "epoch", "loss", "validation_recall_at_50", "validation_hr_at_1000", "val_loss", "val_loss_requests"];
  const rows = run.history.map((row) => headers.map((key) => row[key] ?? ""));
  csv(`${run.id.replace(/[\\/]/g, "_")}_training.csv`, headers, rows);
}
function downloadRunsCSV() {
  const headers = ["run_id", "stage", "mode", "seed", "steps", "best_loss", "best_step", "last_loss", "checkpoint_step", "test_HR@1000", "validation_Recall@50"];
  const rows = filteredRuns().map((run) => [
    run.id, run.group_label, run.mode, run.seed ?? "", run.summary?.steps ?? "", run.summary?.best_loss ?? "",
    run.summary?.best_step ?? "", run.summary?.last_loss ?? "", run.checkpoint?.step ?? "",
    run.latest_metrics?.test?.metrics?.["HR@1000"] ?? "", run.latest_metrics?.validation?.metrics?.["Recall@50"] ?? ""
  ]);
  csv("tsgr_runs.csv", headers, rows);
}

async function load() {
  $("load-error").hidden = true;
  try {
    state.data = await fetchJSON("/api/snapshot");
    populatePicker();
    const requested = new URLSearchParams(window.location.search).get("run");
    const live = historyRuns().filter((run) => run.is_live);
    const fallback = live[0] || historyRuns().find((run) => run.id === "lite/c-42") || historyRuns().find((run) => !run.is_smoke) || historyRuns()[0];
    state.run = findRun(requested) || fallback;
    if (!state.run) throw new Error("快照里没有可用的训练记录");
    state.step = null;
    $("run-picker").value = state.run.id;
    renderAll();
  } catch (error) {
    $("load-error").hidden = false;
    $("load-error").textContent = `读取失败 · ${error.message}`;
    $("run-status").textContent = "读取失败";
  }
}

$("run-picker").addEventListener("change", (event) => chooseRun(event.target.value));
$("overlay-picker").addEventListener("change", renderLoss);
$("smoothing").addEventListener("change", renderLoss);
$("refresh").addEventListener("click", async () => {
  const button = $("refresh");
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "重建中…";
  $("run-status").textContent = "正在重建快照…";
  try {
    await rebuildSnapshot();
    await load();
  } catch (error) {
    $("load-error").hidden = false;
    $("load-error").textContent = `重建失败 · ${error.message}`;
    $("run-status").textContent = "重建失败";
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
});
$("download-training").addEventListener("click", downloadCurrentCSV);
$("download-runs").addEventListener("click", downloadRunsCSV);
$("main-only").addEventListener("change", (event) => { state.mainOnly = event.target.checked; renderRunsTable(); });
$("run-search").addEventListener("input", (event) => { state.search = event.target.value; renderRunsTable(); });
$("live-training").addEventListener("click", (event) => {
  const card = event.target.closest("[data-live]");
  if (card) chooseRun(card.dataset.live);
});
$("live-training").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") return;
  const card = event.target.closest("[data-live]");
  if (card) { event.preventDefault(); chooseRun(card.dataset.live); }
});
$("runs-table").addEventListener("click", (event) => {
  const row = event.target.closest("[data-run]");
  if (row) chooseRun(row.dataset.run);
});
$("stage-runs").addEventListener("click", (event) => {
  const link = event.target.closest("[data-run]");
  if (link) { event.preventDefault(); chooseRun(link.dataset.run); }
});
initTabs("overview");
globalThis.testAPI = {state, load, renderAll, renderLoss, renderRunsTable, chooseRun, setTab};
load();
