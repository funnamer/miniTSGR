"use strict";
const state = {data: null, split: "test", reportId: null, runKey: null, metric: "HR@1000", compare: new Set(), tab: "overview"};
const SPLITS = {test: "独立测试", validation: "验证集"};
const isNum = (value) => value != null && Number.isFinite(Number(value));
const rate = (value) => isNum(value) ? pct(value) : "—";

function reportList() {
  return state.data.reports.filter((report) => report.split === state.split);
}
function currentReport() {
  return state.data.reports.find((report) => report.id === state.reportId) || null;
}
function currentEntry() {
  const report = currentReport();
  return report?.runs?.[state.runKey] || null;
}
function reportRuns() {
  const report = currentReport();
  return report ? Object.entries(report.runs) : [];
}
function runRecord(key) {
  const entry = currentReport()?.runs?.[key];
  return state.data.runs.find((run) => run.id === entry?.run_id) || null;
}
function runLabel(key) {
  const run = runRecord(key);
  return run ? runShort(run) : key;
}
function runColor(key) {
  const run = runRecord(key);
  return run ? colorForRun(run) : C.muted;
}
function metricValue(key, metric = state.metric) {
  return metricOf(currentReport()?.runs?.[key], metric);
}
function sortedRuns(metric = state.metric) {
  return reportRuns().map(([key, entry]) => ({
    key, entry, value: metricOf(entry, metric)
  })).sort((a, b) => (isNum(b.value) ? b.value : -Infinity) - (isNum(a.value) ? a.value : -Infinity));
}
function defaultRunKey(report) {
  const preferred = ["weighted-42", "vrm_joint-42", "c-42", "b-42", "a-42", "presft-42", "d-42"];
  for (const key of preferred) if (report.runs[key]) return key;
  const best = Object.entries(report.runs).sort((a, b) =>
    (metricOf(b[1], "HR@1000") ?? -Infinity) - (metricOf(a[1], "HR@1000") ?? -Infinity))[0];
  return best ? best[0] : null;
}
function setAddress() {
  const url = new URL(window.location.href);
  url.searchParams.set("split", state.split);
  url.searchParams.set("report", state.reportId || "");
  url.searchParams.set("run", state.runKey || "");
  url.searchParams.set("metric", state.metric);
  history.replaceState(null, "", url);
}

function populateReportPicker() {
  const reports = reportList();
  $("report-picker").innerHTML = reports.map((report) =>
    `<option value="${esc(report.id)}">${esc(report.label)} · ${num(report.run_count)} 个运行 · ${esc(timeLabel(report.generated_at))}</option>`).join("");
  if (state.reportId) $("report-picker").value = state.reportId;
}
function populateRunPicker() {
  const runs = sortedRuns();
  $("run-picker").innerHTML = runs.map((item) =>
    `<option value="${esc(item.key)}">${esc(runLabel(item.key))} · ${esc(state.metric)} ${rate(item.value)}</option>`).join("");
  if (state.runKey) $("run-picker").value = state.runKey;
}
function populateMetricPicker() {
  $("metric-picker").innerHTML = METRICS.map((metric) =>
    `<option value="${esc(metric)}">${esc(metric)}</option>`).join("");
  $("metric-picker").value = state.metric;
}

function chooseSplit(split) {
  if (state.split === split) return;
  state.split = split;
  document.querySelectorAll("[data-split]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.split === split)));
  const reports = reportList();
  if (!reports.length) { state.reportId = null; state.runKey = null; renderAll(); return; }
  const preferred = state.data.recommended?.[split];
  state.reportId = reports.some((report) => report.id === preferred) ? preferred : reports[0].id;
  const report = currentReport();
  state.runKey = defaultRunKey(report);
  populateReportPicker(); populateRunPicker(); initCompare(); renderAll();
}
function chooseReport(id) {
  state.reportId = id;
  const report = currentReport();
  state.runKey = defaultRunKey(report);
  populateRunPicker(); initCompare(); renderAll();
}
function chooseRun(key) {
  if (!key || !currentReport()?.runs?.[key]) return;
  state.runKey = key;
  $("run-picker").value = key;
  renderAll();
}

function renderHeader() {
  const report = currentReport();
  if (!report) {
    $("report-subtitle").textContent = "没有可用的评测报告";
    $("report-summary").textContent = "";
    $("report-status").textContent = "无报告";
    return;
  }
  $("report-subtitle").textContent = `${report.label} · ${SPLITS[state.split]} · ${report.output_name}`;
  const coverage = report.coverage || {};
  $("report-summary").textContent = `${num(report.run_count)} 个运行 · 有正例请求 ${num(report.requests)} · 原始请求 ${num(coverage.requests)} · 报告更新 ${timeLabel(report.generated_at)}`;
  $("report-status").textContent = `${SPLITS[state.split]} · ${num(report.run_count)} 个运行`;
  $("snapshot-time").textContent = timeLabel(state.data.generated_at);
}

function renderCards() {
  const entry = currentEntry();
  const report = currentReport();
  if (!entry) { $("headline-cards").innerHTML = ""; return; }
  const metrics = entry.metrics || {};
  const distribution = entry.distribution;
  const missRate = distribution ? distribution.miss_rate : null;
  $("headline-cards").innerHTML = [
    card("HR@1000", rate(metrics["HR@1000"]), `${report.label} · 1000 候选内至少命中一个正例`),
    card("Recall@50", rate(metrics["Recall@50"]), `Recall@1000 ${rate(metrics["Recall@1000"])} · 正例 pair 口径`),
    card("NDCG@20", rate(metrics["NDCG@20"]), `HR@10 ${rate(metrics["HR@10"])} · HR@50 ${rate(metrics["HR@50"])}`),
    card("零命中率", distribution ? pct(missRate) : "—", distribution ? `${num(distribution.miss_count)} / ${num(distribution.requests)} 请求在 1000 内未命中` : "缺少逐请求 parquet 分布")
  ].join("");
}

function renderOverview() {
  const report = currentReport();
  if (!report || !state.runKey) return;
  const runs = sortedRuns();
  const selected = currentEntry();
  $("comparison-note").textContent = `批次 ${report.label} · ${SPLITS[state.split]} · 指标 ${state.metric} · 共 ${num(runs.length)} 个运行。`;
  $("metric-badge").textContent = state.metric;
  const modes = [...new Set(runs.map((item) => runRecord(item.key)?.mode).filter(Boolean))];
  legend("mode-legend", modes.map((mode) => ({name: modeLabel(mode), color: modeColor(mode)})));
  const fixedMax = state.metric === "NDCG@20" ? null : 1;
  const barMax = fixedMax ?? Math.max(...runs.map((item) => isNum(item.value) ? item.value : 0), 1e-9) * 1.05;
  paintBars("comparison-bars", runs.map((item) => ({
    id: item.key, label: runLabel(item.key), value: item.value, color: runColor(item.key)
  })), {
    max: barMax,
    selected: state.runKey,
    valueFormat: rate,
    onSelect: (key) => chooseRun(key),
    note: `横条按 ${state.metric}；${fixedMax ? "统一 0–100% 刻度" : "按当前最大值缩放"}。点击任意条切换运行。`
  });
  renderCutChart();
  renderCompareBoxes();
  renderMetricsTable(runs);
  renderPaired();
}

function initCompare() {
  state.compare = new Set(sortedRuns().filter((item) => item.key !== state.runKey).slice(0, 2).map((item) => item.key));
}
function renderCompareBoxes() {
  const runs = sortedRuns();
  $("compare-boxes").innerHTML = runs.map((item) =>
    `<label><input type="checkbox" value="${esc(item.key)}" ${state.compare.has(item.key) || item.key === state.runKey ? "checked" : ""} ${item.key === state.runKey ? "disabled" : ""}> ${esc(runLabel(item.key))}</label>`).join("");
}

function renderCutChart() {
  const keys = [state.runKey, ...state.compare].filter((key) => currentReport()?.runs?.[key]);
  const series = [];
  for (const key of [...new Set(keys)]) {
    const entry = currentReport().runs[key];
    const selected = key === state.runKey;
    const color = runColor(key);
    series.push({
      name: `${runLabel(key)} · HR`,
      color, opacity: selected ? 1 : 0.6, lineWidth: selected ? 2.6 : 1.5,
      dashed: selected ? "" : "5 4", dots: true,
      points: CUTS.map((cut) => ({x: cut, y: metricOf(entry, `HR@${cut}`)})).filter((point) => isNum(point.y))
    });
    if (selected) {
      series.push({
        name: `${runLabel(key)} · Recall`,
        color: C.orange, dots: true, lineWidth: 2.2,
        points: CUTS.map((cut) => ({x: cut, y: metricOf(entry, `Recall@${cut}`)})).filter((point) => isNum(point.y))
      });
    }
  }
  legend("cut-legend", series.map((item) => ({name: item.name, color: item.color, dot: true})));
  paintLine("cut-chart", series, {
    xMax: 1000, xMin: 10, yMax: 1, logX: true, xTicks: CUTS,
    yFormat: (value) => `${Math.round(value * 100)}%`, valueFormat: (value) => pct(value),
    xTitle: "截断 k（对数轴）", xFormat: (value) => num(Math.round(value)),
    label: "HR 与 Recall 随截断变化"
  });
}

function renderMetricsTable(runs) {
  const headers = ["运行", "模式", ...METRICS];
  const rows = runs.map((item) => {
    const record = runRecord(item.key);
    const entry = item.entry;
    return [
      `<b>${esc(runLabel(item.key))}</b>`,
      esc(record?.mode ?? "—"),
      ...METRICS.map((metric) => metric === state.metric ? `<b>${rate(metricOf(entry, metric))}</b>` : rate(metricOf(entry, metric)))
    ];
  });
  $("metrics-table").innerHTML = table(headers, rows,
    (index) => `clickable${index === 0 ? " best-row" : ""}${runs[index].key === state.runKey ? " selected-row" : ""}`,
    (index) => `data-run="${esc(runs[index].key)}"`);
}
function renderPaired() {
  const report = currentReport();
  const pairs = report?.paired_comparisons || {};
  const rows = [];
  for (const [pair, metrics] of Object.entries(pairs)) {
    for (const metric of METRICS) {
      const item = metrics[metric];
      if (!item) continue;
      const ci = item.user_clustered_95ci_pp;
      const excludes = Array.isArray(ci) && (ci[0] > 0 || ci[1] < 0);
      rows.push([
        `<code>${esc(pair)}</code>`,
        esc(metric),
        `<b>${fmtPp(item.difference_pp)}</b>`,
        Array.isArray(ci) ? `[${fmtPp(ci[0])}, ${fmtPp(ci[1])}]` : "—",
        Array.isArray(ci) ? `<span class="pill ${excludes ? "" : "warn"}">${excludes ? "CI 不含 0" : "CI 含 0"}</span>` : "—"
      ]);
    }
  }
  $("paired-table").innerHTML = rows.length
    ? table(["配对（前者 − 后者）", "指标", "差值", "95% CI", "说明"], rows)
    : `<p class="empty-plot">该报告没有保存配对比较。</p>`;
  if (Object.keys(pairs).length) {
    $("paired-note").textContent = `用户聚类 bootstrap 95% CI；配对键“前者 − 后者”。共 ${Object.keys(pairs).length} 组配对，${rows.length} 个指标差值。`;
  }
}
function fmtPp(value) {
  return value == null || !Number.isFinite(Number(value)) ? "—" : `${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(2)} pp`;
}

function renderDistribution() {
  const entry = currentEntry();
  const report = currentReport();
  const distribution = entry?.distribution;
  if (!distribution) {
    $("distribution-badge").textContent = "无逐请求分布";
    $("hit-stack").innerHTML = `<div class="empty-plot">该运行没有逐请求 parquet，或快照构建时未安装 pyarrow。运行 <code>python3 DataVisualization/build_snapshot.py</code> 重新生成。</div>`;
    ["hit-legend", "hit-table", "recall-bins", "recall-quantiles", "branch-table", "click-table", "miss-bars"].forEach((id) => { $(id).innerHTML = ""; });
    return;
  }
  $("distribution-badge").textContent = `${runLabel(state.runKey)} · ${num(distribution.requests)} 请求`;
  const first = distribution.first_hit;
  const segments = [
    {key: "10", label: "≤10", value: first["10"], color: HIT_COLORS[0]},
    {key: "20", label: "11–20", value: first["20"], color: HIT_COLORS[1]},
    {key: "50", label: "21–50", value: first["50"], color: HIT_COLORS[2]},
    {key: "100", label: "51–100", value: first["100"], color: HIT_COLORS[3]},
    {key: "1000", label: "101–1000", value: first["1000"], color: HIT_COLORS[4]},
    {key: "miss", label: "1000 未命中", value: first.miss, color: HIT_COLORS[5]}
  ];
  renderStack($("hit-stack"), segments);
  $("hit-legend").innerHTML = segments.map((segment) =>
    `<span><i style="--c:${segment.color}"></i>${esc(segment.label)} ${num(segment.value)}（${pct(segment.value / distribution.requests)}）</span>`).join("");
  const hitRows = distribution.hit_depth.map((row) => {
    const exclusive = row.key === "miss" ? first.miss : first[row.key];
    return [`<b>${esc(row.label)}</b>`, num(row.count), pct(row.count / distribution.requests), num(exclusive), pct(exclusive / distribution.requests)];
  });
  $("hit-table").innerHTML = table(["截断 / 未命中", "累计命中请求", "累计占比", "该区间首次命中", "该区间占比"], hitRows);

  const binColors = ["#b9c6bf", "#94bfa5", "#74ab8d", "#5f9e7f", "#3f8f7a", "#c9a24a", "#b76d41", "#287b69"];
  paintBars("recall-bins", distribution.recall50.bins.map((bin, index) => ({
    label: bin.label, value: bin.count, color: binColors[index] || C.green
  })), {
    max: Math.max(...distribution.recall50.bins.map((bin) => bin.count), 1),
    valueFormat: (value) => `${num(value)} 条`,
    note: "Recall@50 分箱的请求数；0 表示该请求在 50 内没有命中任何正例。"
  });
  $("recall-quantiles").innerHTML = [
    ["均值", pct(distribution.recall50.mean)],
    ["P25", pct(distribution.recall50.p25)],
    ["中位数", pct(distribution.recall50.p50)],
    ["P75", pct(distribution.recall50.p75)],
    ["P90", pct(distribution.recall50.p90)],
    ["Recall@1000 均值", pct(distribution.recall1000.mean)]
  ].map(([label, value]) => `<div class="quantile"><b>${esc(value)}</b><span>${esc(label)}</span></div>`).join("");

  const strata = entry.query_branch_strata || {};
  const strataRows = Object.entries(strata).map(([name, item]) => {
    const metrics = item.metrics || {};
    return [esc(name === "matched" ? "命中查询词分支" : "默认表"), num(item.requests), rate(metrics["HR@50"]), rate(metrics["HR@1000"]), rate(metrics["Recall@50"]), rate(metrics["NDCG@20"])];
  });
  $("branch-table").innerHTML = strataRows.length
    ? table(["分层", "请求", "HR@50", "HR@1000", "Recall@50", "NDCG@20"], strataRows)
    : `<p class="empty-plot">没有分支分层记录。</p>`;

  const clicks = entry.positive_recall_at_50_by_stats_clicks || {};
  const clickRows = Object.entries(clicks).map(([bucket, item]) =>
    [`<b>${esc(bucket)}</b>`, num(item.positive_pairs), rate(item.recall)]);
  $("click-table").innerHTML = clickRows.length
    ? table(["统计窗口点击数", "正例 pair", "Recall@50"], clickRows)
    : `<p class="empty-plot">没有点击分层记录。</p>`;

  const missItems = reportRuns().filter(([, item]) => item.distribution).map(([key, item]) => ({
    id: key, label: runLabel(key), value: item.distribution.miss_rate, color: runColor(key)
  })).sort((a, b) => b.value - a.value);
  paintBars("miss-bars", missItems, {
    max: 1, selected: state.runKey, valueFormat: rate,
    onSelect: (key) => chooseRun(key),
    note: "零命中率按各运行自己的有正例请求数计算；条越短越好。"
  });
}

function renderCaseList(hostId, rows, emptyText) {
  const host = $(hostId);
  if (!rows || !rows.length) {
    host.innerHTML = `<p class="empty-plot">${esc(emptyText)}</p>`;
    return;
  }
  host.innerHTML = rows.map((row) => {
    const query = row.query || `会话 #${row.session_id}`;
    const behavior = row.exposures == null ? "" : `曝 ${row.exposures} · 点 ${row.clicks ?? "—"} · 购 ${row.purchases ?? "—"}`;
    return `<div class="case-row"><div><div class="query">${esc(query)}</div>` +
      `<div class="meta">#${esc(row.session_id)} · ${esc(row.part || "—")} · ${esc(behavior)}</div></div>` +
      `<div class="nums"><div>HR@10<b>${Number(row.hr10) >= .5 ? "命中" : "未命中"}</b></div><div>HR@1000<b>${Number(row.hr1000) >= .5 ? "命中" : "未命中"}</b></div>` +
      `<div>Recall@50<b>${rate(row.recall50)}</b></div><div>NDCG@20<b>${rate(row.ndcg20)}</b></div>` +
      `<div><a href="/cases/?case=${encodeURIComponent(row.session_id)}" target="_blank" rel="noopener">在 Case 浏览打开 →</a></div></div></div>`;
  }).join("");
}
function renderCases() {
  const distribution = currentEntry()?.distribution;
  if (!distribution) {
    renderCaseList("case-miss", [], "缺少逐请求 parquet，无法列出 Case。");
    renderCaseList("case-late", [], "缺少逐请求 parquet，无法列出 Case。");
    renderCaseList("case-best", [], "缺少逐请求 parquet，无法列出 Case。");
    return;
  }
  renderCaseList("case-miss", distribution.cases.miss, "该运行在 1000 内没有完全未命中的请求。");
  renderCaseList("case-late", distribution.cases.late, "没有“1000 命中但前 10 未命中”的请求。");
  renderCaseList("case-best", distribution.cases.best, "没有前 10 命中的请求。");
}

function renderCoverage() {
  const report = currentReport();
  if (!report) return;
  const coverage = report.coverage || {};
  const items = [
    ["原始请求", coverage.requests],
    ["有正例请求", coverage.positive_requests ?? report.requests],
    ["保留请求", coverage.retained_requests],
    ["正例 pair", coverage.positive_pairs],
    ["覆盖正例 pair", coverage.covered_positive_pairs],
    ["之前曝光正例 pair", coverage.previously_exposed_positive_pairs]
  ];
  $("coverage-cards").innerHTML = items.map(([label, value]) => `<div><b>${num(value)}</b><span>${esc(label)}</span></div>`).join("");
  const config = report.config || {};
  $("coverage-note").hidden = false;
  $("coverage-note").textContent = `批次 ${report.label} · beams ${Array.isArray(config.beams) ? config.beams.join(" / ") : "—"} · retrieval_batch ${config.retrieval_batch ?? "—"} · seeds ${Array.isArray(config.seeds) ? config.seeds.join(", ") : "—"} · 生成于 ${timeLabel(report.generated_at)}`;
  const rows = reportRuns().map(([key, entry]) => [
    `<b>${esc(runLabel(key))}</b>`,
    fixed(entry.candidate_mean, 1),
    rate(entry.prefix_hit_rate_at_level_1),
    rate(entry.prefix_hit_rate_at_level_2),
    entry.retrieval_seconds == null ? "—" : `${num(Math.round(entry.retrieval_seconds))} s`,
    entry.mean_seconds_per_query == null ? "—" : `${Number(entry.mean_seconds_per_query).toFixed(4)} s`
  ]);
  $("diagnostics-table").innerHTML = table(["运行", "候选均值", "一级前缀命中", "二级前缀命中", "检索耗时", "单请求均值"], rows);
}

function renderAll() {
  if (!state.reportId) {
    $("load-error").hidden = false;
    $("load-error").textContent = `没有 ${SPLITS[state.split]} 报告。请运行 build_snapshot.py 或切换 split。`;
    return;
  }
  if (!state.runKey) state.runKey = defaultRunKey(currentReport());
  $("run-picker").value = state.runKey || "";
  setAddress();
  renderHeader();
  renderCards();
  renderOverview();
  renderDistribution();
  renderCases();
  renderCoverage();
}

function downloadMetrics() {
  const report = currentReport();
  if (!report) return;
  const headers = ["run", "mode", "seed", ...METRICS];
  const rows = sortedRuns().map((item) => {
    const run = runRecord(item.key);
    return [item.key, run?.mode ?? "", run?.seed ?? "", ...METRICS.map((metric) => metricOf(item.entry, metric) ?? "")];
  });
  csv(`tsgr_${report.split}_${report.batch}_metrics.csv`, headers, rows);
}

async function load() {
  $("load-error").hidden = true;
  try {
    state.data = await fetchJSON("/api/snapshot");
    const params = new URLSearchParams(window.location.search);
    state.split = params.get("split") === "validation" ? "validation" : "test";
    state.metric = METRICS.includes(params.get("metric")) ? params.get("metric") : "HR@1000";
    document.querySelectorAll("[data-split]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.split === state.split)));
    populateMetricPicker();
    const reports = reportList();
    if (!reports.length) throw new Error(`没有 ${SPLITS[state.split]} 报告`);
    const requestedReport = params.get("report");
    state.reportId = reports.some((report) => report.id === requestedReport)
      ? requestedReport
      : (reports.some((report) => report.id === state.data.recommended?.[state.split]) ? state.data.recommended[state.split] : reports[0].id);
    populateReportPicker();
    const report = currentReport();
    const requestedRun = params.get("run");
    state.runKey = report.runs[requestedRun] ? requestedRun : defaultRunKey(report);
    populateRunPicker();
    initCompare();
    renderAll();
  } catch (error) {
    $("load-error").hidden = false;
    $("load-error").textContent = `读取失败 · ${error.message}`;
    $("report-status").textContent = "读取失败";
  }
}

document.querySelectorAll("[data-split]").forEach((button) => button.addEventListener("click", () => chooseSplit(button.dataset.split)));
$("report-picker").addEventListener("change", (event) => chooseReport(event.target.value));
$("run-picker").addEventListener("change", (event) => chooseRun(event.target.value));
$("metric-picker").addEventListener("change", (event) => {
  state.metric = event.target.value;
  populateRunPicker();
  renderOverview();
  setAddress();
});
$("compare-boxes").addEventListener("change", (event) => {
  const key = event.target.value;
  if (event.target.checked) state.compare.add(key); else state.compare.delete(key);
  renderCutChart();
});
$("metrics-table").addEventListener("click", (event) => {
  const row = event.target.closest("[data-run]");
  if (row) chooseRun(row.dataset.run);
});
$("refresh").addEventListener("click", async () => {
  const button = $("refresh");
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "重建中…";
  $("report-status").textContent = "正在重建快照…";
  try {
    await rebuildSnapshot();
    await load();
  } catch (error) {
    $("load-error").hidden = false;
    $("load-error").textContent = `重建失败 · ${error.message}`;
    $("report-status").textContent = "重建失败";
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
});
$("download-metrics").addEventListener("click", downloadMetrics);
initTabs("overview");
globalThis.testAPI = {state, load, renderAll, renderOverview, renderDistribution, chooseRun, chooseSplit, chooseReport};
load();
