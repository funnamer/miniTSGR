"use strict";
const C = {
  green: "#287b69", orange: "#b76d41", blue: "#4e78a1", purple: "#8b6c99",
  gold: "#c9a24a", red: "#a9553f", muted: "#809389", gray: "#9aa9a1",
  teal2: "#5f9e7f", ink: "#234b3c"
};
const MODE_COLORS = {
  a: C.blue, b: C.green, c: C.orange, d: C.purple,
  presft_control: "#7f968b", presft: C.teal2,
  single: C.gold, equal: "#6c8f70", weighted: C.red,
  vrm_frozen: "#7a8fb5", vrm_control: "#9a7b5a", vrm_joint: "#6b5b95",
  bm25: "#83919a", bge: "#b08b4f", rrf: "#4f8b8b",
  b_weighted: C.green, c_weighted: C.orange
};
const METRICS = ["HR@10", "HR@20", "HR@50", "HR@100", "HR@1000",
  "Recall@10", "Recall@20", "Recall@50", "Recall@100", "Recall@1000", "NDCG@20"];
const CUTS = [10, 20, 50, 100, 1000];
const HIT_COLORS = ["#287b69", "#5f9e7f", "#94bfa5", "#c9a24a", "#b76d41", "#b9c6bf"];

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "—").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = (value) => value == null || !Number.isFinite(Number(value)) ? "—" : Number(value).toLocaleString("zh-CN");
const fixed = (value, digits = 4) => value == null || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(digits);
const pct = (value, digits = 2) => value == null || !Number.isFinite(Number(value)) ? "—" : `${(Number(value) * 100).toFixed(digits)}%`;
const pp = (value, digits = 2) => value == null || !Number.isFinite(Number(value)) ? "—" : `${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(digits)} pp`;
const timeLabel = (value) => value ? new Date(value).toLocaleString("zh-CN", {hour12: false}) : "—";
const modeBase = (mode) => String(mode || "").endsWith("_reranked") ? String(mode).slice(0, -9) : String(mode || "");
const modeColor = (mode) => MODE_COLORS[modeBase(mode)] || C.muted;
const modeLabel = (mode) => {
  const base = modeBase(mode);
  const suffix = String(mode || "").endsWith("_reranked") ? " · 重排" : "";
  const label = ({
    a: "A · 随机末级", b: "B · 全局点击", c: "C · 查询词分支", d: "D · FORGE Random-5",
    presft_control: "Pre-SFT 对照", presft: "Pre-SFT", single: "单正例 SFT", equal: "等权多正例",
    weighted: "加权多正例", b_weighted: "B · 加权多正例", c_weighted: "C · 加权多正例",
    vrm_frozen: "VRM 冻结重排", vrm_control: "VRM 纯 SFT 对照",
    vrm_joint: "VRM 联合训练", bm25: "BM25 基线", bge: "BGE 基线", rrf: "RRF 融合"
  }[base] ?? base);
  return label + suffix;
};
const runSeed = (run) => run.seed == null ? "" : ` · seed ${run.seed}`;
const runShort = (run) => `${modeLabel(run.mode)}${runSeed(run)}`;
function shadeColor(hex, amount) {
  const value = String(hex || "#809389").replace("#", "");
  if (value.length !== 6) return hex;
  const channel = (offset) => {
    const part = parseInt(value.slice(offset, offset + 2), 16);
    const target = amount >= 0 ? 255 : 0;
    return Math.round(part + (target - part) * Math.abs(amount)).toString(16).padStart(2, "0");
  };
  return `#${channel(0)}${channel(2)}${channel(4)}`;
}
function colorForRun(run) {
  const base = modeColor(run.mode);
  if (run.seed == null || [42, 43, 44].includes(run.seed) === false) return base;
  return run.seed === 42 ? base : shadeColor(base, run.seed === 43 ? 0.22 : -0.18);
}
const runFull = (run) => `${run.group_label} · ${runShort(run)}`;

function legend(id, items) {
  const host = typeof id === "string" ? $(id) : id;
  if (!host) return;
  host.innerHTML = items.map((item) => `<span class="legend-item"><span class="swatch ${item.dot ? "dot" : ""}" style="--swatch:${item.color}"></span>${esc(item.name)}</span>`).join("");
}
function card(label, value, sub) {
  return `<div class="card"><div class="label">${esc(label)}</div><strong>${esc(value)}</strong><div class="sub">${esc(sub)}</div></div>`;
}
function kv(id, rows) {
  const host = typeof id === "string" ? $(id) : id;
  host.innerHTML = `<table class="kv"><tbody>${rows.map(([key, value]) => `<tr><td>${esc(key)}</td><td>${value}</td></tr>`).join("")}</tbody></table>`;
}
function table(headers, rows, rowClass = () => "", rowAttrs = () => "") {
  return `<table class="data-table"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map((row, index) => `<tr class="${rowClass(index)}" ${rowAttrs(index)}>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csv(name, headers, rows) {
  const quote = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  download(name, "\ufeff" + [headers, ...rows].map((row) => row.map(quote).join(",")).join("\r\n"), "text/csv;charset=utf-8");
}
async function fetchJSON(path) {
  const response = await fetch(path, {cache: "no-store"});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `读取失败 (${response.status})`);
  return payload;
}
async function rebuildSnapshot() {
  const response = await fetch("/api/rebuild", {method: "POST", cache: "no-store"});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `重建失败 (${response.status})`);
  return payload;
}
function sample(points, max = 2200) {
  if (points.length <= max) return points;
  const step = points.length / max;
  const result = [];
  for (let i = 0; i < max; i += 1) result.push(points[Math.floor(i * step)]);
  if (result[result.length - 1] !== points[points.length - 1]) result.push(points[points.length - 1]);
  return result;
}
function movingAverage(points, window) {
  if (!window || window <= 1) return points;
  const result = [];
  let sum = 0;
  const queue = [];
  for (const point of points) {
    queue.push(point); sum += point.y;
    if (queue.length > window) sum -= queue.shift().y;
    result.push({x: point.x, y: sum / queue.length});
  }
  return result;
}
function formatValue(value, digits = 4) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

/* A dependency-free responsive line chart. */
function paintLine(id, series, opts = {}) {
  const host = typeof id === "string" ? $(id) : id;
  const all = series.flatMap((s) => s.points).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!all.length) {
    host.innerHTML = `<div class="empty-plot">${esc(opts.empty || "暂无已保存的曲线记录")}</div>`;
    return;
  }
  const W = Math.max(host.clientWidth || 760, 320);
  const H = opts.height || 300;
  const m = {l: opts.left || 54, r: 20, t: 28, b: 42};
  const width = W - m.l - m.r, height = H - m.t - m.b;
  const maxX = opts.xMax ?? Math.max(...all.map((p) => p.x), 1);
  const minX = opts.xMin ?? 0;
  const minY = opts.yMin ?? 0;
  const rawMaxY = Math.max(...all.map((p) => p.y), minY + 1e-9);
  const maxY = opts.yMax ?? rawMaxY * 1.05;
  const x = opts.logX
    ? (v) => m.l + (Math.log10(Math.max(v, minX)) - Math.log10(Math.max(minX, 1e-9))) /
        ((Math.log10(Math.max(maxX, minX + 1e-9)) - Math.log10(Math.max(minX, 1e-9))) || 1) * width
    : (v) => m.l + (v / (maxX || 1)) * width;
  const y = (v) => m.t + (1 - (v - minY) / ((maxY - minY) || 1)) * height;
  const yFormat = opts.yFormat || ((v) => Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(maxY <= 1.2 ? 2 : 2));
  const xFormat = opts.xFormat || ((v) => num(Math.round(v)));
  const ticks = W < 560 ? 2 : 4;
  const xs = opts.xTicks || Array.from({length: ticks + 1}, (_, i) => maxX * i / ticks);
  const gridLines = 4;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.label || "曲线图")}" tabindex="0">`;
  for (let i = 0; i <= gridLines; i += 1) {
    const value = minY + (maxY - minY) * i / gridLines;
    svg += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(value)}" y2="${y(value)}"/>` +
      `<text x="${m.l - 9}" y="${y(value) + 4}" text-anchor="end">${esc(yFormat(value))}</text>`;
  }
  svg += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${y(minY)}" y2="${y(minY)}"/>`;
  xs.forEach((value, index) => {
    const anchor = index === 0 ? "start" : index === xs.length - 1 ? "end" : "middle";
    svg += `<text x="${x(value)}" y="${H - 19}" text-anchor="${anchor}">${esc(xFormat(value))}</text>`;
  });
  if (opts.best != null && opts.best <= maxX) {
    const gx = x(opts.best);
    svg += `<line class="best-guide" x1="${gx}" x2="${gx}" y1="${m.t}" y2="${H - m.b}"/>` +
      `<text class="best-label" x="${Math.min(gx + 7, W - 160)}" y="17">${esc(opts.bestLabel || `最佳 · ${opts.best}`)}</text>`;
  }
  if (opts.selectedX != null && Number.isFinite(opts.selectedX)) {
    const sx = x(opts.selectedX);
    svg += `<line class="selection-guide" x1="${sx}" x2="${sx}" y1="${m.t}" y2="${H - m.b}"/>`;
  }
  series.forEach((s) => {
    if (!s.points.length) return;
    const path = s.points.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(2)},${y(p.y).toFixed(2)}`).join("");
    svg += `<path class="series-line" d="${path}" stroke="${s.color}" stroke-width="${s.lineWidth || 2.3}" stroke-opacity="${s.opacity ?? 1}" ${s.dashed ? `stroke-dasharray="${s.dashed}"` : ""}/>`;
    if (s.dots) {
      const points = s.points.length > 240 ? s.points.filter((_, i) => i % Math.ceil(s.points.length / 240) === 0) : s.points;
      svg += points.map((p) => `<circle cx="${x(p.x).toFixed(2)}" cy="${y(p.y).toFixed(2)}" r="3.1" fill="${s.color}" stroke="#fff" stroke-width="1"/>`).join("");
    }
  });
  svg += "</svg><div class=\"plot-tooltip\" hidden></div>";
  host.innerHTML = svg;
  const element = host.querySelector("svg");
  const tooltip = host.querySelector(".plot-tooltip");
  const unique = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  function show(step, clientX, clientY) {
    let content = `${opts.xTitle || "Step"} ${xFormat(step)}`;
    series.forEach((s) => {
      const point = s.points.find((p) => p.x === step);
      if (point) content += `\n${s.name}  ${(opts.valueFormat || ((v) => formatValue(v)))(point.y)}`;
    });
    tooltip.textContent = content;
    tooltip.hidden = false;
    const rect = host.getBoundingClientRect();
    tooltip.style.left = `${Math.min(Math.max(clientX - rect.left + 12, 4), Math.max(rect.width - 235, 4))}px`;
    tooltip.style.top = `${Math.max(clientY - rect.top - 8, 75)}px`;
  }
  function nearest(event, choices = unique) {
    const rect = element.getBoundingClientRect();
    const fraction = ((event.clientX - rect.left) * W / rect.width - m.l) / width;
    const target = opts.logX
      ? Math.pow(10, Math.log10(Math.max(minX, 1e-9)) + fraction *
          (Math.log10(Math.max(maxX, minX + 1e-9)) - Math.log10(Math.max(minX, 1e-9))))
      : fraction * maxX;
    return choices.reduce((best, v) => Math.abs(v - target) < Math.abs(best - target) ? v : best, choices[0]);
  }
  element.addEventListener("pointermove", (event) => show(nearest(event), event.clientX, event.clientY));
  element.addEventListener("pointerleave", () => { tooltip.hidden = true; });
  element.addEventListener("blur", () => { tooltip.hidden = true; });
  element.addEventListener("focus", () => {
    const rect = element.getBoundingClientRect();
    show(opts.selectedX ?? unique[0], rect.left + rect.width / 2, rect.top + 90);
  });
  if (opts.onSelect) {
    element.addEventListener("click", (event) => opts.onSelect(nearest(event)));
    element.addEventListener("keydown", (event) => {
      if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
        event.preventDefault();
        const current = opts.selectedX ?? unique[0];
        const index = unique.findIndex((v) => v >= current);
        const next = unique[Math.max(0, Math.min(unique.length - 1, (index < 0 ? unique.length - 1 : index) + (event.key === "ArrowRight" ? 1 : -1)))];
        opts.onSelect(next);
      }
    });
  }
}

/* Horizontal bars; good for comparing runs. */
function paintBars(id, items, opts = {}) {
  const host = typeof id === "string" ? $(id) : id;
  if (!items.length) {
    host.innerHTML = `<div class="empty-plot">${esc(opts.empty || "暂无可比较的记录")}</div>`;
    return;
  }
  const max = opts.max ?? Math.max(...items.map((item) => Math.abs(item.value) || 0), 1e-9);
  const format = opts.valueFormat || ((v) => pct(v));
  const rows = items.map((item) => {
    const numeric = Number.isFinite(Number(item.value)) ? Number(item.value) : 0;
    const width = Math.max(0, Math.min(100, Math.abs(numeric) / max * 100));
    return `<div class="hbar ${item.id != null && item.id === opts.selected ? "selected" : ""}"` +
      ` data-id="${esc(item.id ?? "")}" tabindex="0" role="button" aria-label="${esc(item.label)} ${esc(format(item.value))}">` +
      `<span class="name" title="${esc(item.label)}">${esc(item.label)}</span>` +
      `<span class="track" aria-hidden="true"><span class="fill" style="width:${width.toFixed(2)}%;--bar:${item.color || C.green}"></span></span>` +
      `<span class="value">${esc(format(item.value))}</span></div>`;
  }).join("");
  host.innerHTML = `<div class="hbar-list">${rows}</div>` +
    `<p class="footnote">${esc(opts.note || `横条长度按当前指标；最大值为 ${format(max)}。`)}</p>`;
  if (opts.onSelect) {
    host.querySelectorAll(".hbar").forEach((row) => {
      const choose = () => opts.onSelect(row.dataset.id);
      row.addEventListener("click", choose);
      row.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(); }
      });
    });
  }
}

/* Vertical columns for histograms. */
function paintColumns(id, items, opts = {}) {
  const host = typeof id === "string" ? $(id) : id;
  if (!items.length) {
    host.innerHTML = `<div class="empty-plot">${esc(opts.empty || "暂无分布记录")}</div>`;
    return;
  }
  const W = Math.max(host.clientWidth || 640, 300);
  const H = opts.height || 260;
  const m = {l: 46, r: 16, t: 24, b: 54};
  const width = W - m.l - m.r, height = H - m.t - m.b;
  const max = opts.max ?? Math.max(...items.map((item) => item.value), 1e-9);
  const slot = width / items.length;
  const barWidth = Math.min(56, slot * 0.7);
  const y = (value) => m.t + (1 - value / (max || 1)) * height;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.label || "分布图")}">`;
  for (let i = 0; i <= 4; i += 1) {
    const value = max * i / 4;
    svg += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(value)}" y2="${y(value)}"/>` +
      `<text x="${m.l - 8}" y="${y(value) + 4}" text-anchor="end">${esc(opts.yFormat ? opts.yFormat(value) : num(Math.round(value)))}</text>`;
  }
  items.forEach((item, index) => {
    const cx = m.l + slot * (index + 0.5);
    const heightValue = Math.max(0, height - (y(item.value) - m.t));
    svg += `<rect x="${cx - barWidth / 2}" y="${y(item.value)}" width="${barWidth}" height="${heightValue}" rx="4" fill="${item.color || C.green}"/>` +
      `<text x="${cx}" y="${H - 31}" text-anchor="middle">${esc(item.label)}</text>` +
      `<text x="${cx}" y="${y(item.value) - 6}" text-anchor="middle">${esc(item.short ?? num(item.value))}</text>`;
  });
  svg += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}"/></svg>`;
  host.innerHTML = svg;
}

function renderStack(host, segments, format = (v) => num(v)) {
  host.innerHTML = `<div class="stack">${segments.map((segment) =>
    `<span class="stack-seg" style="width:${(segment.value / Math.max(specTotal(segments), 1) * 100).toFixed(3)}%;background:${segment.color}" title="${esc(segment.label)} ${esc(format(segment.value))}">${segment.value ? esc(format(segment.value)) : ""}</span>`
  ).join("")}</div>`;
}
function specTotal(segments) { return segments.reduce((sum, segment) => sum + segment.value, 0); }

function setTab(tab, {updateHash = true} = {}) {
  document.querySelectorAll("[data-tab]").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.tab === tab));
  });
  document.querySelectorAll("[data-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.panel !== tab;
  });
  if (updateHash) {
    const url = new URL(window.location.href);
    url.hash = `tab=${tab}`;
    history.replaceState(null, "", url);
  }
}
function initTabs(defaultTab = "overview") {
  const buttons = [...document.querySelectorAll("[data-tab]")];
  if (!buttons.length) return defaultTab;
  buttons.forEach((button) => button.addEventListener("click", () => setTab(button.dataset.tab)));
  const hash = new URLSearchParams(window.location.hash.replace(/^#/, "")).get("tab");
  const initial = buttons.some((button) => button.dataset.tab === hash) ? hash : defaultTab;
  setTab(initial, {updateHash: false});
  return initial;
}
function reportRun(report, key) {
  return report && report.runs ? report.runs[key] : null;
}
function metricOf(entry, key) {
  return entry && entry.metrics ? entry.metrics[key] : null;
}
function bestRun(report, key = "HR@1000") {
  if (!report) return null;
  let best = null;
  for (const [runKey, entry] of Object.entries(report.runs)) {
    const value = metricOf(entry, key);
    if (!best || (value ?? -Infinity) > (best.value ?? -Infinity)) best = {runKey, entry, value};
  }
  return best;
}
