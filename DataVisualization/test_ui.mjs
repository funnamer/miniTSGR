// Dependency-free DOM smoke test for the three platform scripts.
// It verifies data binding and rendering paths, not browser layout.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import {fileURLToPath} from "node:url";
const root = path.dirname(fileURLToPath(import.meta.url));
const snapshot = JSON.parse(fs.readFileSync(path.join(root, "data/snapshot.json"), "utf8"));
const summary = JSON.parse(fs.readFileSync(path.join(root, "data/summary.json"), "utf8"));

class Element {
  constructor(id) {
    this.id = id; this.clientWidth = 900; this.hidden = false; this._html = ""; this.textContent = "";
    this.value = ""; this.className = ""; this.style = {}; this.dataset = {}; this.attributes = {}; this.events = {}; this.checked = false;
  }
  set innerHTML(value) { this._html = String(value); }
  get innerHTML() { return this._html; }
  addEventListener(name, fn) { (this.events[name] ||= []).push(fn); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name]; }
  querySelector(selector) { return new Element(`${this.id}:${selector}`); }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return {width: this.clientWidth, height: 300, left: 0, top: 0}; }
  closest() { return null; }
  click() { (this.events.click || []).forEach((fn) => fn({})); }
}

function makeDocument({tabs = [], panels = [], splits = []} = {}) {
  const elements = new Map();
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  };
  const selectors = {
    "[data-tab]": tabs, "[data-panel]": panels, "[data-split]": splits
  };
  return {
    get,
    document: {
      getElementById: get,
      createElement: (tag) => new Element(tag),
      querySelectorAll: (selector) => selectors[selector] || [],
      querySelector: (selector) => new Element(selector)
    }
  };
}

function contextFor(files, document, locationHref, fetchImpl) {
  const context = {
    console, Blob, URL, URLSearchParams, setTimeout, clearTimeout, Date, Map, Set, Math, Number, String, JSON, Infinity,
    document,
    window: {addEventListener() {}, location: {href: locationHref, hash: ""}},
    location: {href: locationHref, hash: ""},
    history: {replaceState() {}},
    fetch: fetchImpl,
    structuredClone
  };
  context.globalThis = context;
  vm.createContext(context);
  for (const file of files) vm.runInContext(fs.readFileSync(path.join(root, file), "utf8"), context, {filename: file});
  return context;
}

function tabs() {
  return ["overview", "config", "runs"].map((name) => { const el = new Element(name); el.dataset.tab = name; return el; });
}
function panels() {
  return ["overview", "config", "runs"].map((name) => { const el = new Element(name); el.dataset.panel = name; return el; });
}

// ---- Landing ----
{
  const dom = makeDocument();
  const ctx = contextFor(["common.js", "landing.js"], dom.document, "http://127.0.0.1:18769/", async () => ({ok: true, json: async () => summary}));
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.match(dom.get("hero-number").textContent, /%/);
  assert.match(dom.get("hero-caption").textContent, /测试|批次|BGE|加权/);
  assert.match(dom.get("snapshot-cards").innerHTML, /验证报告/);
}

// ---- Training ----
{
  const tabsEls = tabs(), panelsEls = panels();
  const dom = makeDocument({tabs: tabsEls, panels: panelsEls});
  const ctx = contextFor(["common.js", "training/app.js"], dom.document, "http://127.0.0.1:18769/training/", async () => ({ok: true, json: async () => structuredClone(snapshot)}));
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.ok(ctx.testAPI.state.data);
  assert.equal(ctx.testAPI.state.run.is_live, true);
  assert.match(dom.get("live-training").innerHTML, /进行中的训练/);
  assert.match(dom.get("headline-cards").innerHTML, /训练进度/);
  ctx.testAPI.chooseRun("lite/c-42");
  assert.equal(ctx.testAPI.state.run.id, "lite/c-42");
  assert.match(dom.get("headline-cards").innerHTML, /最低训练 loss/);
  assert.match(dom.get("loss-chart").innerHTML, /series-line/);
  assert.match(dom.get("loss-chart").innerHTML, /最低 loss · 1,204/);
  assert.equal((dom.get("loss-chart").innerHTML.match(/series-line/g) || []).length, 1);
  assert.match(dom.get("validation-points").innerHTML, /Step/);
  assert.match(dom.get("latest-evaluation").innerHTML, /独立测试/);
  assert.match(dom.get("runs-table").innerHTML, /A · 随机末级/);
  assert.ok(!dom.get("loss-chart").innerHTML.includes("NaN"));

  dom.get("smoothing").value = "20";
  dom.get("overlay-picker").value = "same_mode";
  ctx.testAPI.renderLoss();
  assert.ok((dom.get("loss-chart").innerHTML.match(/series-line/g) || []).length >= 3);
  assert.ok(!dom.get("loss-chart").innerHTML.includes("NaN"));

  ctx.testAPI.chooseRun("lite_smoothed_terms_seed42/c-42");
  assert.match(dom.get("run-subtitle").textContent, /平滑词项/);
  assert.match(dom.get("validation-points").innerHTML, /验证 loss/);
  ctx.testAPI.setTab("config");
  assert.match(dom.get("training-config").innerHTML, /microbatch/);
  assert.match(dom.get("mode-description").textContent, /查询词/);
  ctx.testAPI.renderRunsTable();
  assert.match(dom.get("runs-table").innerHTML, /平滑词项/);
}

// ---- Test ----
{
  const tabsEls = ["overview", "distribution", "cases", "coverage"].map((name) => { const el = new Element(name); el.dataset.tab = name; return el; });
  const panelsEls = ["overview", "distribution", "cases", "coverage"].map((name) => { const el = new Element(name); el.dataset.panel = name; return el; });
  const splitEls = ["test", "validation"].map((name) => { const el = new Element(name); el.dataset.split = name; return el; });
  const dom = makeDocument({tabs: tabsEls, panels: panelsEls, splits: splitEls});
  const ctx = contextFor(["common.js", "test/app.js"], dom.document, "http://127.0.0.1:18769/test/", async () => ({ok: true, json: async () => structuredClone(snapshot)}));
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.equal(ctx.testAPI.state.reportId, "lite/test/4c124f0506e4");
  assert.equal(ctx.testAPI.state.runKey, "weighted-42");
  assert.match(dom.get("headline-cards").innerHTML, /HR@1000/);
  assert.match(dom.get("comparison-bars").innerHTML, /hbar/);
  assert.match(dom.get("metrics-table").innerHTML, /Recall@1000/);
  assert.match(dom.get("paired-table").innerHTML, /pp/);
  assert.match(dom.get("hit-stack").innerHTML, /stack/);
  assert.match(dom.get("hit-legend").innerHTML, /未命中/);
  assert.match(dom.get("recall-bins").innerHTML, /hbar/);
  assert.match(dom.get("case-miss").innerHTML, /Case 浏览打开/);
  assert.match(dom.get("coverage-cards").innerHTML, /正例 pair/);
  assert.ok(!dom.get("comparison-bars").innerHTML.includes("NaN"));
  assert.ok(!dom.get("cut-chart").innerHTML.includes("NaN"));

  ctx.testAPI.chooseRun("bge");
  assert.match(dom.get("headline-cards").innerHTML, /57\.35%/);
  ctx.testAPI.chooseSplit("validation");
  assert.equal(ctx.testAPI.state.split, "validation");
  assert.match(dom.get("report-subtitle").textContent, /验证集/);
  assert.match(dom.get("headline-cards").innerHTML, /HR@1000/);
  dom.get("metric-picker").value = "NDCG@20";
  ctx.testAPI.state.metric = "NDCG@20";
  ctx.testAPI.renderOverview();
  assert.match(dom.get("metric-badge").textContent, /NDCG@20/);
}

console.log("test_ui: ok");
