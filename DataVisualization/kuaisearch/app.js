"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN");
const format = (value) => number.format(value);
const parts = { stats: "统计窗口", train: "训练集", validation: "验证集", test: "测试集" };
const productPageSize = 12;
const query = byId("query");
const partition = byId("partition");
const behavior = byId("behavior");
const list = byId("case-list");
const detail = byId("case-detail");
let listRequest;
let detailRequest;
let selected;
let listPage = 1;
let searchTimer;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, action, className) {
  const node = element("button", text, className);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function stat(label, value, className) {
  const row = element("div", undefined, className);
  row.append(element("dt", label), element("dd", value));
  return row;
}

function message(container, text) {
  const node = element("p", text, "state");
  node.setAttribute("role", "status");
  container.replaceChildren(node);
}

async function get(path, signal) {
  const response = await fetch(path, { signal });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "读取失败");
  return payload;
}

function markSelection() {
  for (const row of list.children) {
    if (row.tagName === "BUTTON") row.setAttribute("aria-current", Number(row.dataset.id) === selected ? "true" : "false");
  }
}

function renderList(rows) {
  list.replaceChildren(...rows.map((row) => {
    const node = button(undefined, () => openCase(row.session_id, true), "case-button");
    node.dataset.id = row.session_id;
    const metadata = element("span", undefined, "case-meta");
    metadata.append(
      element("span", parts[row.part]),
      element("span", `曝 ${row.exposures} · 点 ${row.clicks} · 购 ${row.purchases}`),
      element("span", `#${row.session_id}`, "ref")
    );
    node.append(element("span", row.query, "case-name"), metadata);
    return node;
  }));
  list.scrollTop = 0;
  markSelection();
}

function updateCaseAddress(id) {
  const url = new URL(window.location.href);
  if (id === undefined) url.searchParams.delete("case");
  else url.searchParams.set("case", id);
  window.history.replaceState(null, "", url);
}

async function loadList(page = 1, preferred, scroll = false) {
  clearTimeout(searchTimer);
  listRequest?.abort();
  const controller = new AbortController();
  listRequest = controller;
  const params = new URLSearchParams({ q: query.value, part: partition.value, behavior: behavior.value, page });
  byId("list-status").textContent = "正在筛选…";
  byId("list-prev").disabled = true;
  byId("list-next").disabled = true;
  try {
    const result = await get(`/api/cases?${params}`, controller.signal);
    if (controller.signal.aborted) return;
    listPage = result.page;
    byId("list-status").textContent = `${format(result.total)} 个会话 · 按会话 ID 排序`;
    byId("list-page").textContent = `${format(result.page)} / ${format(result.last)}`;
    byId("list-prev").disabled = result.page <= 1;
    byId("list-next").disabled = result.page >= result.last;
    renderList(result.rows);

    if (preferred !== undefined) {
      openCase(preferred, scroll);
    } else if (!result.rows.length) {
      detailRequest?.abort();
      selected = undefined;
      updateCaseAddress(undefined);
      message(list, "没有匹配的会话");
      message(detail, "试试其他查询词或调整筛选条件。");
    } else if (!result.rows.some((row) => row.session_id === selected)) {
      openCase(result.rows[0].session_id);
    }
  } catch (error) {
    if (controller.signal.aborted) return;
    byId("list-status").textContent = `列表读取失败 · ${error.message}`;
    byId("list-page").textContent = "—";
    list.replaceChildren();
  }
}

async function openCase(id, scroll = false) {
  detailRequest?.abort();
  const controller = new AbortController();
  detailRequest = controller;
  selected = id;
  markSelection();
  updateCaseAddress(id);
  message(detail, "正在读取会话与商品…");
  if (scroll && window.matchMedia("(max-width: 825px)").matches) {
    detail.scrollIntoView({ block: "start" });
  }
  try {
    const result = await get(`/api/case/${id}`, controller.signal);
    if (!controller.signal.aborted) renderDetail(result);
  } catch (error) {
    if (!controller.signal.aborted) message(detail, `会话读取失败 · ${error.message}`);
  }
}

function productRows(product) {
  const row = document.createElement("tr");
  const cell = document.createElement("td");
  const item = product.item;
  cell.append(element("span", item?.item_title || "目录中无商品标题", "product-name"));
  const identifiers = [`#${product.id}`, item?.brand_name, item?.seller_name].filter(Boolean).join(" · ");
  cell.append(element("span", identifiers, "secondary"));
  const category = [1, 2, 3].map((level) => item?.[`category_level${level}_name`]).filter(Boolean).join(" / ");
  const labels = element("div", undefined, "labels");
  if (product.exposed) labels.append(element("span", "曝光", "label"));
  if (product.clicked) labels.append(element("span", "点击", "label clicked"));
  if (product.purchased) labels.append(element("span", "购买", "label purchased"));
  const labelCell = document.createElement("td");
  labelCell.append(labels);
  const actionCell = element("td", undefined, "item-json");
  row.append(cell, element("td", category || "—"), labelCell, actionCell);
  if (!item) {
    actionCell.textContent = "—";
    return [row];
  }

  const rawRow = element("tr", undefined, "item-json-row");
  const rawCell = document.createElement("td");
  const raw = document.createElement("pre");
  rawCell.colSpan = 4;
  rawCell.append(raw);
  rawRow.append(rawCell);
  rawRow.hidden = true;
  rawRow.id = `item-json-${product.id}`;
  const toggle = button("JSON", () => {
    rawRow.hidden = !rawRow.hidden;
    toggle.setAttribute("aria-expanded", String(!rawRow.hidden));
    if (!rawRow.hidden) raw.textContent = JSON.stringify(item, null, 2);
  });
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-controls", rawRow.id);
  toggle.setAttribute("aria-label", `商品 ${product.id} 的原始 JSON`);
  actionCell.append(toggle);
  return [row, rawRow];
}

function renderProducts(section, products) {
  const filterOptions = [
    ["positive", "正例", (item) => item.clicked || item.purchased],
    ["clicked", "点击", (item) => item.clicked],
    ["purchased", "购买", (item) => item.purchased],
    ["exposed", "全部曝光", (item) => item.exposed],
    ["exposure-only", "仅曝光", (item) => item.exposed && !item.clicked && !item.purchased],
  ].map(([key, label, test]) => ({ key, label, rows: products.filter(test) }));
  let selectedFilter = filterOptions.find((option) => option.rows.length) || filterOptions[0];
  let page = 1;
  const table = section.querySelector("table");
  const body = table.tBodies[0];
  const empty = section.querySelector(".empty-items");
  const pager = section.querySelector(".item-pager");
  const prev = pager.querySelector(".prev");
  const next = pager.querySelector(".next");
  const controls = filterOptions.map((option) => button(`${option.label} ${format(option.rows.length)}`, () => {
    selectedFilter = option;
    page = 1;
    draw();
  }));
  section.querySelector(".item-filters").append(...controls);

  function draw() {
    const rows = selectedFilter.rows;
    const last = Math.max(1, Math.ceil(rows.length / productPageSize));
    controls.forEach((node, index) => node.setAttribute("aria-pressed", String(filterOptions[index] === selectedFilter)));
    table.hidden = rows.length === 0;
    empty.hidden = rows.length !== 0;
    pager.hidden = last <= 1;
    const offset = (page - 1) * productPageSize;
    body.replaceChildren(...rows.slice(offset, offset + productPageSize).flatMap(productRows));
    pager.querySelector("span").textContent = `${page} / ${last}`;
    prev.disabled = page <= 1;
    next.disabled = page >= last;
  }

  prev.addEventListener("click", () => { page -= 1; draw(); });
  next.addEventListener("click", () => { page += 1; draw(); });
  draw();
}

function renderDetail(data) {
  const row = data.raw;
  detail.innerHTML = `
    <header class="detail-head">
      <div class="detail-title"><h2></h2><span class="split"></span></div>
      <dl class="metadata"></dl>
      <dl class="counts"></dl>
    </header>
    <details class="raw-panel">
      <summary>查看会话原始 JSON</summary>
      <div class="json-controls"><span>recall_lite/train.jsonl</span></div>
      <pre tabindex="0"></pre>
    </details>
    <section class="items">
      <header class="items-head">
        <h3>关联商品</h3>
        <div class="item-filters" role="group" aria-label="按商品行为筛选"></div>
      </header>
      <p class="state empty-items" hidden>当前行为没有对应商品。</p>
      <div class="table-scroll">
        <table aria-label="关联商品">
          <thead><tr><th scope="col">商品</th><th scope="col">类目</th><th scope="col">行为</th><th scope="col">原始记录</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
      <div class="pager item-pager" hidden>
        <button type="button" class="prev">上一页商品</button><span></span><button type="button" class="next">下一页商品</button>
      </div>
    </section>`;
  detail.querySelector("h2").textContent = row.query;
  detail.querySelector(".split").textContent = parts[data.part];
  detail.querySelector(".metadata").append(
    stat("会话 ID", row.session_id),
    stat("用户 ID", row.user_id),
    stat("时间索引", row.time_index),
    stat("原始 split", row.split)
  );
  const products = data.products;
  detail.querySelector(".counts").append(
    stat("曝光", format(products.filter((item) => item.exposed).length)),
    stat("点击", format(products.filter((item) => item.clicked).length), "clicked"),
    stat("购买", format(products.filter((item) => item.purchased).length), "purchased"),
    stat("召回正例", format(products.filter((item) => item.clicked || item.purchased).length))
  );
  const raw = JSON.stringify(row, null, 2);
  detail.querySelector(".raw-panel pre").textContent = raw;
  const copy = button("复制 JSON", async () => {
    try {
      await navigator.clipboard.writeText(raw);
      copy.textContent = "已复制";
    } catch {
      copy.textContent = "请手动选择复制";
    }
  });
  detail.querySelector(".json-controls").append(copy);
  renderProducts(detail.querySelector(".items"), products);
}

async function showSummary() {
  try {
    const data = await get("/api/cases/summary");
    byId("dataset-line").textContent = `快手电商搜索 · ${format(data.requests)} 个会话 · ${format(data.items)} 件商品`;
    const bytes = Object.values(data.source_bytes).reduce((total, size) => total + size, 0);
    byId("dataset-stats").append(
      stat("用户", format(data.users)),
      stat("原始 JSONL", `${(bytes / 1e9).toFixed(2)} GB`)
    );
    for (const [key, label] of Object.entries(parts)) {
      const entry = data.parts[key];
      if (!entry) continue;
      const row = document.createElement("tr");
      const heading = element("th", label);
      heading.scope = "row";
      row.append(heading, element("td", format(entry.requests)), element("td", format(entry.positive)));
      byId("partitions").append(row);
    }
    const examples = byId("examples");
    examples.append(element("span", "示例"));
    for (const [key, label] of Object.entries({purchase: "有购买", click: "有点击", exposure: "仅曝光"})) {
      if (data.examples[key] === undefined) continue;
      examples.append(button(label, () => {
        query.value = data.examples[key];
        partition.value = "all";
        behavior.value = "all";
        loadList(1, data.examples[key], true);
      }));
    }
  } catch (error) {
    byId("dataset-line").textContent = `数据概览读取失败 · ${error.message}`;
  }
}

byId("filters").addEventListener("submit", (event) => {
  event.preventDefault();
  loadList();
});
query.addEventListener("input", (event) => {
  if (event.isComposing) return;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadList(), 180);
});
partition.addEventListener("change", () => loadList());
behavior.addEventListener("change", () => loadList());
byId("list-prev").addEventListener("click", () => loadList(listPage - 1));
byId("list-next").addEventListener("click", () => loadList(listPage + 1));

const direct = new URLSearchParams(window.location.search).get("case");
if (direct !== null && /^\d+$/.test(direct) && Number.isSafeInteger(Number(direct))) {
  query.value = direct;
  loadList(1, Number(direct));
} else {
  loadList();
}
showSummary();
