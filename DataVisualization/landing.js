"use strict";
(async function () {
  try {
    const data = await fetchJSON("/api/summary");
    const counts = data.counts || {};
    $("headline-summary").innerHTML = [
      `<span>训练运行 <b>${num(counts.training_runs)}</b> 个</span>`,
      `<span>评测报告 <b>${num(counts.reports)}</b> 份</span>`,
      `<span>训练点 <b>${num(counts.training_points)}</b> 个</span>`
    ].join("");
    $("built-at").textContent = `快照 ${timeLabel(data.generated_at)}`;
    const latestTraining = data.latest_training;
    $("training-stat").innerHTML = latestTraining
      ? `最新训练：${esc(latestTraining.run_label)}<br>${latestTraining.is_live
          ? `训练中 ${pct(latestTraining.progress)} · ${num(latestTraining.steps)} / ${num(latestTraining.total_steps)} 步 · 最近 loss ${fixed(latestTraining.last_loss, 4)}`
          : `末步 loss ${fixed(latestTraining.last_loss, 4)} · ${num(latestTraining.steps)} 步`}`
      : "还没有训练记录";
    $("test-stat").innerHTML = `推荐批次：${esc(data.reports?.find((report) => report.id === data.recommended?.test)?.label || "—")}<br>${num(data.reports?.find((report) => report.id === data.recommended?.test)?.run_count)} 个运行参与`;
    $("case-stat").textContent = "会话、商品与行为标签来自本地 JSONL 索引；失败 Case 可从测试页直接定位。";
    if (data.best_test) {
      const best = data.best_test;
      $("hero-number").textContent = pct(best.metrics?.["HR@1000"]);
      $("hero-caption").textContent = `${best.run_label} · ${best.report_label}`;
      $("hero-metrics").textContent = `Recall@50 ${pct(best.metrics?.["Recall@50"])} · NDCG@20 ${pct(best.metrics?.["NDCG@20"])} · ${num(best.requests)} 个有正例请求`;
    } else {
      $("hero-caption").textContent = "还没有测试报告";
    }
    $("snapshot-cards").innerHTML = [
      `<div><b>${num(counts.validation_reports)}</b><span>验证报告</span></div>`,
      `<div><b>${num(counts.test_reports)}</b><span>测试报告</span></div>`,
      `<div><b>${num(counts.live_runs)}</b><span>进行中的训练</span></div>`,
      `<div><b>${num(counts.runs)}</b><span>运行（含基线 / 合成记录）</span></div>`,
      `<div><b>${timeLabel(data.generated_at)}</b><span>快照生成时间</span></div>`
    ].join("");
    $("source-definitions").innerHTML = `
      <p>训练 loss 逐 optimizer step 记录；验证点只在日志实际写入时显示，不补零。验证 / 测试指标只读取已保存的 <code>metrics.json</code>；逐请求分布读取同一报告目录的 parquet，不重新跑检索。</p>
      <p>构建命令：<code>python3 DataVisualization/build_snapshot.py</code>（分布部分需要 tsgr 环境里的 pyarrow）。服务启动时若快照缺失会自动尝试构建。</p>
      <p>当前快照项目根目录：<code>${esc(data.project || "—")}</code></p>`;
  } catch (error) {
    $("headline-summary").innerHTML = `<span class="error">读取失败：${esc(error.message)}</span>`;
  }
})();
