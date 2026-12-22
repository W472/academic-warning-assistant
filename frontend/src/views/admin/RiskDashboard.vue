<template>
  <div>
    <PageHeader />
    <main class="page">
      <div v-if="error" class="error-box">{{ error }}</div>
      <div v-if="loading" class="loading">大盘加载中...</div>

      <template v-if="dash">
        <section class="cards">
          <div class="card">
            <div class="label">全院学生</div>
            <div class="value">{{ dash.total_students }}</div>
          </div>
          <div class="card">
            <div class="label">风险学生（高+中）</div>
            <div class="value warn">{{ dash.risk_count }}</div>
          </div>
          <div class="card">
            <div class="label">高风险</div>
            <div class="value warn">{{ dash.high_risk_count }}</div>
          </div>
          <div class="card">
            <div class="label">风险占比</div>
            <div class="value">{{ (dash.risk_ratio * 100).toFixed(1) }}%</div>
          </div>
        </section>

        <section class="mode-row">
          <span class="mode">KT 模型：{{ dash.model_mode.kt === "onnx" ? "ONNX 真实模型" : "占位模式" }}</span>
          <span class="mode">预警模型：{{ dash.model_mode.warning === "lightgbm" ? "LightGBM 真实模型" : "占位模式" }}</span>
          <span class="mode">判定阈值：{{ dash.threshold.toFixed(2) }}</span>
          <span class="mode">生成时间：{{ dash.generated_at }}</span>
        </section>

        <section class="grid">
          <div class="panel">
            <h3>风险等级分布</h3>
            <EChartsPanel :option="pieOption" height="300px" />
          </div>
          <div class="panel">
            <h3>预警趋势（按时间截面重推理）</h3>
            <EChartsPanel :option="trendOption" height="300px" />
          </div>
        </section>

        <section class="panel">
          <h3>专业对比</h3>
          <EChartsPanel :option="majorOption" height="300px" />
        </section>

        <section class="panel" v-if="report">
          <div class="head-row">
            <h3>班级统计报表</h3>
            <button class="export" @click="exportCsv">导出 CSV</button>
          </div>
          <table class="table">
            <thead>
              <tr>
                <th>班级</th><th>专业</th><th>人数</th><th>高</th><th>中</th><th>低</th>
                <th>风险占比</th><th>平均掌握度</th><th>平均风险概率</th><th>Top 薄弱知识点</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="r in report.rows" :key="r.class_id">
                <td>{{ r.class_id }}</td>
                <td>{{ r.major }}</td>
                <td>{{ r.total }}</td>
                <td class="hi">{{ r.high }}</td>
                <td class="mid">{{ r.medium }}</td>
                <td>{{ r.low }}</td>
                <td>{{ (r.risk_ratio * 100).toFixed(1) }}%</td>
                <td>{{ r.avg_mastery.toFixed(3) }}</td>
                <td>{{ r.avg_risk_proba.toFixed(3) }}</td>
                <td>{{ r.top_weak_kps.map((k) => `${k.knowledge_point}(${k.weak_count})`).join("、") || "-" }}</td>
              </tr>
            </tbody>
          </table>
          <p class="summary-line">
            全院汇总：{{ report.summary.total_students }} 人，高风险 {{ report.summary.high }}，
            中风险 {{ report.summary.medium }}，低风险 {{ report.summary.low }}，
            风险占比 {{ (report.summary.risk_ratio * 100).toFixed(1) }}%
          </p>
        </section>
      </template>
    </main>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from "vue";
import PageHeader from "../../components/PageHeader.vue";
import EChartsPanel from "../../components/EChartsPanel.vue";
import { riskDashboard, statReport } from "../../api";

const dash = ref(null);
const report = ref(null);
const loading = ref(true);
const error = ref("");

const pieOption = computed(() => {
  const d = dash.value?.level_distribution || {};
  return {
    tooltip: { trigger: "item" },
    legend: { bottom: 0 },
    series: [{
      type: "pie", radius: ["40%", "65%"],
      label: { formatter: "{b}: {c}人 ({d}%)" },
      data: [
        { name: "高风险", value: d.high || 0, itemStyle: { color: "#f56c6c" } },
        { name: "中风险", value: d.medium || 0, itemStyle: { color: "#e6a23c" } },
        { name: "低风险", value: d.low || 0, itemStyle: { color: "#67c23a" } },
      ],
    }],
  };
});

const trendOption = computed(() => {
  const t = dash.value?.trend || [];
  return {
    tooltip: { trigger: "axis" },
    legend: { data: ["高风险", "中风险"] },
    grid: { left: 50, right: 30, top: 40, bottom: 30 },
    xAxis: { type: "category", data: t.map((d) => d.date || d.week) },
    yAxis: { type: "value", minInterval: 1 },
    series: [
      { name: "高风险", type: "line", smooth: true, data: t.map((d) => d.high), itemStyle: { color: "#f56c6c" }, areaStyle: { opacity: 0.1 } },
      { name: "中风险", type: "line", smooth: true, data: t.map((d) => d.medium), itemStyle: { color: "#e6a23c" }, areaStyle: { opacity: 0.1 } },
    ],
  };
});

const majorOption = computed(() => {
  const rows = dash.value?.majority_compare || [];
  return {
    tooltip: { trigger: "axis" },
    legend: { data: ["风险占比", "平均掌握度"] },
    grid: { left: 50, right: 50, top: 40, bottom: 30 },
    xAxis: { type: "category", data: rows.map((r) => `${r.major}(${r.total}人)`) },
    yAxis: [
      { type: "value", max: 1, axisLabel: { formatter: (v) => `${(v * 100).toFixed(0)}%` } },
      { type: "value", max: 1 },
    ],
    series: [
      { name: "风险占比", type: "bar", data: rows.map((r) => +r.risk_ratio.toFixed(3)), itemStyle: { color: "#f56c6c" }, barMaxWidth: 40 },
      { name: "平均掌握度", type: "line", yAxisIndex: 1, data: rows.map((r) => +r.avg_mastery.toFixed(3)), itemStyle: { color: "#2d6cff" } },
    ],
  };
});

function exportCsv() {
  // 报表导出（CSV，可用 Excel 打开；带 BOM 避免中文乱码）
  const rows = report.value?.rows || [];
  const header = "班级,专业,人数,高风险,中风险,低风险,风险占比,平均掌握度,平均风险概率,Top薄弱知识点";
  const lines = rows.map((r) =>
    [r.class_id, r.major, r.total, r.high, r.medium, r.low,
     r.risk_ratio.toFixed(3), r.avg_mastery.toFixed(3), r.avg_risk_proba.toFixed(3),
     `"${r.top_weak_kps.map((k) => `${k.knowledge_point}(${k.weak_count})`).join("、")}"`].join(",")
  );
  const blob = new Blob(["\uFEFF" + [header, ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `学业预警统计报表_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

onMounted(async () => {
  try {
    dash.value = await riskDashboard();
    report.value = await statReport();
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
});
</script>

<style scoped>
.page { max-width: 1100px; margin: 0 auto; padding: 20px; }
.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 12px; }
.card { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; }
.card .label { color: #8492a6; font-size: 13px; }
.card .value { font-size: 26px; font-weight: 700; color: #1f2d3d; margin-top: 6px; }
.card .value.warn { color: #f56c6c; }
.mode-row { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
.mode { background: #fff; border: 1px solid #e8eaf0; color: #8492a6; font-size: 12px; padding: 4px 10px; border-radius: 12px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.panel { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; margin-bottom: 16px; }
.panel h3 { margin: 0 0 10px; font-size: 15px; color: #1f2d3d; }
.head-row { display: flex; justify-content: space-between; align-items: center; }
.export { border: 1px solid #2d6cff; color: #2d6cff; background: #fff; padding: 5px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }
.table { width: 100%; border-collapse: collapse; font-size: 13px; }
.table th, .table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #f0f2f5; }
.table th { color: #8492a6; font-weight: 500; }
.hi { color: #f56c6c; font-weight: 600; }
.mid { color: #e6a23c; font-weight: 600; }
.summary-line { color: #5e6d82; font-size: 13px; margin: 12px 0 0; }
.loading { text-align: center; color: #8492a6; padding: 60px 0; }
.error-box { background: #fef0f0; color: #f56c6c; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; font-size: 14px; }
@media (max-width: 860px) { .cards { grid-template-columns: repeat(2, 1fr); } .grid { grid-template-columns: 1fr; } }
</style>