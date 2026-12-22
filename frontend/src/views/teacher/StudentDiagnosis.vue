<template>
  <div>
    <PageHeader />
    <main class="page">
      <div class="back-row">
        <router-link to="/teacher" class="back">← 返回班级学情</router-link>
        <span class="sid">学号：{{ sid }}</span>
      </div>
      <div v-if="error" class="error-box">{{ error }}</div>
      <div v-if="loading" class="loading">诊断加载中...</div>

      <template v-if="diag">
        <section class="cards">
          <div class="card">
            <div class="label">学生</div>
            <div class="value small">{{ diag.name }}（{{ diag.class_id }} · {{ diag.major }}）</div>
          </div>
          <div class="card">
            <div class="label">预警等级</div>
            <div class="value"><span class="tag big" :class="diag.risk_level">{{ levelLabel(diag.risk_level) }}</span></div>
          </div>
          <div class="card">
            <div class="label">风险概率（校准后）</div>
            <div class="value" :class="{ warn: diag.risk_proba >= diag.risk_threshold }">
              {{ (diag.risk_proba * 100).toFixed(1) }}%
            </div>
          </div>
          <div class="card">
            <div class="label">判定阈值 / 薄弱知识点</div>
            <div class="value small">{{ diag.risk_threshold.toFixed(2) }} / {{ diag.weak_kps.length }} 个</div>
          </div>
        </section>

        <section class="grid">
          <div class="panel">
            <h3>知识点掌握度（含置信度）</h3>
            <EChartsPanel :option="masteryOption" height="320px" />
          </div>
          <div class="panel">
            <h3>
              SHAP 风险因素排序
              <span class="src">{{ diag.shap_source === "tree_shap" ? "TreeSHAP 真实归因" : "占位归因（模型缺失）" }}</span>
            </h3>
            <EChartsPanel :option="shapOption" height="320px" />
          </div>
        </section>

        <section class="panel" v-if="itv">
          <h3>干预建议</h3>
          <p class="summary">{{ itv.summary }}</p>
          <ol class="suggestions">
            <li v-for="s in itv.suggestions" :key="s.priority">
              <b>{{ s.feature_label }}</b>
              <span v-if="s.shap_value" class="sv">SHAP {{ s.shap_value > 0 ? "+" : "" }}{{ s.shap_value.toFixed(3) }}</span>
              <p>{{ s.suggestion }}</p>
            </li>
          </ol>
        </section>

        <section class="panel">
          <h3>特征明细</h3>
          <table class="table">
            <thead><tr><th>特征</th><th>取值</th><th>SHAP 贡献</th><th>方向</th></tr></thead>
            <tbody>
              <tr v-for="s in diag.shap" :key="s.feature">
                <td>{{ diag.feature_labels[s.feature] || s.feature }}</td>
                <td>{{ formatFeature(s.feature, diag.features[s.feature]) }}</td>
                <td>{{ s.shap_value > 0 ? "+" : "" }}{{ s.shap_value.toFixed(4) }}</td>
                <td>
                  <span class="tag" :class="s.direction === 'increase_risk' ? 'high' : 'low'">
                    {{ s.direction === "increase_risk" ? "抬升风险" : "降低风险" }}
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
        </section>
      </template>
    </main>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from "vue";
import { useRoute } from "vue-router";
import PageHeader from "../../components/PageHeader.vue";
import EChartsPanel from "../../components/EChartsPanel.vue";
import { studentDiagnosis, intervention } from "../../api";

const route = useRoute();
const sid = route.params.id;
const diag = ref(null);
const itv = ref(null);
const loading = ref(true);
const error = ref("");

const levelLabels = { high: "高风险", medium: "中风险", low: "低风险" };
const levelLabel = (l) => levelLabels[l] || l;

function formatFeature(name, v) {
  if (v === undefined || v === null) return "-";
  if (["mastery_mean", "mastery_min", "recent_acc", "accuracy_overall"].includes(name)) {
    return v.toFixed(3);
  }
  if (["avg_duration", "interval_avg"].includes(name)) return `${v.toFixed(1)}s`;
  return Number.isInteger(v) ? String(v) : v.toFixed(2);
}

const masteryOption = computed(() => {
  const d = diag.value;
  if (!d) return {};
  const entries = Object.entries(d.mastery).sort((a, b) => a[1] - b[1]);
  return {
    tooltip: {
      trigger: "axis",
      formatter: (ps) => {
        const p = ps[0];
        const kp = entries[p.dataIndex][0];
        return `${kp}<br/>掌握度：${entries[p.dataIndex][1].toFixed(3)}<br/>置信度：${(d.confidence[kp] ?? 0).toFixed(3)}`;
      },
    },
    grid: { left: 110, right: 30, top: 20, bottom: 30 },
    xAxis: { type: "value", max: 1 },
    yAxis: { type: "category", data: entries.map((e) => e[0]), axisLabel: { fontSize: 11 } },
    series: [{
      type: "bar",
      data: entries.map((e) => ({
        value: +e[1].toFixed(3),
        itemStyle: {
          color: e[1] < 0.5 ? "#f56c6c" : "#67c23a",
          opacity: (d.confidence[e[0]] ?? 1) < 0.5 ? 0.45 : 1,
        },
      })),
      markLine: {
        symbol: "none", data: [{ xAxis: 0.5 }],
        lineStyle: { color: "#f56c6c", type: "dashed" },
      },
    }],
  };
});

const shapOption = computed(() => {
  const d = diag.value;
  if (!d) return {};
  const rows = [...d.shap].sort((a, b) => Math.abs(a.shap_value) - Math.abs(b.shap_value));
  return {
    tooltip: { trigger: "axis" },
    grid: { left: 130, right: 40, top: 20, bottom: 30 },
    xAxis: { type: "value", name: "SHAP 值" },
    yAxis: {
      type: "category",
      data: rows.map((r) => d.feature_labels[r.feature] || r.feature),
      axisLabel: { fontSize: 11 },
    },
    series: [{
      type: "bar",
      data: rows.map((r) => ({
        value: +r.shap_value.toFixed(4),
        itemStyle: { color: r.shap_value > 0 ? "#f56c6c" : "#67c23a" },
      })),
    }],
  };
});

onMounted(async () => {
  try {
    diag.value = await studentDiagnosis(sid);
    itv.value = await intervention(sid);
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
});
</script>

<style scoped>
.page { max-width: 1100px; margin: 0 auto; padding: 20px; }
.back-row { display: flex; justify-content: space-between; margin-bottom: 14px; font-size: 14px; }
.back { color: #2d6cff; text-decoration: none; }
.sid { color: #8492a6; }
.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
.card { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; }
.card .label { color: #8492a6; font-size: 13px; }
.card .value { font-size: 24px; font-weight: 700; color: #1f2d3d; margin-top: 8px; }
.card .value.warn { color: #f56c6c; }
.card .value.small { font-size: 14px; margin-top: 12px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.panel { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; margin-bottom: 16px; }
.panel h3 { margin: 0 0 10px; font-size: 15px; color: #1f2d3d; }
.src { font-size: 12px; color: #8492a6; font-weight: 400; margin-left: 8px; }
.tag { padding: 2px 8px; border-radius: 10px; font-size: 12px; }
.tag.big { font-size: 16px; padding: 4px 14px; }
.tag.high { background: #fef0f0; color: #f56c6c; }
.tag.medium { background: #fdf6ec; color: #e6a23c; }
.tag.low { background: #f0f9eb; color: #67c23a; }
.summary { color: #5e6d82; font-size: 14px; background: #f7f9fc; padding: 10px 14px; border-radius: 8px; }
.suggestions { margin: 10px 0 0; padding-left: 20px; }
.suggestions li { margin-bottom: 10px; font-size: 14px; color: #1f2d3d; }
.suggestions p { margin: 4px 0 0; color: #5e6d82; font-size: 13px; }
.sv { color: #f56c6c; font-size: 12px; margin-left: 8px; }
.table { width: 100%; border-collapse: collapse; font-size: 13px; }
.table th, .table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #f0f2f5; }
.table th { color: #8492a6; font-weight: 500; }
.loading { text-align: center; color: #8492a6; padding: 60px 0; }
.error-box { background: #fef0f0; color: #f56c6c; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; font-size: 14px; }
@media (max-width: 860px) { .cards { grid-template-columns: repeat(2, 1fr); } .grid { grid-template-columns: 1fr; } }
</style>