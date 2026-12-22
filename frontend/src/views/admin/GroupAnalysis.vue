<template>
  <div>
    <PageHeader />
    <main class="page">
      <div v-if="error" class="error-box">{{ error }}</div>
      <div v-if="loading" class="loading">群体分析加载中...</div>

      <template v-if="data">
        <section class="panel intro">
          <h3>风险学生群体画像（KMeans 聚类）</h3>
          <p>
            对 {{ data.n_clustered }} 名{{ data.n_clustered < data.n_students ? "中/高风险" : "" }}学生
            的 {{ data.feature_names.length }} 维学习与行为特征做标准化聚类，
            共 {{ data.groups.length }} 个群体（全院 {{ data.n_students }} 人）。
            雷达图为各群体特征均值画像（特征已按全院范围归一化到 0~1，便于对比）。
          </p>
        </section>

        <p v-if="!data.groups.length" class="empty">学生数量不足，暂无法聚类。</p>

        <section class="grid">
          <div class="panel" v-for="g in data.groups" :key="g.group_id">
            <h3>{{ g.label }}</h3>
            <div class="meta">
              <span>{{ g.size }} 人</span>
              <span class="hi">高风险 {{ g.high_count }} 人（{{ (g.high_ratio * 100).toFixed(0) }}%）</span>
              <span>平均风险概率 {{ (g.avg_risk_proba * 100).toFixed(1) }}%</span>
            </div>
            <div class="majors">
              <span v-for="(n, m) in g.majors" :key="m" class="chip">{{ m }} × {{ n }}</span>
            </div>
            <EChartsPanel :option="radarFor(g)" height="300px" />
            <table class="table">
              <thead><tr><th>特征</th><th>群体均值</th></tr></thead>
              <tbody>
                <tr v-for="f in data.feature_names" :key="f">
                  <td>{{ data.feature_labels[f] || f }}</td>
                  <td>{{ formatVal(f, g.profile[f]) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </template>
    </main>
  </div>
</template>

<script setup>
import { ref, onMounted } from "vue";
import PageHeader from "../../components/PageHeader.vue";
import EChartsPanel from "../../components/EChartsPanel.vue";
import { groupAnalysis } from "../../api";

const data = ref(null);
const loading = ref(true);
const error = ref("");

// 各特征归一化上限（用于雷达图对比；计数/时长类按经验量程归一）
const scales = {
  mastery_mean: 1, mastery_min: 1, recent_acc: 1, accuracy_overall: 1,
  weak_kp_count: 10, low_conf_count: 10, activity: 60,
  avg_duration: 120, retry_count: 10, interval_avg: 86400,
};

function formatVal(name, v) {
  if (v === undefined || v === null) return "-";
  if (["mastery_mean", "mastery_min", "recent_acc", "accuracy_overall"].includes(name)) return v.toFixed(3);
  if (name === "avg_duration") return `${v.toFixed(1)}s`;
  if (name === "interval_avg") return `${(v / 3600).toFixed(1)}h`;
  return v.toFixed(2);
}

function radarFor(g) {
  const d = data.value;
  if (!d) return {};
  return {
    tooltip: {},
    radar: {
      indicator: d.feature_names.map((f) => ({ name: d.feature_labels[f] || f, max: 1 })),
      radius: "62%",
      axisName: { fontSize: 10, color: "#5e6d82" },
    },
    series: [{
      type: "radar",
      data: [{
        value: d.feature_names.map((f) =>
          +Math.min(1, Math.max(0, (g.profile[f] || 0) / (scales[f] || 1))).toFixed(3)
        ),
        name: g.label,
        areaStyle: { opacity: 0.25 },
        itemStyle: { color: "#f56c6c" },
      }],
    }],
  };
}

onMounted(async () => {
  try {
    data.value = await groupAnalysis();
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
});
</script>

<style scoped>
.page { max-width: 1100px; margin: 0 auto; padding: 20px; }
.panel { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; margin-bottom: 16px; }
.panel h3 { margin: 0 0 10px; font-size: 15px; color: #1f2d3d; }
.intro p { color: #5e6d82; font-size: 13px; line-height: 1.7; margin: 0; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.meta { display: flex; flex-wrap: wrap; gap: 12px; font-size: 13px; color: #5e6d82; margin-bottom: 8px; }
.meta .hi { color: #f56c6c; }
.majors { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
.chip { background: #eef3ff; color: #2d6cff; padding: 2px 10px; border-radius: 12px; font-size: 12px; }
.table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
.table th, .table td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #f0f2f5; }
.table th { color: #8492a6; font-weight: 500; }
.empty { color: #8492a6; font-size: 14px; text-align: center; padding: 30px 0; }
.loading { text-align: center; color: #8492a6; padding: 60px 0; }
.error-box { background: #fef0f0; color: #f56c6c; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; font-size: 14px; }
@media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
</style>