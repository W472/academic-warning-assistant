<template>
  <div>
    <PageHeader />
    <main class="page">
      <div v-if="error" class="error-box">{{ error }}</div>
      <div v-if="loading" class="loading">画像加载中...</div>

      <template v-if="profile">
        <section class="cards">
          <div class="card">
            <div class="label">平均掌握度</div>
            <div class="value">{{ (profile.mastery_mean * 100).toFixed(1) }}%</div>
          </div>
          <div class="card">
            <div class="label">薄弱知识点</div>
            <div class="value warn">{{ profile.weak_kps.length }}</div>
          </div>
          <div class="card">
            <div class="label">低置信知识点</div>
            <div class="value">{{ lowConfCount }}</div>
          </div>
          <div class="card">
            <div class="label">班级 / 专业</div>
            <div class="value small">{{ profile.class_id }} · {{ profile.major }}</div>
          </div>
        </section>

        <section class="grid">
          <div class="panel">
            <h3>知识点掌握度雷达</h3>
            <EChartsPanel :option="radarOption" height="340px" />
          </div>
          <div class="panel">
            <h3>各知识点掌握度（红线为薄弱阈值 0.5）</h3>
            <EChartsPanel :option="barOption" height="340px" />
          </div>
        </section>

        <section class="panel">
          <h3>掌握度与正确率趋势</h3>
          <EChartsPanel :option="trendOption" height="300px" />
        </section>

        <section class="panel">
          <h3>薄弱知识点清单</h3>
          <table v-if="profile.weak_kps.length" class="table">
            <thead>
              <tr><th>知识点</th><th>掌握度</th><th>置信度</th><th>状态</th></tr>
            </thead>
            <tbody>
              <tr v-for="w in profile.weak_kps" :key="w.knowledge_point">
                <td>{{ w.knowledge_point }}</td>
                <td>{{ w.mastery.toFixed(3) }}</td>
                <td>{{ w.confidence.toFixed(3) }}</td>
                <td>
                  <span :class="w.confidence < 0.5 ? 'tag gray' : 'tag red'">
                    {{ w.confidence < 0.5 ? "数据不足" : "薄弱" }}
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
          <p v-else class="empty">暂无薄弱知识点，继续保持！</p>
          <router-link class="go-recommend" to="/student/recommend">
            去做个性化推荐练习 →
          </router-link>
        </section>
      </template>
    </main>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from "vue";
import PageHeader from "../../components/PageHeader.vue";
import EChartsPanel from "../../components/EChartsPanel.vue";
import { getProfile, getSession } from "../../api";

const profile = ref(null);
const loading = ref(true);
const error = ref("");

const session = getSession();
const sid = session?.student_id || session?.username;

const lowConfCount = computed(() =>
  profile.value
    ? Object.values(profile.value.confidence).filter((c) => c < 0.5).length
    : 0
);

const kpNames = computed(() => (profile.value ? Object.keys(profile.value.mastery) : []));

const radarOption = computed(() => {
  const p = profile.value;
  if (!p || !kpNames.value.length) return {};
  return {
    tooltip: {},
    radar: {
      indicator: kpNames.value.map((k) => ({ name: k, max: 1 })),
      radius: "65%",
      axisName: { fontSize: 11, color: "#5e6d82" },
    },
    series: [
      {
        type: "radar",
        data: [
          {
            value: kpNames.value.map((k) => +p.mastery[k].toFixed(3)),
            name: "掌握度",
            areaStyle: { opacity: 0.25 },
            itemStyle: { color: "#2d6cff" },
          },
        ],
      },
    ],
  };
});

const barOption = computed(() => {
  const p = profile.value;
  if (!p) return {};
  const entries = Object.entries(p.mastery).sort((a, b) => a[1] - b[1]);
  return {
    tooltip: { trigger: "axis" },
    grid: { left: 110, right: 30, top: 20, bottom: 30 },
    xAxis: { type: "value", max: 1 },
    yAxis: { type: "category", data: entries.map((e) => e[0]), axisLabel: { fontSize: 11 } },
    series: [
      {
        type: "bar",
        data: entries.map((e) => ({
          value: +e[1].toFixed(3),
          itemStyle: { color: e[1] < 0.5 ? "#f56c6c" : "#67c23a" },
        })),
        markLine: {
          symbol: "none",
          data: [{ xAxis: 0.5 }],
          lineStyle: { color: "#f56c6c", type: "dashed" },
          label: { formatter: "薄弱阈值 0.5" },
        },
      },
    ],
  };
});

const trendOption = computed(() => {
  const t = profile.value?.trend || [];
  return {
    tooltip: { trigger: "axis" },
    legend: { data: ["平均掌握度", "累计正确率"] },
    grid: { left: 50, right: 30, top: 40, bottom: 30 },
    xAxis: { type: "category", data: t.map((d) => d.date) },
    yAxis: { type: "value", max: 1 },
    series: [
      { name: "平均掌握度", type: "line", smooth: true, data: t.map((d) => +d.mastery_mean.toFixed(3)), itemStyle: { color: "#2d6cff" } },
      { name: "累计正确率", type: "line", smooth: true, data: t.map((d) => +d.accuracy.toFixed(3)), itemStyle: { color: "#e6a23c" } },
    ],
  };
});

onMounted(async () => {
  try {
    profile.value = await getProfile(sid);
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
});
</script>

<style scoped>
.page { max-width: 1100px; margin: 0 auto; padding: 20px; }
.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
.card { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; }
.card .label { color: #8492a6; font-size: 13px; }
.card .value { font-size: 26px; font-weight: 700; color: #1f2d3d; margin-top: 6px; }
.card .value.warn { color: #f56c6c; }
.card .value.small { font-size: 15px; margin-top: 12px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.panel { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; margin-bottom: 16px; }
.panel h3 { margin: 0 0 10px; font-size: 15px; color: #1f2d3d; }
.table { width: 100%; border-collapse: collapse; font-size: 13px; }
.table th, .table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #f0f2f5; }
.table th { color: #8492a6; font-weight: 500; }
.tag { padding: 2px 8px; border-radius: 10px; font-size: 12px; }
.tag.red { background: #fef0f0; color: #f56c6c; }
.tag.gray { background: #f4f4f5; color: #909399; }
.empty { color: #67c23a; font-size: 14px; }
.go-recommend { display: inline-block; margin-top: 12px; color: #2d6cff; text-decoration: none; font-size: 14px; }
.loading { text-align: center; color: #8492a6; padding: 60px 0; }
.error-box { background: #fef0f0; color: #f56c6c; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; font-size: 14px; }
@media (max-width: 860px) { .cards { grid-template-columns: repeat(2, 1fr); } .grid { grid-template-columns: 1fr; } }
</style>