<template>
  <div>
    <PageHeader />
    <main class="page">
      <div v-if="error" class="error-box">{{ error }}</div>

      <section class="toolbar">
        <label>班级：</label>
        <select v-model="classId" @change="load">
          <option v-for="c in classes" :key="c" :value="c">{{ c }}</option>
        </select>
        <span v-if="loading" class="loading-inline">加载中...</span>
      </section>

      <template v-if="data">
        <section class="cards">
          <div class="card">
            <div class="label">班级人数</div>
            <div class="value">{{ data.total_students }}</div>
          </div>
          <div class="card">
            <div class="label">风险学生</div>
            <div class="value warn">{{ data.risk_count }}</div>
          </div>
          <div class="card">
            <div class="label">平均掌握度</div>
            <div class="value">{{ (data.avg_mastery * 100).toFixed(1) }}%</div>
          </div>
          <div class="card">
            <div class="label">高 / 中 / 低风险</div>
            <div class="value small">
              {{ data.level_distribution.high }} /
              {{ data.level_distribution.medium }} /
              {{ data.level_distribution.low }}
            </div>
          </div>
        </section>

        <section class="grid">
          <div class="panel">
            <h3>风险等级分布</h3>
            <EChartsPanel :option="pieOption" height="300px" />
          </div>
          <div class="panel">
            <h3>班级知识点薄弱汇总（按平均掌握度升序）</h3>
            <EChartsPanel :option="weakOption" height="300px" />
          </div>
        </section>

        <section class="panel">
          <h3>风险学生名单（点击行进入个体诊断）</h3>
          <table v-if="data.risk_students.length" class="table">
            <thead>
              <tr>
                <th>学号</th><th>姓名</th><th>风险概率</th><th>等级</th>
                <th>薄弱知识点数</th><th>平均掌握度</th><th></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="s in data.risk_students" :key="s.id" class="clickable"
                  @click="goDiagnosis(s.id)">
                <td>{{ s.id }}</td>
                <td>{{ s.name }}</td>
                <td>{{ (s.risk_proba * 100).toFixed(1) }}%</td>
                <td><span class="tag" :class="s.level">{{ levelLabel(s.level) }}</span></td>
                <td>{{ s.weak_kp_count }}</td>
                <td>{{ s.mastery_mean.toFixed(3) }}</td>
                <td class="link">诊断 →</td>
              </tr>
            </tbody>
          </table>
          <p v-else class="empty">本班暂无中/高风险学生。</p>
        </section>
      </template>
    </main>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from "vue";
import { useRouter } from "vue-router";
import PageHeader from "../../components/PageHeader.vue";
import EChartsPanel from "../../components/EChartsPanel.vue";
import { classOverview } from "../../api";

const router = useRouter();
const classId = ref("class01");
const classes = ref(["class01"]);
const data = ref(null);
const loading = ref(true);
const error = ref("");

const levelLabels = { high: "高风险", medium: "中风险", low: "低风险" };
const levelLabel = (l) => levelLabels[l] || l;

const pieOption = computed(() => {
  const d = data.value?.level_distribution || {};
  return {
    tooltip: { trigger: "item" },
    legend: { bottom: 0 },
    series: [{
      type: "pie", radius: ["40%", "65%"],
      label: { formatter: "{b}: {c}人" },
      data: [
        { name: "高风险", value: d.high || 0, itemStyle: { color: "#f56c6c" } },
        { name: "中风险", value: d.medium || 0, itemStyle: { color: "#e6a23c" } },
        { name: "低风险", value: d.low || 0, itemStyle: { color: "#67c23a" } },
      ],
    }],
  };
});

const weakOption = computed(() => {
  const rows = (data.value?.kp_weakness || []).slice(0, 10);
  return {
    tooltip: {
      trigger: "axis",
      formatter: (ps) => {
        const p = ps[0];
        const row = rows[p.dataIndex];
        return `${row.knowledge_point}<br/>平均掌握度：${row.avg_mastery.toFixed(3)}<br/>薄弱人数：${row.weak_student_count}（${(row.weak_ratio * 100).toFixed(0)}%）`;
      },
    },
    grid: { left: 110, right: 30, top: 20, bottom: 30 },
    xAxis: { type: "value", max: 1 },
    yAxis: { type: "category", data: rows.map((r) => r.knowledge_point), axisLabel: { fontSize: 11 } },
    series: [{
      type: "bar",
      data: rows.map((r) => ({
        value: +r.avg_mastery.toFixed(3),
        itemStyle: { color: r.avg_mastery < 0.5 ? "#f56c6c" : "#2d6cff" },
      })),
      markLine: {
        symbol: "none", data: [{ xAxis: 0.5 }],
        lineStyle: { color: "#f56c6c", type: "dashed" },
      },
    }],
  };
});

async function load() {
  loading.value = true;
  error.value = "";
  try {
    data.value = await classOverview(classId.value);
    if (data.value.available_classes?.length) classes.value = data.value.available_classes;
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
}

function goDiagnosis(sid) {
  router.push(`/teacher/diagnosis/${sid}`);
}

onMounted(load);
</script>

<style scoped>
.page { max-width: 1100px; margin: 0 auto; padding: 20px; }
.toolbar { display: flex; align-items: center; gap: 8px; margin-bottom: 14px; font-size: 14px; color: #5e6d82; }
.toolbar select { padding: 6px 10px; border: 1px solid #dcdfe6; border-radius: 6px; }
.loading-inline { color: #8492a6; font-size: 13px; }
.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
.card { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; }
.card .label { color: #8492a6; font-size: 13px; }
.card .value { font-size: 26px; font-weight: 700; color: #1f2d3d; margin-top: 6px; }
.card .value.warn { color: #f56c6c; }
.card .value.small { font-size: 18px; margin-top: 10px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.panel { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; margin-bottom: 16px; }
.panel h3 { margin: 0 0 10px; font-size: 15px; color: #1f2d3d; }
.table { width: 100%; border-collapse: collapse; font-size: 13px; }
.table th, .table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #f0f2f5; }
.table th { color: #8492a6; font-weight: 500; }
.clickable { cursor: pointer; }
.clickable:hover { background: #f7f9fc; }
.link { color: #2d6cff; }
.tag { padding: 2px 8px; border-radius: 10px; font-size: 12px; }
.tag.high { background: #fef0f0; color: #f56c6c; }
.tag.medium { background: #fdf6ec; color: #e6a23c; }
.tag.low { background: #f0f9eb; color: #67c23a; }
.empty { color: #67c23a; font-size: 14px; }
.error-box { background: #fef0f0; color: #f56c6c; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; font-size: 14px; }
@media (max-width: 860px) { .cards { grid-template-columns: repeat(2, 1fr); } .grid { grid-template-columns: 1fr; } }
</style>