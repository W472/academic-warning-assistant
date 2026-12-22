<template>
  <div>
    <PageHeader />
    <main class="page">
      <div v-if="error" class="error-box">{{ error }}</div>

      <section class="panel" v-if="weakKps.length">
        <h3>当前薄弱知识点</h3>
        <div class="chips">
          <span v-for="w in weakKps" :key="w.knowledge_point" class="chip">
            {{ w.knowledge_point }}（{{ w.mastery.toFixed(2) }}）
          </span>
        </div>
      </section>

      <section class="panel">
        <div class="head-row">
          <h3>推荐练习（{{ items.length }} 题）</h3>
          <button class="refresh" :disabled="loading" @click="loadRecommend">刷新推荐</button>
        </div>
        <div v-if="loading" class="loading">推荐加载中...</div>
        <p v-else-if="!items.length" class="empty">
          暂无可推荐题目：可能所有知识点均已达标，或近期题目已做完。
        </p>

        <div v-for="(q, idx) in items" :key="q.question_id" class="question"
             :class="{ answered: answers[q.question_id] }">
          <div class="q-head">
            <span class="q-index">{{ idx + 1 }}</span>
            <span class="q-content">{{ q.content || `题目 ${q.question_id}` }}</span>
            <span class="diff" :class="q.difficulty">{{ diffLabel(q.difficulty) }}</span>
          </div>
          <div class="q-meta">
            知识点：{{ q.knowledge_point }} · 题号 {{ q.question_id }}
          </div>
          <div class="q-reason">{{ q.reason }}</div>

          <div v-if="!answers[q.question_id]" class="q-actions">
            <label class="duration">
              用时(秒)
              <input type="number" min="0" max="7200" v-model.number="durations[q.question_id]" />
            </label>
            <button class="btn right" :disabled="submitting === q.question_id"
                    @click="answer(q, 1)">答对了</button>
            <button class="btn wrong" :disabled="submitting === q.question_id"
                    @click="answer(q, 0)">答错了</button>
          </div>
          <div v-else class="q-result">
            <span :class="answers[q.question_id].correct ? 'ok' : 'bad'">
              {{ answers[q.question_id].correct ? "已答对" : "已答错" }}
            </span>
            <span class="ms">回流推理 {{ answers[q.question_id].inference_ms }}ms</span>
            <span class="ms">最新风险：{{ levelLabel(answers[q.question_id].risk_level) }}
              （{{ (answers[q.question_id].risk_proba * 100).toFixed(1) }}%）</span>
          </div>
        </div>
      </section>

      <section class="panel" v-if="lastResult">
        <h3>作答后掌握度更新</h3>
        <EChartsPanel :option="masteryOption" height="300px" />
      </section>
    </main>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, reactive } from "vue";
import PageHeader from "../../components/PageHeader.vue";
import EChartsPanel from "../../components/EChartsPanel.vue";
import { getRecommend, submitAnswer, getSession } from "../../api";

const session = getSession();
const sid = session?.student_id || session?.username;

const items = ref([]);
const weakKps = ref([]);
const loading = ref(true);
const error = ref("");
const submitting = ref("");
const answers = reactive({});
const durations = reactive({});
const lastResult = ref(null);

const diffLabels = { basic: "基础", consolidation: "巩固", challenge: "挑战" };
const diffLabel = (d) => diffLabels[d] || d;
const levelLabels = { high: "高风险", medium: "中风险", low: "低风险" };
const levelLabel = (l) => levelLabels[l] || l;

const masteryOption = computed(() => {
  const m = lastResult.value?.mastery || {};
  const entries = Object.entries(m).sort((a, b) => a[1] - b[1]);
  return {
    tooltip: { trigger: "axis" },
    grid: { left: 110, right: 30, top: 20, bottom: 30 },
    xAxis: { type: "value", max: 1 },
    yAxis: { type: "category", data: entries.map((e) => e[0]), axisLabel: { fontSize: 11 } },
    series: [{
      type: "bar",
      data: entries.map((e) => ({
        value: +e[1].toFixed(3),
        itemStyle: { color: e[1] < 0.5 ? "#f56c6c" : "#67c23a" },
      })),
      markLine: {
        symbol: "none", data: [{ xAxis: 0.5 }],
        lineStyle: { color: "#f56c6c", type: "dashed" },
      },
    }],
  };
});

async function loadRecommend() {
  loading.value = true;
  error.value = "";
  try {
    const data = await getRecommend(sid, 10);
    items.value = data.items;
    weakKps.value = data.weak_kps;
    for (const q of data.items) {
      if (!(q.question_id in durations)) durations[q.question_id] = 30;
    }
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
}

async function answer(q, correct) {
  submitting.value = q.question_id;
  error.value = "";
  try {
    const result = await submitAnswer({
      student_id: sid,
      question_id: q.question_id,
      knowledge_point: q.knowledge_point,
      correct,
      duration_sec: Math.max(0, durations[q.question_id] || 30),
      submitted_at: new Date().toISOString(),
    });
    answers[q.question_id] = { correct, ...result };
    lastResult.value = result;
    weakKps.value = result.weak_kps.map((k) => ({
      knowledge_point: k, mastery: result.mastery[k],
    }));
  } catch (e) {
    error.value = e.message;
  } finally {
    submitting.value = "";
  }
}

onMounted(loadRecommend);
</script>

<style scoped>
.page { max-width: 900px; margin: 0 auto; padding: 20px; }
.panel { background: #fff; border-radius: 10px; padding: 16px 18px; border: 1px solid #e8eaf0; margin-bottom: 16px; }
.panel h3 { margin: 0 0 10px; font-size: 15px; color: #1f2d3d; }
.head-row { display: flex; justify-content: space-between; align-items: center; }
.refresh { border: 1px solid #2d6cff; color: #2d6cff; background: #fff; padding: 5px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { background: #fef0f0; color: #f56c6c; padding: 4px 12px; border-radius: 14px; font-size: 13px; }
.question { border: 1px solid #e8eaf0; border-radius: 8px; padding: 14px; margin-bottom: 12px; }
.question.answered { opacity: 0.75; background: #fafbfc; }
.q-head { display: flex; align-items: center; gap: 10px; }
.q-index { background: #eef3ff; color: #2d6cff; width: 24px; height: 24px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; font-size: 12px; flex: none; }
.q-content { font-size: 14px; color: #1f2d3d; flex: 1; }
.diff { font-size: 12px; padding: 2px 8px; border-radius: 10px; }
.diff.basic { background: #f0f9eb; color: #67c23a; }
.diff.consolidation { background: #fdf6ec; color: #e6a23c; }
.diff.challenge { background: #fef0f0; color: #f56c6c; }
.q-meta { color: #8492a6; font-size: 12px; margin: 6px 0 0 34px; }
.q-reason { color: #5e6d82; font-size: 13px; margin: 6px 0 0 34px; background: #f7f9fc; padding: 6px 10px; border-radius: 6px; }
.q-actions { display: flex; align-items: center; gap: 10px; margin: 10px 0 0 34px; }
.duration { font-size: 12px; color: #8492a6; display: flex; align-items: center; gap: 6px; }
.duration input { width: 70px; padding: 5px; border: 1px solid #dcdfe6; border-radius: 6px; }
.btn { padding: 6px 18px; border-radius: 6px; border: none; cursor: pointer; font-size: 13px; color: #fff; }
.btn.right { background: #67c23a; }
.btn.wrong { background: #f56c6c; }
.btn:disabled { opacity: 0.6; }
.q-result { margin: 10px 0 0 34px; font-size: 13px; display: flex; gap: 14px; align-items: center; }
.ok { color: #67c23a; font-weight: 600; }
.bad { color: #f56c6c; font-weight: 600; }
.ms { color: #8492a6; font-size: 12px; }
.loading { text-align: center; color: #8492a6; padding: 30px 0; }
.empty { color: #8492a6; font-size: 14px; }
.error-box { background: #fef0f0; color: #f56c6c; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; font-size: 14px; }
</style>