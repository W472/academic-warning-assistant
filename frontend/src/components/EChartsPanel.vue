<template>
  <div ref="chartRef" class="echarts-panel" :style="{ height: height }"></div>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount, watch, nextTick } from "vue";
import * as echarts from "echarts";

// 通用 ECharts 容器：父组件传入 option 即可渲染；option 变化自动重绘。
const props = defineProps({
  option: { type: Object, required: true },
  height: { type: String, default: "320px" },
});

const chartRef = ref(null);
let chart = null;
let resizeHandler = null;

onMounted(() => {
  chart = echarts.init(chartRef.value);
  chart.setOption(props.option);
  resizeHandler = () => chart && chart.resize();
  window.addEventListener("resize", resizeHandler);
});

onBeforeUnmount(() => {
  window.removeEventListener("resize", resizeHandler);
  chart && chart.dispose();
  chart = null;
});

watch(
  () => props.option,
  async (opt) => {
    await nextTick();
    if (chart) chart.setOption(opt, { notMerge: true });
  },
  { deep: true }
);
</script>

<style scoped>
.echarts-panel { width: 100%; }
</style>