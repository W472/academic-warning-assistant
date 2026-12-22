# 前端工程说明

技术栈：Vue3 + Vue Router + Axios + ECharts + Vite。

## 启动
```
npm install
npm run dev
```
默认端口 5173，/api 已代理到后端 8000 端口。

## 目录
- `src/views/student` 学生端：学习画像、推荐练习
- `src/views/teacher` 教师端：班级总览、个体诊断（SHAP 归因）
- `src/views/admin` 管理者端：风险大盘、群体分析
- `src/api/index.js` 后端接口封装
- `src/components/EChartsPanel.vue` 通用图表容器

## 对接后端
前端页面当前为占位数据，联调时放开 `onMounted` 内被注释的接口调用即可。
