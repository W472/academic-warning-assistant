# 基于 SimpleKT 与 LightGBM 的高校智能学习助手（学业预警系统）

毕业设计工程：后端 FastAPI + Python，前端 Vue3 + ECharts，模型推理走 ONNX Runtime CPU，业务数据 MySQL，掌握度与榜单缓存走 Redis。把「知识追踪 → 学业预警 → 个性化推题」串成一个闭环，学生端、教师端、管理者端三套界面共用同一套推理结果。

- 在线演示页：<https://w472.github.io/academic-warning-assistant/>
- 个人主页：<https://w472.github.io/>

## 一、系统定位

三类算法内核串成闭环：

1. **SimpleKT 知识追踪**：按知识点输出掌握度与置信度，在原始 SimpleKT 上加两项改进——行为特征软门控、先修图约束。
2. **LightGBM 学业预警**：类别加权 + 代价敏感阈值 + 保序回归校准 + SHAP 归因。
3. **个性化推题**：掌握度缺口驱动，难度梯度 + 去重多样性。

三端业务界面：学生端（画像、推荐练习）、教师端（班级总览、个体诊断与帮扶）、管理者端（风险大盘、群体分析）。

## 二、指标口径（重要）

仓库内 `data/` 的数据由 `backend/training/generate_sample_data.py` 生成，**属模拟演示数据**，用于跑通训练与联调链路；论文主结论须以公开集（ASSISTments2012 / XES3G5M）实验为准，该部分尚未开始。

在上述模拟数据上的实测结果：

| 模型 | 切分 | 指标 |
| --- | --- | --- |
| SimpleKT 基线 | 学生切分 840 / 180 / 180 | test AUC 0.7758，acc 0.7692 |
| 改进 SimpleKT（软门控 + 先修约束） | 同上 | test AUC 0.8052，acc 0.7855（绝对 +0.0294，相对 +3.79%） |
| LightGBM 预警基线 | fit / cal / val / test 四段切分 | test AUC 0.9436，召回 0.8143，F1 0.8507 |
| 改进预警（加权 + 代价阈值 + 保序校准） | 同上 | test AUC 0.9353，PR-AUC 0.9201，召回 0.8857，F1 0.8552 |

论文硬指标（配置在 `backend/config.py`，作为**目标阈值**而非实测值）：KT AUC ≥ 0.78 且相对基线提升 ≥ 3%；预警召回 ≥ 0.85、F1 ≥ 0.80、AUC ≥ 0.78、PR-AUC ≥ 0.75；页面加载 ≤ 300ms、单条推理 ≤ 50ms。

## 三、目录结构

```
smart-learning-assistant/
├── backend/
│   ├── main.py                 # FastAPI 入口
│   ├── config.py               # 全局配置与硬指标阈值
│   ├── api/                    # 三端路由（student / teacher / admin / auth）
│   ├── models/                 # simple_kt / warning / recommender
│   ├── core/                   # 数据加载、特征工程、校准、SHAP、先修图
│   ├── db/                     # MySQL 模型与连接、Redis
│   ├── training/               # KT 训练、预警训练、评估与调优
│   ├── inference/              # 推理服务封装（ONNX CPU）
│   └── utils/                  # 日志、耗时统计
├── frontend/                   # Vue3 + ECharts（7 个视图）
├── models/                     # 训练产物：onnx / lgbm / metrics / vocab
├── data/                       # 模拟数据（sample）与题库、先修边
└── docs/                       # 01 数据说明 / 02 算法设计 / 03 系统设计 / 04 实验指标
```

## 四、本地运行

```bash
# 1. 生成模拟数据并训练（CPU 可跑）
python -m backend.training.generate_sample_data
python -m backend.training.train_kt
python -m backend.training.train_warning

# 2. 启动后端
uvicorn backend.main:app --reload --port 8000

# 3. 启动前端
cd frontend && npm install && npm run dev   # 默认 5173，/api 已代理到后端
```

端到端自检：`python -m backend.training.verify_e2e`。

## 五、文档

- `docs/01_数据说明.md`：数据字段、清洗与切分规则
- `docs/02_算法设计.md`：两个模型的结构与两项改进
- `docs/03_系统设计.md`：分层、路由与数据库表
- `docs/04_实验指标.md`：指标定义、实验安排与结果记录模板

## 六、已知边界

- 公开集实验未开始，上表数值仅代表模拟数据链路；
- 前端为本地开发模式，未做生产构建与部署；
- 未接入真实校本数据，数据接口按 `01_数据说明.md` 的字段预留。
