# -*- coding: utf-8 -*-
# 全局配置：把论文里的硬指标、阈值、路径集中在这里，便于统一调整。
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser().resolve() if value else default


class Config:
    # ---------- 路径 ----------
    DATA_DIR = _env_path("DATA_DIR", BASE_DIR / "data")
    MODEL_DIR = _env_path("MODEL_DIR", BASE_DIR / "models")
    LOG_DIR = _env_path("LOG_DIR", BASE_DIR / "logs")
    for d in (DATA_DIR, MODEL_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 数据集与题库 / 先修关系 / 学生名册（01_数据说明.md 第五节约定）
    SCHOOL_CSV = DATA_DIR / "school.csv"
    ASSIST_CSV = DATA_DIR / "assistments2012.csv"
    XES_CSV = DATA_DIR / "xes3g5m.csv"
    QUESTION_POOL_CSV = DATA_DIR / "question_pool.csv"
    KP_PREREQ_CSV = DATA_DIR / "kp_prerequisite.csv"
    STUDENTS_CSV = DATA_DIR / "students.csv"

    # 训练产物
    KT_ONNX_PATH = MODEL_DIR / "simple_kt.onnx"
    KT_BASELINE_ONNX_PATH = MODEL_DIR / "simple_kt_baseline.onnx"
    KT_VOCAB_PATH = MODEL_DIR / "kt_vocab.json"
    KT_META_PATH = MODEL_DIR / "kt_meta.json"
    KT_METRICS_PATH = MODEL_DIR / "kt_metrics.json"
    WARNING_MODEL_PATH = MODEL_DIR / "warning_lgbm.txt"
    WARNING_CALIBRATOR_PATH = MODEL_DIR / "warning_calibrator.pkl"
    WARNING_META_PATH = MODEL_DIR / "warning_meta.json"
    WARNING_METRICS_PATH = MODEL_DIR / "warning_metrics.json"

    # ---------- 知识追踪（SimpleKT 改进）超参数 ----------
    EMBED_DIM = 64
    HIDDEN_DIM = 128
    N_HEADS = 4               # 注意力头数（论文方案：2 -> 4，按实验最终定）
    DROPOUT = 0.1
    MAX_SEQ_LEN = 200
    MASTERY_THRESHOLD = 0.5   # 掌握度低于该值视为薄弱知识点
    CONFIDENCE_THRESHOLD = 0.5
    KT_N_BEHAVIORS = 4        # 作答用时 / 重试次数 / 答题间隔 / 近期正确率
    KT_LR = 1e-3
    KT_WEIGHT_DECAY = 1e-4
    KT_EPOCHS = 100
    KT_PATIENCE = 12
    KT_BATCH_SIZE = 32
    KT_CONF_LOSS_WEIGHT = 0.3
    # 论文硬指标：知识追踪 AUC >= 0.78，相对 SimpleKT 基线提升 >= 3%
    KT_TARGET_AUC = 0.78
    KT_IMPROVE_RATIO = 0.03

    # ---------- LightGBM 学业预警超参数 ----------
    LGBM_PARAMS = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "n_estimators": 200,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "scale_pos_weight": 1.0,
    }
    # 论文硬指标：召回 >= 0.85，F1 >= 0.80，AUC >= 0.78，PR-AUC >= 0.75
    TARGET_RECALL = 0.85
    TARGET_F1 = 0.80
    TARGET_AUC = 0.78
    TARGET_PR_AUC = 0.75
    CALIBRATION_METHOD = "isotonic"  # 保序回归校准
    CALIBRATION_RATIO = 0.25         # 从训练集中留出校准集的学生比例
    RISK_MEDIUM_RATIO = 0.5          # 中风险阈值 = 高风险阈值 * 该比例
    # 规则通道阈值（双通道预警兜底）
    RULE_MASTERY_MEAN = 0.45
    RULE_RECENT_ACC = 0.55
    RULE_WEAK_KP_COUNT = 4
    RULE_LOW_ACTIVITY = 10

    # ---------- 证据量校准（掌握度与置信度后处理） ----------
    EVIDENCE_PRIOR_N = 3.0    # 证据量先验强度：有效作答次数达到该值时权重为 0.5
    EVIDENCE_CALIBRATION = True

    # ---------- 推题策略 ----------
    RECOMMEND_TOP_K = 10
    DIFFICULTY_LEVELS = ["basic", "consolidation", "challenge"]
    # 难度偏移（IRT 风格）：预测答对概率 p = sigmoid(SLOPE * (m - d))
    DIFFICULTY_OFFSET = {"basic": 0.15, "consolidation": 0.50, "challenge": 0.85}
    RECOMMEND_SLOPE = 2.2
    RECOMMEND_EXPLORE_BONUS = 0.12   # 低置信知识点的探索奖励
    RECOMMEND_MMR_LAMBDA = 0.35      # 多样性惩罚强度（MMR）
    RECENT_WINDOW = 20        # 近期做过的题目不计入推荐

    # ---------- 性能指标 ----------
    PAGE_LOAD_MS = 300        # 页面加载 <= 300ms
    INFERENCE_MS = 50         # 单条推理 <= 50ms

    # ---------- 数据库 / 缓存 ----------
    MYSQL_URL = os.getenv("MYSQL_URL", "mysql+pymysql://root:root@127.0.0.1:3306/smart_learning")
    REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    CACHE_TTL = int(os.getenv("CACHE_TTL", "300"))

    # ---------- 鉴权 ----------
    JWT_SECRET = os.getenv("JWT_SECRET", "smart-learning-assistant-dev-secret-change-me")
    JWT_ALGORITHM = "HS256"
    TOKEN_EXPIRE_MINUTES = int(os.getenv("TOKEN_EXPIRE_MINUTES", "720"))
    DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "123456")

    # ---------- 服务 ----------
    HOST = "0.0.0.0"
    PORT = int(os.getenv("PORT", "8000"))
    CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # ---------- 数据清洗 ----------
    TEST_ACCOUNT_KEYWORDS = ("test", "demo", "admin", "guest", "测试", "试玩")
    FAST_ANSWER_ALL_CORRECT_SEC = 3.0  # 秒答全对异常判定阈值（秒）
    MIN_INTERACTIONS = 3               # 最少答题次数


config = Config()
