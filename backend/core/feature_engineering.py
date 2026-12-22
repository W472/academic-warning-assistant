# -*- coding: utf-8 -*-
# 预警模型特征工程 与 KT 行为特征向量。
# 两类特征：
# - 知识追踪特征：各知识点掌握度均值、薄弱知识点数量、低置信知识点数量、最低掌握度。
# - 行为与学业特征：练习活跃度、近阶段正确率、平均用时、重试次数、平均答题间隔、整体正确率。
import math

import numpy as np
import pandas as pd

from backend.config import config

KT_FEATURES = ["mastery_mean", "weak_kp_count", "low_conf_count", "mastery_min"]
BEHAVIOR_FEATURES = ["activity", "recent_acc", "avg_duration",
                     "retry_count", "interval_avg", "accuracy_overall"]
FEATURE_NAMES = KT_FEATURES + BEHAVIOR_FEATURES

FEATURE_LABELS = {
    "mastery_mean": "平均掌握度",
    "weak_kp_count": "薄弱知识点数",
    "low_conf_count": "低置信知识点数",
    "mastery_min": "最低掌握度",
    "activity": "练习活跃度",
    "recent_acc": "近阶段正确率",
    "avg_duration": "平均作答用时",
    "retry_count": "重复作答次数",
    "interval_avg": "平均答题间隔",
    "accuracy_overall": "整体正确率",
}


def kt_features(mastery: dict[str, float], confidence: dict[str, float]) -> dict:
    vals = list(mastery.values()) or [0.0]
    weak = [k for k, v in mastery.items() if v < config.MASTERY_THRESHOLD]
    low_conf = [k for k, v in confidence.items() if v < config.CONFIDENCE_THRESHOLD]
    return {
        "mastery_mean": float(np.mean(vals)),
        "weak_kp_count": int(len(weak)),
        "low_conf_count": int(len(low_conf)),
        "mastery_min": float(np.min(vals)),
    }


def _parse_ts(value):
    if not value:
        return None
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        # 带时区的时间统一转成 naive 本地时间，避免与历史数据比较时报错
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
        return ts
    except Exception:
        return None


def _interval_stats(seq: list[dict]) -> tuple[float, float]:
    """返回 (平均间隔秒数, 平均归一化间隔)。"""
    times = [_parse_ts(item.get("submitted_at")) for item in seq]
    gaps = []
    for i in range(1, len(times)):
        if times[i] is not None and times[i - 1] is not None:
            gap = max((times[i] - times[i - 1]).total_seconds(), 0.0)
            gaps.append(gap)
    if not gaps:
        return 0.0, 0.0
    avg = float(np.mean(gaps))
    norm = float(np.mean([min(math.log1p(g) / math.log1p(7 * 86400), 1.0) for g in gaps]))
    return avg, norm


def behavior_features(seq: list[dict]) -> dict:
    if not seq:
        return {k: 0.0 for k in BEHAVIOR_FEATURES}
    correct = [int(x.get("correct", 0)) for x in seq]
    durations = [float(x.get("duration_sec", 0.0) or 0.0) for x in seq]
    seen_q: dict[str, int] = {}
    retry = 0
    for item in seq:
        qid = str(item.get("question_id", ""))
        if seen_q.get(qid, 0) > 0:
            retry += 1
        seen_q[qid] = seen_q.get(qid, 0) + 1
    interval_avg, _ = _interval_stats(seq)
    return {
        "activity": float(len(seq)),
        "recent_acc": float(np.mean(correct[-10:])),
        "avg_duration": float(np.mean(durations)),
        "retry_count": float(retry),
        "interval_avg": float(interval_avg),
        "accuracy_overall": float(np.mean(correct)),
    }


def build_feature_row(seq: list[dict], mastery: dict, confidence: dict) -> dict:
    row = {}
    row.update(kt_features(mastery, confidence))
    row.update(behavior_features(seq))
    return row


def to_feature_matrix(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=FEATURE_NAMES)
    df = pd.DataFrame(rows).fillna(0.0)
    ordered = [c for c in FEATURE_NAMES if c in df.columns]
    others = [c for c in df.columns if c not in ordered]
    return df[ordered + others].astype(float)


def extract_behavior_vector(seq: list[dict]) -> np.ndarray:
    """KT 输入的四维行为特征（每一步一行，shape=[L, 4]，归一化到 [0,1]）：
    1) 作答用时（log 归一化） 2) 同题重试次数 3) 与上一次作答的间隔 4) 近期正确率。
    """
    n = config.KT_N_BEHAVIORS
    length = len(seq)
    if length == 0:
        return np.zeros((0, n), dtype=np.float32)
    times = [_parse_ts(item.get("submitted_at")) for item in seq]
    seen_q: dict[str, int] = {}
    correct_hist: list[int] = []
    out = np.zeros((length, n), dtype=np.float32)
    denom_dur = math.log1p(600.0)
    denom_gap = math.log1p(7 * 86400.0)
    for i, item in enumerate(seq):
        duration = max(float(item.get("duration_sec", 0.0) or 0.0), 0.0)
        dur_norm = min(math.log1p(duration) / denom_dur, 1.0)
        qid = str(item.get("question_id", ""))
        prior_attempts = seen_q.get(qid, 0)
        retry_norm = min(prior_attempts, 5) / 5.0
        if i > 0 and times[i] is not None and times[i - 1] is not None:
            gap = max((times[i] - times[i - 1]).total_seconds(), 0.0)
            gap_norm = min(math.log1p(gap) / denom_gap, 1.0)
        else:
            gap_norm = 0.0
        recent_acc = float(np.mean(correct_hist[-5:])) if correct_hist else 0.5
        out[i] = (dur_norm, retry_norm, gap_norm, recent_acc)
        seen_q[qid] = prior_attempts + 1
        correct_hist.append(int(item.get("correct", 0)))
        if n > 4:  # 扩展行为维度时补 0
            out[i, 4:] = 0.0
    return out[:, :n]
