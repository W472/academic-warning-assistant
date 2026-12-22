# -*- coding: utf-8 -*-
# 数据集读取与序列构建。
# 支持三类来源：ASSISTments2012、XES3G5M、校本数据。
# 统一字段：student_id, question_id, knowledge_point, correct,
# duration_sec, submitted_at。多知识点题目用分号分隔。
import json
import math
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.config import config
from backend.utils.logger import get_logger

logger = get_logger("data_loader")

UNIFIED_FIELDS = ["student_id", "question_id", "knowledge_point", "correct",
                  "duration_sec", "submitted_at"]

# 公开集/校本集常见列名别名（统一去掉下划线、空格、大小写后匹配）
_COLUMN_ALIASES = {
    "student_id": ["studentid", "userid", "uid", "student", "user", "stuid"],
    "question_id": ["questionid", "problemid", "itemid", "question", "problem", "item", "qid"],
    "knowledge_point": ["knowledgepoint", "knowledgepoints", "skill", "skillid",
                        "kc", "kcid", "knowledge", "concept", "concepts", "cptseq", "kp"],
    "correct": ["correct", "response", "label", "iscorrect", "anscorrect", "answer_correct", "score"],
    "duration_sec": ["durationsec", "timetaken", "duration", "elapsedtime", "usetime", "responsetime"],
    "submitted_at": ["submittedat", "starttime", "timestamp", "submittime", "time", "datetime", "eventtime"],
}


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(name).strip().lower())


def _normalize_knowledge_point(value) -> str:
    """把多知识点（list / JSON 字符串 / 分隔符字符串）统一成以分号分隔的字符串；空值返回 ''。"""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [str(x).strip() for x in value if x is not None and str(x).strip() not in ("", "nan", "None")]
        return ";".join(parts)
    text = str(value).strip()
    if text.lower() in ("", "nan", "none", "null", "[]", "{}"):
        return ""
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
        try:
            parsed = json.loads(text.replace("'", '"'))
            if isinstance(parsed, list):
                return _normalize_knowledge_point(parsed)
        except Exception:
            inner = text[1:-1]
            parts = [p.strip().strip("'\"") for p in re.split(r"[,，;；|/]+", inner)]
            parts = [p for p in parts if p and p.lower() not in ("nan", "none")]
            return ";".join(parts)
    # 去掉包裹的引号，多个知识点以分号保留
    parts = [p.strip() for p in re.split(r"[;；]+", text) if p.strip()]
    parts = [p for p in parts if p.lower() not in ("nan", "none", "null")]
    return ";".join(parts)


def normalize_timestamp(value):
    """把任意时间输入统一为 naive 本地时间的 pd.Timestamp。

    前端提交的 ISO 时间可能带时区（如 UTC 的 Z 后缀），而历史 CSV 数据为
    naive 时间；两者直接比较/相减会抛 TypeError。统一在解析与存储边界
    归一化：带时区的先换算到本地时区再去掉时区信息。
    """
    if value is None or value == "":
        return pd.Timestamp.now()
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return pd.Timestamp.now()
    if pd.isna(ts):
        return pd.Timestamp.now()
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
    return ts


def _parse_submitted_at(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        med = pd.to_numeric(series, errors="coerce").dropna().median()
        if pd.notna(med):
            unit = "ms" if abs(med) > 1e11 else "s"
            parsed = pd.to_datetime(series, unit=unit, errors="coerce")
        else:
            parsed = pd.to_datetime(series, errors="coerce")
    else:
        try:
            # 优先按原样解析：naive 数据保持原值，同一时区的带时区数据统一换算
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        except (ValueError, TypeError):
            # 混合时区/混合 naive 与 aware 时回退到 UTC 解析再转本地
            parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return parsed


def _to_binary_correct(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").apply(
            lambda v: float("nan") if pd.isna(v) else (1.0 if v >= 0.5 else 0.0))
    true_tokens = {"1", "1.0", "true", "yes", "y", "correct", "right", "对", "正确"}
    false_tokens = {"0", "0.0", "false", "no", "n", "incorrect", "wrong", "错", "错误"}

    def _conv(v):
        if pd.isna(v):
            return float("nan")
        text = str(v).strip().lower()
        if text in true_tokens:
            return 1.0
        if text in false_tokens:
            return 0.0
        try:
            return 1.0 if float(text) >= 0.5 else 0.0
        except Exception:
            return float("nan")

    return series.apply(_conv)


def _is_test_account(student_id: str) -> bool:
    low = str(student_id).strip().lower()
    for kw in config.TEST_ACCOUNT_KEYWORDS:
        if kw.isascii():
            if low.startswith(kw) or re.search(rf"(^|[_\-\s]){re.escape(kw)}", low):
                return True
        elif kw in low:
            return True
    return False


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = {col: _norm_col(col) for col in df.columns}
    rename_map = {}
    used = set()
    for target, aliases in _COLUMN_ALIASES.items():
        for col, norm in normalized.items():
            if col in used:
                continue
            if norm == target.replace("_", "") or norm in aliases:
                rename_map[col] = target
                used.add(col)
                break
    renamed = df.rename(columns=rename_map)
    # 去除重名（保留第一个）
    renamed = renamed.loc[:, ~renamed.columns.duplicated()]
    return renamed


def load_interactions(csv_path: str) -> pd.DataFrame:
    """读取任意来源的交互 CSV，映射到统一字段并执行 01_数据说明.md 的清洗规则。"""
    df = _rename_columns(pd.read_csv(csv_path))
    missing_required = [c for c in ("student_id", "question_id", "knowledge_point", "correct")
                        if c not in df.columns]
    if missing_required:
        raise ValueError(f"数据文件 {csv_path} 缺少必要字段: {missing_required}，现有列: {list(df.columns)}")

    # 补齐可选字段
    if "duration_sec" not in df.columns:
        df["duration_sec"] = 0.0
    if "submitted_at" not in df.columns:
        df["submitted_at"] = pd.NaT

    df = df.copy()
    # 统一字段类型与内容
    df["student_id"] = df["student_id"].astype(str).str.strip()
    df["question_id"] = df["question_id"].astype(str).str.strip()
    df = df[(df["student_id"] != "") & (df["student_id"].str.lower() != "nan")
            & (df["question_id"] != "") & (df["question_id"].str.lower() != "nan")].copy()

    df["knowledge_point"] = df["knowledge_point"].apply(_normalize_knowledge_point)
    df["correct"] = _to_binary_correct(df["correct"])
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["submitted_at"] = _parse_submitted_at(df["submitted_at"])

    raw_rows = len(df)
    # 规则 1：剔除知识点缺失、作答结果非法的记录
    df = df[df["knowledge_point"] != ""].copy()
    df = df[df["correct"].notna()].copy()
    df["correct"] = df["correct"].astype(int)
    dropped_missing_kp = raw_rows - len(df)

    # 规则 4a：剔除重复提交（同一学生、同一题目、同一提交时间）
    before_dedupe = len(df)
    df = df.drop_duplicates(subset=["student_id", "question_id", "submitted_at"], keep="first")
    df = df.drop_duplicates()
    dropped_dup = before_dedupe - len(df)

    # 规则 4b：剔除测试账号
    before_test = len(df)
    mask_test = df["student_id"].apply(_is_test_account)
    df = df[~mask_test].copy()
    dropped_test = before_test - len(df)

    # 规则 4c：识别“秒答全对”异常记录（全对且平均用时 <= 阈值且存在真实用时记录）
    anomaly_sids = set()
    if len(df) > 0:
        stats = df.groupby("student_id").agg(
            n=("correct", "size"),
            min_correct=("correct", "min"),
            dur_mean=("duration_sec", "mean"),
            pos_dur_ratio=("duration_sec", lambda s: float((s > 0).mean())),
        )
        bad = stats[
            (stats["min_correct"] == 1)
            & (stats["n"] >= config.MIN_INTERACTIONS)
            & (stats["dur_mean"] <= config.FAST_ANSWER_ALL_CORRECT_SEC)
            & (stats["pos_dur_ratio"] >= 0.5)
        ]
        anomaly_sids = set(bad.index.tolist())
        if anomaly_sids:
            df = df[~df["student_id"].isin(anomaly_sids)].copy()

    # 规则 2：剔除答题少于 3 次的学生序列
    before_short = len(df)
    counts = df.groupby("student_id").size()
    valid_sids = set(counts[counts >= config.MIN_INTERACTIONS].index.tolist())
    df = df[df["student_id"].isin(valid_sids)].copy()
    dropped_short = before_short - len(df)

    # 规则 3：按学生 + 时间排序；提交时间缺失的按学生内序号补全
    df = df.sort_values(["student_id", "submitted_at"], kind="mergesort").reset_index(drop=True)
    if df["submitted_at"].isna().any():
        synthetic = pd.Timestamp("2024-01-01") + pd.to_timedelta(
            df.groupby("student_id").cumcount(), unit="m")
        df["submitted_at"] = df["submitted_at"].fillna(synthetic)

    df = df[UNIFIED_FIELDS].reset_index(drop=True)
    logger.info(
        "数据读取完成: rows=%d->%d, students=%d | 缺失知识点=%d 重复=%d 测试账号=%d 秒答全对=%d 少答题=%d",
        raw_rows, len(df), df["student_id"].nunique() if len(df) else 0,
        dropped_missing_kp, dropped_dup, dropped_test, len(anomaly_sids), dropped_short,
    )
    return df


def _iso_time(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def build_sequences(df: pd.DataFrame) -> dict[str, list[dict]]:
    """按学生聚合为答题序列（按提交时间排序，超长截断到 MAX_SEQ_LEN），供 KT 模型输入。"""
    sequences: dict[str, list[dict]] = {}
    if df is None or len(df) == 0:
        return sequences
    sorted_df = df.sort_values(["student_id", "submitted_at"], kind="mergesort")
    for sid, g in sorted_df.groupby("student_id", sort=False):
        seq = []
        for _, row in g.head(config.MAX_SEQ_LEN).iterrows():
            seq.append({
                "question_id": str(row["question_id"]),
                "knowledge_point": str(row["knowledge_point"]),
                "correct": int(row["correct"]),
                "duration_sec": float(row.get("duration_sec", 0.0)),
                "submitted_at": _iso_time(row.get("submitted_at")),
            })
        if seq:
            sequences[str(sid)] = seq
    return sequences


def split_by_student(df: pd.DataFrame, seed: int = 42):
    """按学生切分训练/验证/测试（70%/15%/15%），避免同一学生跨集泄漏。"""
    # 转成 numpy 对象数组，避免 pandas arrow 后端与 sklearn 索引不兼容
    students = df["student_id"].unique().to_numpy(dtype=object)
    train, tmp = train_test_split(students, test_size=0.3, random_state=seed)
    val, test = train_test_split(tmp, test_size=0.5, random_state=seed)
    return (df[df.student_id.isin(train)].copy(),
            df[df.student_id.isin(val)].copy(),
            df[df.student_id.isin(test)].copy())
