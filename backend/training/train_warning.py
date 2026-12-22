# -*- coding: utf-8 -*-
# LightGBM 预警模型训练脚本。
# 流程：用 KT 输出的掌握度特征 + 行为特征构建样本 -> 按学生切分（训练/验证/测试）->
# 从训练集再留出独立校准集 -> 类别加权训练 -> 保序回归校准 -> 验证集阈值调优 ->
# 测试集评估（AUC/PR-AUC/Recall/F1/Accuracy）-> 保存模型与校准器。
# 指标：召回 >= 0.85，F1 >= 0.80，AUC >= 0.78，PR-AUC >= 0.75。
# 标签：优先 students.csv 中的 at_risk（模拟期末成绩 < 60）；缺失时用后续阶段
# 表现构造代理标签（01_数据说明.md：连续低正确率 + 薄弱知识点数量）。
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.config import config
from backend.core.data_loader import build_sequences, load_interactions, split_by_student
from backend.core.feature_engineering import FEATURE_NAMES, build_feature_row
from backend.core.knowledge_graph import KnowledgeGraph
from backend.inference.kt_engine import KTRuntime
from backend.models.warning import WarningModel
from backend.training.evaluate import evaluate, report
from backend.utils.logger import get_logger

logger = get_logger("train_warning")

CUTOFF_RATIO = 0.7  # 用前 70% 交互构造特征，后 30% 表现用于代理标签/结果核对


def _load_labels(students_csv) -> dict[str, int]:
    labels = {}
    if students_csv is not None and Path(students_csv).exists():
        df = pd.read_csv(students_csv)
        if "at_risk" in df.columns and "student_id" in df.columns:
            for _, row in df.iterrows():
                labels[str(row["student_id"])] = int(row["at_risk"])
    return labels


def _proxy_label(future_seq: list[dict], weak_kp_count: int) -> int:
    """无真实标签时的代理标签：后续阶段正确率低或薄弱知识点过多。"""
    if not future_seq:
        return int(weak_kp_count >= 3)
    acc = float(np.mean([int(x["correct"]) for x in future_seq]))
    if acc < 0.5:
        return 1
    if acc < 0.65 and weak_kp_count >= 2:
        return 1
    return 0


def build_dataset(csv_path: str, students_csv=None, cutoff: float = CUTOFF_RATIO):
    """构建 (X, y, sids) 样本：特征来自前 cutoff 比例交互 + KT 掌握度，标签来自结果。"""
    df = load_interactions(csv_path)
    sequences = build_sequences(df)
    labels = _load_labels(students_csv)

    kg = KnowledgeGraph()
    if config.KP_PREREQ_CSV.exists():
        kg.load_from_csv(str(config.KP_PREREQ_CSV))
    all_kps = sorted({kp for seq in sequences.values() for it in seq
                      for kp in str(it["knowledge_point"]).split(";") if kp.strip()})
    kt = KTRuntime(config.KT_ONNX_PATH, config.KT_VOCAB_PATH, kg=kg, all_kps=all_kps)
    if not kt.available:
        logger.warning("KT ONNX 缺失，预警特征使用启发式掌握度（演示降级模式）")

    rows, ys, sids = [], [], []
    for sid, seq in sequences.items():
        if len(seq) < 4:
            continue
        cut = max(3, int(len(seq) * cutoff))
        prefix, future = seq[:cut], seq[cut:]
        mastery, confidence = kt.predict([prefix])[0]
        row = build_feature_row(prefix, mastery, confidence)
        weak_count = int(sum(1 for v in mastery.values() if v < config.MASTERY_THRESHOLD))
        if sid in labels:
            y = labels[sid]
        else:
            y = _proxy_label(future, weak_count)
        rows.append(row)
        ys.append(int(y))
        sids.append(sid)
    X = pd.DataFrame(rows, columns=FEATURE_NAMES).fillna(0.0)
    return X, np.asarray(ys, dtype=int), sids


def split_train_calibration(sids: list[str], cal_ratio: float, seed: int = 42):
    fit_ids, cal_ids = train_test_split(sids, test_size=cal_ratio, random_state=seed)
    return set(fit_ids), set(cal_ids)


def run(csv_path: str, students_csv=None, cutoff: float = CUTOFF_RATIO):
    X, y, sids = build_dataset(csv_path, students_csv, cutoff)
    sid_series = pd.Series(sids)
    # 按学生切分 train/val/test，杜绝学生跨集泄漏
    df_all = pd.DataFrame({"student_id": sids})
    train_df, val_df, test_df = split_by_student(df_all)
    train_ids = set(train_df.student_id)
    val_ids = set(val_df.student_id)
    test_ids = set(test_df.student_id)
    # 从训练集中再留出独立校准集（学生不重叠）
    fit_ids, cal_ids = split_train_calibration(sorted(train_ids), config.CALIBRATION_RATIO)

    def subset(ids):
        mask = sid_series.isin(ids).to_numpy()
        return X.loc[mask], y[mask], sid_series[mask].tolist()

    X_fit, y_fit, fit_sids = subset(fit_ids)
    X_cal, y_cal, cal_sids = subset(cal_ids)
    X_val, y_val, _ = subset(val_ids)
    X_test, y_test, test_sids = subset(test_ids)
    logger.info("样本划分: fit=%d cal=%d val=%d test=%d | 正类比例 train=%.3f test=%.3f",
                len(y_fit), len(y_cal), len(y_val), len(y_test),
                float(y_fit.mean()), float(y_test.mean()))

    model = WarningModel()
    model.fit(X_fit, y_fit, FEATURE_NAMES,
              X_cal=X_cal, y_cal=y_cal, X_val=X_val, y_val=y_val)
    model.save()

    # 保存特征样本，便于消融实验与复现
    feature_dump = X.copy()
    feature_dump.insert(0, "student_id", sids)
    feature_dump.insert(1, "label", y)
    feature_dump["split"] = ["fit" if s in fit_ids else "cal" if s in cal_ids
                             else "val" if s in val_ids else "test" for s in sids]
    feature_dump.to_csv(config.MODEL_DIR / "warning_features.csv", index=False, encoding="utf-8")

    # ---- 测试集评估（阈值来自验证集，测试集不参与调参） ----
    proba = model.predict_proba(X_test)
    pred = (proba >= model.threshold).astype(int)
    metrics = evaluate(y_test, proba, pred)
    # 基线：LightGBM 默认阈值 0.5 + 不校准
    raw = model.raw_proba(X_test)
    baseline_metrics = evaluate(y_test, raw, (raw >= 0.5).astype(int))
    # 验证集指标（供核对阈值调优效果）
    val_proba = model.predict_proba(X_val)
    val_metrics = evaluate(y_val, val_proba, (val_proba >= model.threshold).astype(int))

    targets = {
        "recall_target": config.TARGET_RECALL, "f1_target": config.TARGET_F1,
        "auc_target": config.TARGET_AUC, "pr_auc_target": config.TARGET_PR_AUC,
        "recall_met": bool(metrics["recall"] >= config.TARGET_RECALL),
        "f1_met": bool(metrics["f1"] >= config.TARGET_F1),
        "auc_met": bool(metrics["auc"] >= config.TARGET_AUC),
        "pr_auc_met": bool(metrics["pr_auc"] >= config.TARGET_PR_AUC),
    }
    result = {
        "dataset": str(csv_path),
        "split_by_student": True,
        "calibration_on_holdout": model.calibrated_on_holdout,
        "threshold": model.threshold,
        "counts": {"fit": len(y_fit), "cal": len(y_cal), "val": len(y_val),
                   "test": len(y_test), "test_positive": int(y_test.sum())},
        "improved_test": metrics,
        "baseline_test": baseline_metrics,
        "validation": val_metrics,
        "targets": targets,
    }
    with open(config.WARNING_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("===== 学业预警评估（真实计算） =====")
    print(f"改进模型(测试集): {report(metrics)}  threshold={model.threshold:.3f}")
    print(f"基线(默认0.5+不校准): {report(baseline_metrics)}")
    print(f"验证集: {report(val_metrics)}")
    print("目标达成:", ", ".join(f"{k}={v}" for k, v in targets.items() if k.endswith("_met")))
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightGBM 学业预警训练")
    parser.add_argument("--data", default=None)
    parser.add_argument("--students", default=None)
    parser.add_argument("--cutoff", type=float, default=CUTOFF_RATIO)
    args = parser.parse_args()
    data_path = args.data
    if data_path is None:
        for candidate in (config.SCHOOL_CSV, config.ASSIST_CSV, config.XES_CSV):
            if candidate.exists():
                data_path = str(candidate)
                break
    if data_path is None:
        raise SystemExit("未找到数据文件，请先运行 python -m backend.training.generate_sample_data")
    students_path = args.students or (str(config.STUDENTS_CSV) if config.STUDENTS_CSV.exists() else None)
    run(data_path, students_path, args.cutoff)
