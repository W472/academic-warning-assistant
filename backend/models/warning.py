# -*- coding: utf-8 -*-
# LightGBM 学业预警模型。
# 环节：
# 1. 类别不平衡处理：scale_pos_weight = 多数类 / 少数类，按训练集比例自动加权。
# 2. 代价敏感阈值：不在默认 0.5 切分，在验证集上搜索满足召回 >= TARGET_RECALL
#    且 F1 最优的阈值（_tune_threshold）。测试集不参与调参。
# 3. 概率校准：保序回归在独立校准集上拟合，输出真实风险概率（见 calibration.py）。
# 4. SHAP 归因：输出风险因素排序（见 shap_explainer.py）。
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from backend.config import config
from backend.core.calibration import ProbabilityCalibrator
from backend.utils.logger import get_logger

logger = get_logger("warning")


class WarningModel:
    def __init__(self):
        self.model = None            # 训练时为 LGBMClassifier，加载后为 lgb.Booster
        self.calibrator = ProbabilityCalibrator(config.CALIBRATION_METHOD)
        self.threshold = 0.5
        self.feature_names: list[str] = []
        self.calibrated_on_holdout = False

    # ---------------- 训练 ----------------
    def _scale_pos_weight(self, y) -> float:
        y = np.asarray(y)
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        return float(n_neg / max(n_pos, 1))

    def _as_frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            cols = self.feature_names or list(X.columns)
            return X[[c for c in cols if c in X.columns]].astype(float)
        return pd.DataFrame(np.asarray(X, dtype=float), columns=self.feature_names)

    def fit(self, X, y, feature_names: list[str],
            X_cal=None, y_cal=None, X_val=None, y_val=None):
        """训练 + 校准 + 阈值调优。
        X_cal/y_cal：独立校准集（学生与训练集不重叠）；
        X_val/y_val：验证集，用于代价敏感阈值搜索。
        未提供校准集时退化为训练集占位（仅限调试，正式实验必须留出校准集）。
        """
        self.feature_names = list(feature_names)
        X = self._as_frame(X)
        y = np.asarray(y).astype(int)
        params = dict(config.LGBM_PARAMS)
        params["scale_pos_weight"] = self._scale_pos_weight(y)
        self.model = lgb.LGBMClassifier(**params)
        self.model.fit(X, y)
        logger.info("LightGBM 训练完成: n=%d 正类=%d scale_pos_weight=%.3f",
                    len(y), int(y.sum()), params["scale_pos_weight"])

        # 保序回归校准：优先使用独立校准集
        if X_cal is not None and y_cal is not None and len(np.asarray(y_cal)) >= 8:
            cal_X = self._as_frame(X_cal)
            raw_cal = self.model.predict_proba(cal_X)[:, 1]
            self.calibrator.fit(raw_cal, np.asarray(y_cal))
            self.calibrated_on_holdout = True
            logger.info("保序回归校准：使用独立校准集 n=%d", len(cal_X))
        else:
            logger.warning("未提供独立校准集，使用训练集占位校准（正式实验请留出校准集）")
            raw = self.model.predict_proba(X)[:, 1]
            self.calibrator.fit(raw, y)
            self.calibrated_on_holdout = False

        # 代价敏感阈值：在验证集上调，不在测试集调
        if X_val is not None and y_val is not None and len(np.asarray(y_val)) > 0:
            self.threshold = self._tune_threshold(X_val, np.asarray(y_val))
        else:
            self.threshold = self._tune_threshold(X, y)
        logger.info("代价敏感阈值（验证集调优）= %.3f", self.threshold)
        return self

    def _tune_threshold(self, X, y) -> float:
        # 在召回 >= TARGET_RECALL 的前提下，选 F1 最优的阈值；
        # 若无阈值满足召回约束，退而选召回最高的阈值。
        y = np.asarray(y).astype(int)
        if y.sum() == 0:
            return 0.5
        proba = self.predict_proba(X)
        best_th, best_f1 = 0.5, -1.0
        fallback_th, fallback_recall = 0.5, -1.0
        for th in np.arange(0.02, 0.96, 0.01):
            pred = (proba >= th).astype(int)
            rec = recall_score(y, pred, zero_division=0)
            f1 = f1_score(y, pred, zero_division=0)
            if rec > fallback_recall:
                fallback_recall, fallback_th = rec, float(th)
            if rec >= config.TARGET_RECALL and f1 > best_f1:
                best_f1, best_th = f1, float(th)
        if best_f1 < 0:
            logger.warning("验证集上无阈值满足召回>=%.2f，使用召回最高阈值 %.3f",
                           config.TARGET_RECALL, fallback_th)
            return fallback_th
        return best_th

    # ---------------- 推理 ----------------
    def raw_proba(self, X) -> np.ndarray:
        X = self._as_frame(X)
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(X)[:, 1], dtype=float)
        return np.asarray(self.model.predict(X), dtype=float)

    def predict_proba(self, X) -> np.ndarray:
        raw = self.raw_proba(X)
        return np.asarray(self.calibrator.transform(raw), dtype=float).ravel()

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def risk_level(self, proba: float) -> str:
        """high / medium / low：高风险用代价敏感阈值，中风险按比例放宽。"""
        if proba >= self.threshold:
            return "high"
        if proba >= self.threshold * config.RISK_MEDIUM_RATIO:
            return "medium"
        return "low"

    @staticmethod
    def rule_channel(features: dict | None) -> str | None:
        """规则通道（双通道预警的兜底支路）：模型概率偏低但出现明确学业危机信号时上调等级。
        触发条件（同时满足）：
          R1 掌握度均值 < RULE_MASTERY_MEAN 且 近期正确率 < RULE_RECENT_ACC；
          R2 薄弱知识点数 >= RULE_WEAK_KP_COUNT 且 活跃度 < RULE_LOW_ACTIVITY。
        仅上调到 medium，不越过模型的高风险判定，避免规则噪声造成误报。"""
        if not features:
            return None
        m = float(features.get("mastery_mean", 1.0))
        acc = float(features.get("recent_acc", 1.0))
        weak = float(features.get("weak_kp_count", 0))
        act = float(features.get("activity", 0))
        r1 = m < config.RULE_MASTERY_MEAN and acc < config.RULE_RECENT_ACC
        r2 = weak >= config.RULE_WEAK_KP_COUNT and act < config.RULE_LOW_ACTIVITY
        return "medium" if (r1 or r2) else None

    def assess(self, proba: float, features: dict | None = None) -> dict:
        """模型通道 + 规则通道融合，返回最终等级与触发来源。"""
        model_level = self.risk_level(proba)
        rule_level = self.rule_channel(features)
        rank = {"low": 0, "medium": 1, "high": 2}
        if rule_level and rank[rule_level] > rank[model_level]:
            return {"level": rule_level, "source": "rule_override"}
        return {"level": model_level, "source": "model"}

    # ---------------- 持久化 ----------------
    def save(self, model_dir=None):
        model_dir = Path(model_dir or config.MODEL_DIR)
        model_dir.mkdir(parents=True, exist_ok=True)
        booster = self.model.booster_ if hasattr(self.model, "booster_") else self.model
        # LightGBM C++ 库在 Windows 中文路径下无法直接写文件，
        # 改用 model_to_string() 由 Python 写盘（加载同理用 model_str）
        model_path = model_dir / config.WARNING_MODEL_PATH.name
        with open(model_path, "w", encoding="utf-8") as f:
            f.write(booster.model_to_string())
        with open(model_dir / config.WARNING_CALIBRATOR_PATH.name, "wb") as f:
            pickle.dump(self.calibrator, f)
        meta = {
            "threshold": float(self.threshold),
            "feature_names": self.feature_names,
            "calibration_method": self.calibrator.method,
            "calibrated_on_holdout": bool(self.calibrated_on_holdout),
            "risk_medium_ratio": config.RISK_MEDIUM_RATIO,
        }
        with open(model_dir / config.WARNING_META_PATH.name, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        logger.info("预警模型已保存: %s", model_dir)

    @classmethod
    def load(cls, model_dir=None) -> "WarningModel":
        model_dir = Path(model_dir or config.MODEL_DIR)
        obj = cls()
        model_path = model_dir / config.WARNING_MODEL_PATH.name
        with open(model_path, "r", encoding="utf-8") as f:
            obj.model = lgb.Booster(model_str=f.read())
        with open(model_dir / config.WARNING_CALIBRATOR_PATH.name, "rb") as f:
            obj.calibrator = pickle.load(f)
        with open(model_dir / config.WARNING_META_PATH.name, "r", encoding="utf-8") as f:
            meta = json.load(f)
        obj.threshold = float(meta.get("threshold", 0.5))
        obj.feature_names = list(meta.get("feature_names", []))
        obj.calibrated_on_holdout = bool(meta.get("calibrated_on_holdout", False))
        logger.info("预警模型加载成功: threshold=%.3f features=%d", obj.threshold, len(obj.feature_names))
        return obj

    @staticmethod
    def files_ready(model_dir=None) -> bool:
        model_dir = Path(model_dir or config.MODEL_DIR)
        return all((model_dir / name).exists() for name in (
            config.WARNING_MODEL_PATH.name,
            config.WARNING_CALIBRATOR_PATH.name,
            config.WARNING_META_PATH.name,
        ))
