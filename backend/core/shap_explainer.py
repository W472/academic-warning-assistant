# -*- coding: utf-8 -*-
# SHAP 可解释归因封装：输出单个学生各特征对预警结果的贡献方向与大小。
# 教师端据此判断“是哪些因素导致预警”，生成帮扶方向建议。
import numpy as np
import shap

from backend.utils.logger import get_logger

logger = get_logger("shap")


class SHAPExplainer:
    def __init__(self, model, background=None):
        # background: 用于背景分布的采样数据，控制 SHAP 计算量（树模型通常可省略）。
        self.model = model
        self.background = background
        self.explainer = None
        try:
            if background is not None:
                self.explainer = shap.TreeExplainer(model, background)
            else:
                self.explainer = shap.TreeExplainer(model)
        except Exception as exc:
            logger.warning("SHAP TreeExplainer 初始化失败，尝试无背景模式: %s", exc)
            try:
                self.explainer = shap.TreeExplainer(model)
            except Exception as exc2:
                logger.warning("SHAP 初始化失败，将返回空归因: %s", exc2)
                self.explainer = None

    @staticmethod
    def _select_positive_class(values) -> np.ndarray:
        if isinstance(values, list):
            values = values[-1] if len(values) > 1 else values[0]
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 3:
            # (n_samples, n_features, n_classes) 或 (n_outputs, ...) 取正类
            if arr.shape[-1] == 2:
                arr = arr[..., 1]
            else:
                arr = arr[..., 0]
        if arr.ndim == 2:
            # 单条样本 -> 1D；多条样本取平均贡献
            arr = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
        return arr.ravel()

    def explain(self, x, feature_names: list[str] | None = None) -> list[dict]:
        # 返回 [{feature, shap_value, direction}, ...] 按绝对值排序。
        names = list(x.columns) if hasattr(x, "columns") else (
            list(feature_names) if feature_names else [f"f{i}" for i in range(np.asarray(x).ravel().size)])
        if self.explainer is None:
            return [{"feature": name, "shap_value": 0.0, "direction": "increase_risk"}
                    for name in names]
        try:
            shap_values = self.explainer.shap_values(x)
            vals = self._select_positive_class(shap_values)
            if len(vals) != len(names):
                vals = np.resize(vals, len(names))
        except Exception as exc:
            logger.warning("SHAP 计算失败: %s", exc)
            return [{"feature": name, "shap_value": 0.0, "direction": "increase_risk"}
                    for name in names]
        out = []
        for name, sv in zip(names, vals):
            out.append({
                "feature": name,
                "shap_value": float(sv),
                "direction": "increase_risk" if sv > 0 else "decrease_risk",
            })
        out.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        return out
