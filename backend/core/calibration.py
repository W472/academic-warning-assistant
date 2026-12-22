# -*- coding: utf-8 -*-
# 概率校准：LightGBM 原始分数偏离真实频率时，用保序回归（Isotonic）校准。
# 对应论文“保序回归校准”环节；校准后输出概率可解释为真实风险概率。
# 校准器必须在独立的校准集（与训练集学生不重叠）上拟合。
import numpy as np
from sklearn.isotonic import IsotonicRegression


class ProbabilityCalibrator:
    def __init__(self, method: str = "isotonic"):
        self.method = method
        self._ir = IsotonicRegression(out_of_bounds="clip") if method == "isotonic" else None
        self.fitted = False

    def fit(self, raw_scores, y_true):
        raw = np.asarray(raw_scores, dtype=float).ravel()
        y = np.asarray(y_true, dtype=float).ravel()
        if self._ir is not None and len(raw) > 0:
            self._ir.fit(raw, y)
            self.fitted = True
        return self

    def transform(self, raw_scores):
        raw = np.asarray(raw_scores, dtype=float)
        if self._ir is None or not self.fitted:
            return np.clip(raw, 0.0, 1.0)
        if raw.ndim == 0:
            return float(np.clip(self._ir.transform([float(raw)])[0], 0.0, 1.0))
        out = self._ir.transform(raw.ravel())
        return np.clip(out, 0.0, 1.0).reshape(raw.shape)
