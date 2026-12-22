# -*- coding: utf-8 -*-
# 评估指标：AUC、召回率、F1、PR-AUC、准确率。
# 论文硬指标：AUC >= 0.78，召回 >= 0.85，F1 >= 0.80，PR-AUC >= 0.75。
from sklearn.metrics import (roc_auc_score, recall_score, f1_score,
                             precision_recall_curve, auc, accuracy_score)


def evaluate(y_true, y_proba, y_pred) -> dict:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return {
        "auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(auc(recall, precision)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def report(metrics: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in metrics.items())
