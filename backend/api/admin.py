# -*- coding: utf-8 -*-
# 管理者端接口：学业风险大盘、群体特征分析、统计报表导出。
from fastapi import APIRouter, Depends

from backend.inference.predictor import Predictor
from backend.utils.security import require_role

router = APIRouter()


def get_predictor() -> Predictor:
    return Predictor.instance()


@router.get("/dashboard")
def risk_dashboard(user: dict = Depends(require_role("admin")),
                   predictor: Predictor = Depends(get_predictor)):
    # 全院风险学生数量、等级分布、预警趋势、专业对比。
    return predictor.risk_dashboard()


@router.get("/groups")
def group_analysis(user: dict = Depends(require_role("admin")),
                   predictor: Predictor = Depends(get_predictor)):
    # 风险学生群体特征分布（对应翟鸣宇论文 K-prototype 聚类思路，此处用 KMeans 数值聚类）。
    return predictor.group_analysis()


@router.get("/report")
def export_report(user: dict = Depends(require_role("admin")),
                  predictor: Predictor = Depends(get_predictor)):
    # 按学期/专业/班级生成预警统计报表（可扩展为导出 Excel）。
    return predictor.stat_report()
