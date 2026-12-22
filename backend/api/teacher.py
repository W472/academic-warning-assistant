# -*- coding: utf-8 -*-
# 教师端接口：班级学情总览、学生个体诊断、SHAP 归因、干预建议。
from fastapi import APIRouter, Depends, HTTPException

from backend.inference.predictor import Predictor
from backend.utils.security import require_role

router = APIRouter()


def get_predictor() -> Predictor:
    return Predictor.instance()


def _not_found(exc: KeyError):
    raise HTTPException(status_code=404, detail=str(exc))


@router.get("/class/{class_id}")
def class_overview(class_id: str,
                   user: dict = Depends(require_role("teacher", "admin")),
                   predictor: Predictor = Depends(get_predictor)):
    # 班级整体掌握度分布、风险学生名单、各知识点薄弱情况。
    try:
        return predictor.class_overview(class_id)
    except KeyError as exc:
        _not_found(exc)


@router.get("/student/{student_id}")
def student_diagnosis(student_id: str,
                      user: dict = Depends(require_role("teacher", "admin")),
                      predictor: Predictor = Depends(get_predictor)):
    # 单个学生：掌握度向量、预警等级、SHAP 归因（风险因素排序）。
    try:
        return predictor.student_diagnosis(student_id)
    except KeyError as exc:
        _not_found(exc)


@router.get("/intervention/{student_id}")
def intervention(student_id: str,
                 user: dict = Depends(require_role("teacher", "admin")),
                 predictor: Predictor = Depends(get_predictor)):
    # 依据 SHAP 主要风险因素生成帮扶方向建议。
    try:
        return predictor.intervention_suggestion(student_id)
    except KeyError as exc:
        _not_found(exc)
