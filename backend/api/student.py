# -*- coding: utf-8 -*-
# 学生端接口：个人学习画像、薄弱知识点、推荐题目、答题记录。
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from backend.inference.predictor import Predictor
from backend.utils.security import require_role

router = APIRouter()


def get_predictor() -> Predictor:
    # 模型在启动时加载一次（ONNX Runtime CPU），避免每次请求重复读盘。
    return Predictor.instance()


class AnswerRecord(BaseModel):
    question_id: str = Field(min_length=1, max_length=64)
    knowledge_point: str = Field(min_length=1, max_length=128)
    correct: int = Field(ge=0, le=1)
    duration_sec: float = Field(ge=0, le=7200)
    submitted_at: str = Field(min_length=1)
    student_id: str | None = Field(default=None, max_length=64)

    @field_validator("submitted_at")
    @classmethod
    def _check_time(cls, v: str) -> str:
        import pandas as pd
        from backend.core.data_loader import normalize_timestamp
        try:
            raw = pd.Timestamp(v)
            if pd.isna(raw):
                raise ValueError
        except Exception:
            raise ValueError("submitted_at 需为可解析的时间字符串（ISO 格式）")
        # 带时区的输入（如前端 UTC 的 Z 后缀）统一转成 naive 本地时间，
        # 与历史 CSV 数据保持一致，避免后续时间比较/相减报错
        return normalize_timestamp(v).isoformat()


def _not_found(exc: KeyError):
    raise HTTPException(status_code=404, detail=str(exc))


@router.get("/profile/{student_id}")
def learning_profile(student_id: str,
                     user: dict = Depends(require_role("student", "teacher", "admin")),
                     predictor: Predictor = Depends(get_predictor)):
    # 返回各知识点掌握度、置信度、掌握度随时间变化曲线。
    try:
        return predictor.get_profile(student_id)
    except KeyError as exc:
        _not_found(exc)


@router.get("/recommend/{student_id}")
def recommend(student_id: str,
              top_k: int = Query(default=10, ge=1, le=50),
              user: dict = Depends(require_role("student", "teacher", "admin")),
              predictor: Predictor = Depends(get_predictor)):
    # 按掌握度缺口 + 难度梯度 + 去重返回推荐题目列表。
    try:
        return predictor.recommend(student_id, top_k=top_k)
    except KeyError as exc:
        _not_found(exc)


@router.post("/answer")
def submit_answer(record: AnswerRecord,
                  user: dict = Depends(require_role("student")),
                  predictor: Predictor = Depends(get_predictor)):
    # 提交作答：写入记录 -> 更新掌握度 -> 返回最新薄弱点。
    data = record.model_dump()
    sid = data.get("student_id") or user.get("sub")
    if not sid:
        raise HTTPException(status_code=400, detail="缺少学生标识")
    data["student_id"] = sid
    try:
        return predictor.submit_answer(data)
    except KeyError as exc:
        _not_found(exc)
