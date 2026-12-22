# -*- coding: utf-8 -*-
# 鉴权：三类角色登录，返回 token 与角色。
# 演示账号使用统一演示密码（config.DEMO_PASSWORD，默认 123456）；
# 学生账号须存在于学生名册。正式部署可替换为数据库账号校验 + 密码哈希。
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.config import config
from backend.inference.datastore import DataStore
from backend.utils.security import create_token, get_current_user

router = APIRouter()


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    role: Literal["student", "teacher", "admin"]


@router.post("/login")
def login(req: LoginRequest):
    if req.password != config.DEMO_PASSWORD:
        raise HTTPException(status_code=401, detail="账号或密码错误")
    name = req.username
    student_id = None
    if req.role == "student":
        store = DataStore.instance()
        if not store.has_student(req.username):
            raise HTTPException(status_code=401, detail="学生账号不存在（请使用名册中的学号，如 stu001）")
        student_id = req.username
        name = store.student_meta(req.username).get("name", req.username)
    token = create_token(req.username, req.role)
    return {"token": token, "role": req.role, "username": req.username,
            "name": name, "student_id": student_id,
            "expires_in": config.TOKEN_EXPIRE_MINUTES * 60}


@router.get("/me")
def me(user: dict = Depends(get_current_user)):
    return {"username": user.get("sub"), "role": user.get("role")}
