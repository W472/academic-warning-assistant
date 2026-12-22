# -*- coding: utf-8 -*-
# 轻量 HMAC-SHA256 Token 与角色鉴权依赖（标准库实现，不额外引入 JWT 第三方库）。
import base64
import hashlib
import hmac
import json
import time
from typing import Dict

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.config import config

_bearer = HTTPBearer(auto_error=False)


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def _sign(signing_input: str) -> str:
    digest = hmac.new(
        config.JWT_SECRET.encode("utf-8"),
        signing_input.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return _b64encode(digest)


def create_token(username: str, role: str, extra: dict | None = None,
                 expires_minutes: int | None = None) -> str:
    """签发 token，payload 包含 sub / role / iat / exp。"""
    now = int(time.time())
    ttl_minutes = expires_minutes if expires_minutes is not None else config.TOKEN_EXPIRE_MINUTES
    payload = {"sub": username, "role": role, "iat": now, "exp": now + int(ttl_minutes * 60)}
    if extra:
        payload.update(extra)
    header = {"alg": config.JWT_ALGORITHM, "typ": "JWT"}
    head_b64 = _b64encode(json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    payload_b64 = _b64encode(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    signing_input = f"{head_b64}.{payload_b64}"
    return f"{signing_input}.{_sign(signing_input)}"


def decode_token(token: str) -> Dict:
    """校验签名与过期时间，失败抛出 ValueError。"""
    try:
        head_b64, payload_b64, signature = token.split(".")
        signing_input = f"{head_b64}.{payload_b64}"
        if not hmac.compare_digest(signature, _sign(signing_input)):
            raise ValueError("签名校验失败")
        header = json.loads(_b64decode(head_b64))
        if header.get("alg") != config.JWT_ALGORITHM:
            raise ValueError("不支持的签名算法")
        payload = json.loads(_b64decode(payload_b64))
    except ValueError:
        raise
    except Exception as exc:  # 解析异常统一归为非法 token
        raise ValueError(f"token 格式非法: {exc}") from exc
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("登录已过期，请重新登录")
    return payload


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Dict:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录或缺少 token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return decode_token(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_role(*roles: str):
    """角色守卫：仅允许指定角色访问接口。"""
    allowed = set(roles)

    def dependency(user: Dict = Depends(get_current_user)) -> Dict:
        if user.get("role") not in allowed:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="当前角色无权访问该接口")
        return user

    return dependency
