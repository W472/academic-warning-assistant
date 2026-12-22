# -*- coding: utf-8 -*-
# MySQL 连接（SQLAlchemy）+ Redis 缓存封装。
# 热点数据（掌握度、预警结果）写 Redis 缓存；Redis/MySQL 不可用时自动降级到
# 进程内缓存 / CSV 演示数据，保证前后端联调不受外部服务影响。
import json
import threading
import time
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from backend.config import config
from backend.utils.logger import get_logger

logger = get_logger("db")

engine = create_engine(config.MYSQL_URL, pool_pre_ping=True, pool_recycle=3600)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()

try:  # redis 为可选运行依赖，缺失时直接使用内存缓存
    import redis as _redis
    redis_client = _redis.Redis.from_url(
        config.REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=0.3,
        socket_timeout=0.3,
    )
except Exception:  # pragma: no cover - 依赖缺失时降级
    redis_client = None

# ---------------- 缓存 ----------------------------------------------------
_mem_cache: dict[str, tuple[float, str]] = {}
_cache_lock = threading.Lock()
_redis_state = {"ok": None, "last_check": 0.0, "warned": False}


def _json_default(obj: Any):
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def _usable_redis():
    if redis_client is None:
        return None
    now = time.time()
    if _redis_state["ok"] is False and now - _redis_state["last_check"] < 60:
        return None
    if _redis_state["ok"] is None or now - _redis_state["last_check"] >= 60:
        _redis_state["last_check"] = now
        try:
            redis_client.ping()
            _redis_state["ok"] = True
        except Exception as exc:  # Redis 未启动时记录一次并降级
            _redis_state["ok"] = False
            if not _redis_state["warned"]:
                logger.warning("Redis 不可用，缓存降级为进程内缓存: %s", exc)
                _redis_state["warned"] = True
            return None
    return redis_client if _redis_state["ok"] else None


def cache_get(key: str):
    client = _usable_redis()
    if client is not None:
        try:
            raw = client.get(key)
            return json.loads(raw) if raw is not None else None
        except Exception:
            _redis_state["ok"] = False
    now = time.time()
    with _cache_lock:
        entry = _mem_cache.get(key)
        if entry is None:
            return None
        expire_at, raw = entry
        if expire_at < now:
            _mem_cache.pop(key, None)
            return None
        return json.loads(raw)


def cache_set(key: str, value: Any, ttl: int | None = None) -> None:
    ttl = config.CACHE_TTL if ttl is None else ttl
    raw = json.dumps(value, ensure_ascii=False, default=_json_default)
    client = _usable_redis()
    if client is not None:
        try:
            client.setex(key, ttl, raw)
        except Exception:
            _redis_state["ok"] = False
    with _cache_lock:
        # 清理过多过期键，避免内存无限增长
        if len(_mem_cache) > 2048:
            now = time.time()
            for k in [k for k, (exp, _) in _mem_cache.items() if exp < now]:
                _mem_cache.pop(k, None)
        _mem_cache[key] = (time.time() + ttl, raw)


def cache_delete(*keys: str) -> None:
    keys = tuple(k for k in keys if k)
    if not keys:
        return
    client = _usable_redis()
    if client is not None:
        try:
            client.delete(*keys)
        except Exception:
            _redis_state["ok"] = False
    with _cache_lock:
        for key in keys:
            _mem_cache.pop(key, None)


def cache_clear() -> None:
    """清空进程内缓存（测试/刷新用）。"""
    with _cache_lock:
        _mem_cache.clear()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> bool:
    """尝试创建 MySQL 表结构；数据库不可用时仅告警，不阻塞演示模式启动。"""
    try:
        from backend.db import schemas  # noqa: F401  确保模型已注册到 Base
        Base.metadata.create_all(bind=engine)
        logger.info("MySQL 表结构初始化完成")
        return True
    except Exception as exc:
        logger.warning("MySQL 不可用，跳过建表（演示模式使用 CSV/内存数据）: %s", exc)
        return False
