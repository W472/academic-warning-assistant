# -*- coding: utf-8 -*-
# 统一日志：同时输出到文件与终端，避免重复添加 handler。
import logging

from backend.config import config

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def _configure_root() -> None:
    root = logging.getLogger()
    if getattr(root, "_sla_configured", False):
        return
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT)
    file_handler = logging.FileHandler(config.LOG_DIR / "app.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    root._sla_configured = True
    # 降低第三方库日志噪音
    for noisy in ("httpx", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_configure_root()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
