# -*- coding: utf-8 -*-
# 耗时统计工具：用于校验单条推理 <= 50ms、页面 <= 300ms。
import time

from backend.utils.logger import get_logger

logger = get_logger("perf")


class Timer:
    """上下文计时器，退出时记录 elapsed 毫秒到 perf 日志。"""

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000.0
        logger.info(f"elapsed={self.ms:.2f}ms")
        return False
