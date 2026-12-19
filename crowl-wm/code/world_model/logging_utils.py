"""统一日志模块（Unified Logger）。

设计目标（用户硬性要求）：
- 每个功能 / 模块都通过本模块输出详细日志（启动 / 停止 / 调用 / 报错）。
- 同时输出到控制台与 logs/ 目录下的日志文件，带时间戳与模块名。
- 全局单例，任何模块 import 后直接用 `from logging_utils import log`。

用法：
    from logging_utils import log
    log.start("WorldModel")
    log.call("encode", batch=16, resolution=24)
    log.error(e)
    log.stop("WorldModel")
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Optional

# 日志目录相对项目根（尽量使用相对路径，保证项目可迁移）
_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
os.makedirs(_LOG_DIR, exist_ok=True)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class UnifiedLogger:
    """全局单例日志器，封装 start/stop/call/error 语义。"""

    _instance: Optional["UnifiedLogger"] = None

    def __new__(cls) -> "UnifiedLogger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self) -> None:
        self._module_stack: list[str] = []
        self._logger = logging.getLogger("wm_unified")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False
        if not self._logger.handlers:
            # 控制台 handler
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(logging.INFO)
            ch.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
                                              datefmt="%H:%M:%S"))
            self._logger.addHandler(ch)
            # 文件 handler（带日期，便于回溯）
            date_str = datetime.now().strftime("%Y-%m-%d")
            fh = logging.FileHandler(os.path.join(_LOG_DIR, f"wm_{date_str}.log"),
                                     encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
                                              datefmt="%Y-%m-%d %H:%M:%S"))
            self._logger.addHandler(fh)
        self.info("UnifiedLogger", "initialized", log_dir=_LOG_DIR)

    # ---- 语义化接口 ----
    def start(self, module: str, **ctx: Any) -> None:
        self._module_stack.append(module)
        self.info(module, "START", **ctx)

    def stop(self, module: str, **ctx: Any) -> None:
        self.info(module, "STOP", **ctx)
        if self._module_stack and self._module_stack[-1] == module:
            self._module_stack.pop()

    def call(self, name: str, **ctx: Any) -> None:
        self.debug(self._cur(), f"CALL::{name}", **ctx)

    def info(self, module: str, msg: str, **ctx: Any) -> None:
        self._logger.info(self._fmt(module, msg, ctx))

    def debug(self, module: str, msg: str, **ctx: Any) -> None:
        self._logger.debug(self._fmt(module, msg, ctx))

    def warn(self, module: str, msg: str, **ctx: Any) -> None:
        self._logger.warning(self._fmt(module, msg, ctx))

    def error(self, exc: Exception, module: Optional[str] = None, **ctx: Any) -> None:
        m = module or self._cur()
        self._logger.error(self._fmt(m, f"ERROR::{type(exc).__name__}: {exc}", ctx))

    def _cur(self) -> str:
        return self._module_stack[-1] if self._module_stack else "root"

    @staticmethod
    def _fmt(module: str, msg: str, ctx: dict) -> str:
        if ctx:
            kv = " ".join(f"{k}={v}" for k, v in ctx.items())
            return f"[{module}] {msg} | {kv}"
        return f"[{module}] {msg}"


# 全局单例
log = UnifiedLogger()


def logged(name: str) -> Callable:
    """装饰器：为函数调用自动打印 call / error 日志。"""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            log.call(name, n_args=len(args), n_kwargs=len(kwargs))
            try:
                return fn(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                log.error(e, module=name)
                raise
        return wrapper
    return decorator


if __name__ == "__main__":
    log.start("Demo")
    log.call("do_something", x=1)
    log.info("Demo", "running smoke")
    log.stop("Demo")
