# -*- coding: utf-8 -*-
"""
日志系统 - 基于Loguru的高性能日志管理
支持控制台输出、文件轮转、异步写入
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

from .config import config


def setup_logger(
    log_level: Optional[str] = None,
    log_dir: Optional[str] = None,
    rotation: str = "50 MB",
    retention: str = "7 days",
    compression: str = "gz",
) -> None:
    """
    初始化Loguru日志系统
    
    Args:
        log_dir: 日志目录路径，默认使用配置中的logs_dir
        rotation: 日志轮转大小/时间
        retention: 日志保留时长
        compression: 压缩格式
    """
    # 移除默认handler
    logger.remove()

    level = log_level or config.get("monitoring.log_level", "INFO")
    logs_path = Path(log_dir or config.get("paths.logs_dir", "logs"))
    logs_path.mkdir(parents=True, exist_ok=True)

    # 控制台输出 - 彩色格式
    logger.add(
        sys.stdout,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level:<8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # 文件输出 - 按日期+大小轮转
    logger.add(
        logs_path / "rag_{time:YYYY-MM-DD}.log",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
        rotation=rotation,
        retention=retention,
        compression=compression,
        encoding="utf-8",
        enqueue=True,  # 异步写入，不阻塞主线程
    )

    # 错误日志单独记录
    logger.add(
        logs_path / "error_{time:YYYY-MM-DD}.log",
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
        rotation=rotation,
        retention=retention,
        compression=compression,
        encoding="utf-8",
        enqueue=True,
    )

    logger.info(f"日志系统初始化完成 | 级别={level} | 目录={logs_path}")


# 导出logger实例供其他模块使用
__all__ = ["logger", "setup_logger"]
