# -*- coding: utf-8 -*-
"""
FastAPI应用主入口 - 创建App实例和注册路由
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import chat, document, health
from .schemas import HealthResponse


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from ..core.logger import setup_logger, logger
    from ..pipeline.rag_pipeline import rag_pipeline
    from ..core.cache import cache
    from ..core.database import db_manager

    setup_logger()
    logger.info("系统启动中...")
    await rag_pipeline.initialize()
    logger.info("系统启动完成")
    try:
        yield
    finally:
        logger.info("系统关闭中...")
        await rag_pipeline.close()
        await cache.close()
        await db_manager.close()
        logger.info("系统已关闭")


def create_app() -> FastAPI:
    """创建FastAPI应用实例"""
    app = FastAPI(
        title="B2B音视频硬件RAG知识库系统",
        description="企业级RAG智能问答平台 v2.0 | Milvus + Outlines + Query改写",
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS中间件
    api_cfg = {}
    try:
        from ..core.config import config
        api_cfg = config.api_config
    except Exception:
        pass

    app.add_middleware(
        CORSMiddleware,
        allow_origins=api_cfg.get("cors_origins", ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    app.include_router(chat.router)
    app.include_router(document.router)
    app.include_router(health.router)

    return app


app = create_app()
