# -*- coding: utf-8 -*-
"""
PostgreSQL数据库连接池管理
基于SQLAlchemy异步引擎 + 连接池
用于元数据存储：文档信息、Chunk元数据、会话历史、查询日志
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, String, Integer, BigInteger, Text, DateTime, JSON, ARRAY, Float
from sqlalchemy.sql import func

from .config import config


class Base(DeclarativeBase):
    """SQLAlchemy声明式基类"""
    pass


class DatabaseManager:
    """PostgreSQL连接池管理器（单例）"""

    _engine = None
    _session_factory = None
    _initialized = False

    @classmethod
    def initialize(cls) -> None:
        """初始化数据库连接池"""
        if cls._initialized:
            return

        pg_config = config.postgresql_config
        db_url = (
            f"postgresql+asyncpg://"
            f"{pg_config.get('username', 'postgres')}:"
            f"{pg_config.get('password', '')}@"
            f"{pg_config.get('host', 'localhost')}:"
            f"{pg_config.get('port', 5432)}/"
            f"{pg_config.get('database', 'rag_kb')}"
        )

        cls._engine = create_async_engine(
            db_url,
            pool_size=pg_config.get("pool_size", 20),
            max_overflow=pg_config.get("max_overflow", 10),
            pool_pre_ping=True,  # 连接前健康检查
            echo=pg_config.get("echo", False),
        )

        cls._session_factory = async_sessionmaker(
            bind=cls._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        cls._initialized = True

    @classmethod
    @asynccontextmanager
    async def get_session(cls) -> AsyncGenerator[AsyncSession, None]:
        """获取异步数据库会话（上下文管理器）"""
        if not cls._initialized:
            cls.initialize()
        session = cls._session_factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    @classmethod
    async def close(cls) -> None:
        """关闭连接池"""
        if cls._engine:
            await cls._engine.dispose()
            cls._initialized = False

    @classmethod
    async def create_tables(cls) -> None:
        """创建所有表结构"""
        if not cls._initialized:
            cls.initialize()
        async with cls._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)


# ==================== 数据模型定义 ====================

class DocInfo(Base):
    """文档主表 - 存储文档元数据"""
    __tablename__ = "doc_info"

    doc_id = Column(String(64), primary_key=True)
    doc_name = Column(String(256), nullable=False, index=True)
    doc_type = Column(String(32), nullable=False)  # spec/manual/bom/standard/sdk
    file_path = Column(String(512), nullable=False)
    file_size = Column(BigInteger, default=0)
    page_count = Column(Integer, default=0)
    product_models = Column(ARRAY(String), default=list)  # 关联产品型号列表
    product_category = Column(String(32))
    tags = Column(ARRAY(String), default=list)
    version = Column(String(16), default="v1.0")
    status = Column(String(16), default="active")  # active/archived/deleted
    created_by = Column(String(64))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ChunkMeta(Base):
    """Chunk元数据表 - 存储切分后的文本块元数据"""
    __tablename__ = "chunk_meta"

    chunk_id = Column(String(64), primary_key=True)
    doc_id = Column(String(64), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content_text = Column(Text)  # 原始文本内容
    content_summary = Column(String(512))  # 内容摘要
    page_num = Column(Integer)
    section_title = Column(String(256))
    product_model = Column(String(64), index=True)
    token_count = Column(Integer, default=0)
    embedding_status = Column(String(16), default="pending")  # pending/done/failed
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class UserSession(Base):
    """用户会话表"""
    __tablename__ = "user_session"

    session_id = Column(String(64), primary_key=True)
    user_id = Column(String(64), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    last_active = Column(DateTime(timezone=True), server_default=func.now())
    metadata_json = Column(JSON, default=dict)


class QueryLog(Base):
    """查询日志表 - 用于分析和优化"""
    __tablename__ = "query_log"

    log_id = Column(BigInteger, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True)
    original_query = Column(Text, nullable=False)
    rewritten_query = Column(Text)
    intent_type = Column(String(32), index=True)
    response_time_ms = Column(Integer)
    result_count = Column(Integer, default=0)
    confidence = Column(Float)
    user_feedback = Column(String(16))  # good/bad/neutral
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)


db_manager = DatabaseManager()
get_db_session = db_manager.get_session
