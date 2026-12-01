# -*- coding: utf-8 -*-
"""
Redis缓存封装 - 用于热点Query缓存、用户Session、限流保护等
"""

import json
import hashlib
from typing import Any, Optional

import redis.asyncio as redis

from .config import config


class CacheManager:
    """Redis缓存管理器（单例）"""

    _client: Optional[redis.Redis] = None
    _initialized = False

    @classmethod
    async def initialize(cls) -> None:
        """初始化Redis连接"""
        if cls._initialized:
            return

        rd_config = config.redis_config
        cls._client = redis.Redis(
            host=rd_config.get("host", "localhost"),
            port=rd_config.get("port", 6379),
            db=rd_config.get("db", 0),
            password=rd_config.get("password") or None,
            decode_responses=True,
        )
        # 测试连接
        await cls._client.ping()
        cls._initialized = True

    @classmethod
    async def close(cls) -> None:
        """关闭Redis连接"""
        if cls._client:
            await cls._client.aclose()
            cls._initialized = False

    @classmethod
    async def get(cls, key: str) -> Optional[Any]:
        """获取缓存值"""
        if not cls._initialized:
            await cls.initialize()
        value = await cls._client.get(key)
        if value is not None:
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return value
        return None

    @classmethod
    async def set(
        cls,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """设置缓存值"""
        if not cls._initialized:
            await cls.initialize()
        if ttl is None:
            ttl = config.redis_config.get("cache_ttl_seconds", 300)
        serialized = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
        return await cls._client.setex(key, ttl, serialized)

    @classmethod
    async def delete(cls, key: str) -> bool:
        """删除缓存键"""
        if not cls._initialized:
            await cls.initialize()
        return await cls._client.delete(key) > 0

    @classmethod
    async def exists(cls, key: str) -> bool:
        """检查键是否存在"""
        if not cls._initialized:
            await cls.initialize()
        return await cls._client.exists(key) > 0

    @classmethod
    def query_cache_key(cls, query: str) -> str:
        """生成Query缓存的Key（MD5哈希）"""
        query_hash = hashlib.md5(query.encode("utf-8")).hexdigest()
        return f"rag:query:{query_hash}"

    @classmethod
    async def get_cached_query(cls, query: str) -> Optional[Any]:
        """获取缓存的Query结果"""
        cache_key = cls.query_cache_key(query)
        return await cls.get(cache_key)

    @classmethod
    async def set_cached_query(cls, query: str, result: Any) -> bool:
        """缓存Query结果"""
        cache_key = cls.query_cache_key(query)
        return await cls.set(cache_key, result)

    @classmethod
    async def rate_limit_check(
        cls,
        identifier: str,
        limit: Optional[int] = None,
        window_seconds: int = 60,
    ) -> tuple[bool, int]:
        """
        限流检查（滑动窗口）
        
        Returns:
            (是否允许请求, 当前窗口内请求数)
        """
        if not cls._initialized:
            await cls.initialize()
        
        qps_limit = limit or config.redis_config.get("rate_limit_qps", 600)
        key = f"ratelimit:{identifier}"
        
        current = await cls._client.incr(key)
        if current == 1:
            await cls._client.expire(key, window_seconds)
        
        allowed = current <= qps_limit
        return allowed, current


cache = CacheManager()
