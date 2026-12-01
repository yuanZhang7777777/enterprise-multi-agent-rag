# -*- coding: utf-8 -*-
"""
向量库抽象基类 - 定义统一接口，支持Milvus/Qdrant双引擎切换
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

from ..api.schemas import DocumentChunk


class BaseVectorStore(ABC):
    """向量存储抽象基类"""

    @abstractmethod
    async def initialize(self) -> None:
        """初始化连接和Collection"""
        pass

    @abstractmethod
    async def close(self) -> None:
        """关闭连接"""
        pass

    @abstractmethod
    async def insert(
        self,
        chunk_ids: List[str],
        vectors: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> bool:
        """插入向量数据"""
        pass

    @abstractmethod
    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """向量相似度检索"""
        pass

    @abstractmethod
    async def delete(self, chunk_ids: List[str]) -> bool:
        """删除指定ID的向量"""
        pass

    @abstractmethod
    async def count(self) -> int:
        """获取向量总数"""
        pass

    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        pass
