# -*- coding: utf-8 -*-
"""
Qdrant向量数据库封装 - Rust高性能、API友好（备用实现/学习对比）
可通过config.yaml中 vector_store.backend 切换到此实现
"""

from typing import List, Dict, Any, Optional
import time
import json
import numpy as np

from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams, PointStruct

from .base import BaseVectorStore
from ..core.logger import logger
from ..core.config import config


class QdrantStore(BaseVectorStore):
    """Qdrant向量存储实现（备用/学习用）"""

    def __init__(self):
        self.qdrant_config = config.qdrant_config
        self.client: Optional[QdrantClient] = None
        self.collection_name = self.qdrant_config.get("collection_name", "rag_documents")
        self.dimension = config.embedding_config.get("dimension", 1024)

    async def initialize(self) -> None:
        """初始化Qdrant连接并创建Collection"""
        try:
            host = self.qdrant_config.get("host", "localhost")
            port = self.qdrant_config.get("port", 6333)

            self.client = QdrantClient(host=host, port=port)

            # 创建Collection（如果不存在）
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]

            if self.collection_name not in collection_names:
                await self._create_collection()
                logger.info(f"Qdrant Collection创建成功: {self.collection_name}")
            else:
                logger.info(f"Qdrant Collection已存在: {self.collection_name}")

            info = self.client.get_collection(self.collection_name)
            logger.info(f"Qdrant初始化完成 | vectors_count={info.vectors_count}")

        except Exception as e:
            logger.error(f"Qdrant初始化失败: {e}")
            raise

    async def close(self) -> None:
        """关闭Qdrant连接"""
        if self.client:
            self.client.close()
            logger.info("Qdrant连接已关闭")

    async def _create_collection(self) -> None:
        """创建Collection Schema"""
        hnsw_cfg = self.qdrant_config.get("hnsw", {})

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorsConfig(
                size=self.dimension,
                distance=Distance.COSINE,
                hnsw_config=HnswConfigDiff(
                    m=hnsw_cfg.get("m", 32),
                    ef_construct=hnsw_cfg.get("ef_construct", 200),
                ),
            ),
        )

    async def insert(
        self,
        chunk_ids: List[str],
        vectors: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> bool:
        """批量插入向量数据"""
        if not chunk_ids:
            return True

        points = []
        for i, (cid, meta) in enumerate(zip(chunk_ids, metadatas)):
            point = PointStruct(
                id=cid,
                vector=vectors[i].tolist() if i < len(vectors) else [0.0] * self.dimension,
                payload={
                    "doc_id": meta.get("doc_id", ""),
                    "doc_name": meta.get("doc_name", "")[:256],
                    "doc_type": meta.get("doc_type", "unknown"),
                    "page_num": meta.get("page_num", 0) or 0,
                    "product_model": (meta.get("product_model") or "")[:64],
                    "product_category": (meta.get("product_category") or "")[:32],
                    "version": meta.get("version", "v1.0"),
                    "created_at": int(time.time()),
                    "content_summary": (meta.get("content_summary") or "")[:512],
                },
            )
            points.append(point)

        try:
            operation_info = self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
            logger.info(f"Qdrant upsert完成 | 操作ID={operation_info.operation_id} | 数量={len(points)}")
            return True
        except Exception as e:
            logger.error(f"Qdrant插入失败: {e}")
            return False

    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter_expr: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """向量相似度检索"""
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector.tolist(),
            limit=top_k,
            query_filter=filter_expr,
            with_payload=True,
        )

        return [
            {
                "chunk_id": str(hit.id),
                "score": float(hit.score),
                "metadata": hit.payload or {},
            }
            for hit in results[0] if results
        ]

    async def delete(self, chunk_ids: List[str]) -> bool:
        """删除指定ID的向量"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=chunk_ids),
            )
            return True
        except Exception as e:
            logger.error(f"Qdrant删除失败: {e}")
            return False

    async def count(self) -> int:
        """获取向量总数"""
        info = self.client.get_collection(self.collection_name)
        return info.vectors_count

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        status = {
            "backend": "qdrant",
            "connected": False,
            "collection": self.collection_name,
            "count": 0,
        }

        try:
            if self.client:
                collections = self.client.get_collections().collections
                status["connected"] = True
                status["collections"] = [c.name for c in collections]
                if self.collection_name in [c.name for c in collections]:
                    info = self.client.get_collection(self.collection_name)
                    status["count"] = info.vectors_count
        except Exception as e:
            status["error"] = str(e)

        return status
