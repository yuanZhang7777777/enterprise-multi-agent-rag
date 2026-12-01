# -*- coding: utf-8 -*-
"""
Milvus向量数据库封装 - 企业级生产环境主力向量库
支持HNSW索引、分布式分片、标量字段过滤、WAL持久化
"""

from typing import List, Dict, Any, Optional
import time
import numpy as np

from pymilvus import (
    MilvusClient,
    DataType,
    CollectionSchema,
    FieldSchema,
    utility,
)

from .base import BaseVectorStore
from ..core.logger import logger
from ..core.config import config


class MilvusStore(BaseVectorStore):
    """Milvus向量存储实现（企业级生产环境）"""

    def __init__(self):
        self.config = config.milvus_config
        self.client: Optional[MilvusClient] = None
        self.collection_name = self.config.get("collection_name", "rag_documents")
        self.dimension = config.embedding_config.get("dimension", 1024)

    async def initialize(self) -> None:
        """初始化Milvus连接并创建Collection"""
        try:
            host = self.config.get("host", "localhost")
            port = self.config.get("port", 19530)

            self.client = MilvusClient(uri=f"http://{host}:{port}")

            # 创建Collection（如果不存在）
            if not self.client.has_collection(self.collection_name):
                await self._create_collection()
                logger.info(f"Milvus Collection创建成功: {self.collection_name}")
            else:
                logger.info(f"Milvus Collection已存在: {self.collection_name}")

            health = await self.health_check()
            logger.info(f"Milvus初始化完成 | {health}")

        except Exception as e:
            logger.error(f"Milvus初始化失败: {e}")
            raise

    async def close(self) -> None:
        """关闭Milvus连接"""
        if self.client:
            self.client.close()
            logger.info("Milvus连接已关闭")

    async def _create_collection(self) -> None:
        """创建Collection Schema"""
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            # 文档元数据
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="doc_name", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=32),
            FieldSchema(name="page_num", dtype=DataType.INT64),
            # 产品维度
            FieldSchema(name="product_model", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="product_category", dtype=DataType.VARCHAR, max_length=32),
            # 版本与时效
            FieldSchema(name="version", dtype=DataType.VARCHAR, max_length=16),
            FieldSchema(name="created_at", dtype=DataType.INT64),
            # 内容摘要
            FieldSchema(name="content_summary", dtype=DataType.VARCHAR, max_length=512),
        ]

        schema = CollectionSchema(fields=fields, description="RAG文档向量库")
        index_params = self.client.prepare_index_params()

        # HNSW索引配置
        hnsw_cfg = self.config.get("hnsw", {})
        index_params.add_index(
            field_name="vector",
            index_type="HNSW",
            metric_type=self.config.get("metric_type", "COSINE"),
            params={
                "M": hnsw_cfg.get("M", 32),
                "efConstruction": hnsw_cfg.get("efConstruction", 200),
            },
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        # 加载到内存
        self.client.load_collection(self.collection_name)

    async def insert(
        self,
        chunk_ids: List[str],
        vectors: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> bool:
        """批量插入向量数据"""
        if not chunk_ids:
            return True

        data = [{"id": cid} for cid in chunk_ids]

        for i, meta in enumerate(metadatas):
            data[i]["vector"] = vectors[i].tolist() if i < len(vectors) else [0.0] * self.dimension
            data[i]["doc_id"] = meta.get("doc_id", "")
            data[i]["doc_name"] = meta.get("doc_name", "")[:256]
            data[i]["doc_type"] = meta.get("doc_type", "unknown")[:32]
            data[i]["page_num"] = meta.get("page_num", 0) or 0
            data[i]["product_model"] = (meta.get("product_model") or "")[:64]
            data[i]["product_category"] = (meta.get("product_category") or "")[:32]
            data[i]["version"] = meta.get("version", "v1.0")[:16]
            data[i]["created_at"] = int(time.time())
            data[i]["content_summary"] = (meta.get("content_summary") or "")[:512]

        try:
            self.client.insert(collection_name=self.collection_name, data=data)
            return True
        except Exception as e:
            logger.error(f"Milvus插入失败: {e}")
            return False

    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """HNSW向量相似度检索"""
        search_params = {"metric_type": "COSINE", "params": {"ef": self.config.get("hnsw.efSearch", 100)}}

        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector.tolist()],
            limit=top_k,
            output_fields=[
                "id", "doc_id", "doc_name", "doc_type", "page_num",
                "product_model", "product_category", "content_summary",
            ],
            search_params=search_params,
            filter=filter_expr,
        )[0]

        return [
            {
                "chunk_id": hit["entity"]["id"],
                "score": float(hit["distance"]),
                "metadata": hit["entity"],
            }
            for hit in results
        ]

    async def delete(self, chunk_ids: List[str]) -> bool:
        """删除指定ID的向量"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                filter=f"id in {json.dumps(chunk_ids)}",
            )
            return True
        except Exception as e:
            logger.error(f"Milvus删除失败: {e}")
            return False

    async def count(self) -> int:
        """获取向量总数"""
        stats = self.client.get_collection_stats(self.collection_name)
        return stats.get("row_count", 0)

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        status = {
            "backend": "milvus",
            "connected": False,
            "collection": self.collection_name,
            "count": 0,
        }

        try:
            if self.client:
                status["connected"] = True
                status["count"] = await self.count()
                collections = self.client.list_collections()
                status["collections"] = collections
        except Exception as e:
            status["error"] = str(e)

        return status
