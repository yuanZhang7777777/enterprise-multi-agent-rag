# -*- coding: utf-8 -*-
"""
混合检索器 - Milvus向量检索 + BM25关键词检索 + RRF融合
支持三路维度过滤：产品维度/技术维度/应用维度
"""

from typing import List, Dict, Optional
import numpy as np

from .bm25_retriever import BM25Retriever
from .rrf_fusion import RRFFusion
from ..vector_store.base import BaseVectorStore
from ..embedding.dashscope_embedding import DashScopeEmbedding
from ..core.logger import logger
from ..core.config import config


class HybridRetriever:
    """混合检索器"""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_service: DashScopeEmbedding,
    ):
        self.vector_store = vector_store
        self.embedding = embedding_service
        self.bm25 = BM25Retriever()
        self.rrf = RRFFusion()
        self.config = config.retrieval_config

    def set_bm25_corpus(self, documents: List[Dict]) -> None:
        """设置BM25语料库"""
        self.bm25.build_index(documents)

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        product_model: Optional[str] = None,
        product_category: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> List[Dict]:
        """
        混合检索主入口
        
        Args:
            query: 查询文本
            top_k: 返回数量
            product_model: 产品型号过滤
            product_category: 产品类别过滤
            doc_type: 文档类型过滤
        
        Returns:
            融合后的检索结果列表
        """
        logger.info(f"开始混合检索 | query={query[:50]}... | top_k={top_k}")

        # 1. 向量检索
        coarse_top_k = self.config.get("top_k_coarse", 50)
        query_vector = self.embedding.embed_query(query)
        filter_expr = self._build_filter(product_model, product_category, doc_type)

        vector_results = await self.vector_store.search(
            query_vector=query_vector,
            top_k=coarse_top_k,
            filter_expr=filter_expr,
        )

        # 2. BM25检索
        bm25_results = self.bm25.search(query, top_k=coarse_top_k)

        # 3. RRF融合
        fused = self.rrf.fuse([vector_results, bm25_results])

        # 4. 截取Top-K
        final_results = fused[:top_k]

        logger.info(f"混合检索完成 | 向量={len(vector_results)} | BM25={len(bm25_results)} | 融合={len(fused)} | 最终={len(final_results)}")
        return final_results

    def _build_filter(
        self,
        product_model: Optional[str],
        product_category: Optional[str],
        doc_type: Optional[str],
    ) -> Optional[str]:
        """构建Milvus标量过滤表达式"""
        conditions = []
        if product_model:
            conditions.append(f'product_model == "{product_model}"')
        if product_category:
            conditions.append(f'product_category == "{product_category}"')
        if doc_type:
            conditions.append(f'doc_type == "{doc_type}"')
        return " and ".join(conditions) if conditions else None
