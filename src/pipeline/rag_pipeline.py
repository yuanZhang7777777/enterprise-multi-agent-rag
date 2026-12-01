# -*- coding: utf-8 -*-
"""
RAG全流程Pipeline编排 - 串联所有模块的端到端执行链路
用户提问 → Query预处理 → Query改写 → 意图识别 → 混合检索 → RRF融合 
→ 重排序 → 上下文拼接 → Outlines生成 → 防幻觉校验 → 返回答案
"""

import time
import uuid
from typing import List, Dict, Optional

from ..data_loader.document_loader import document_loader
from ..splitter.adaptive_splitter import adaptive_splitter
from ..embedding.dashscope_embedding import embedding_service
from ..vector_store.base import BaseVectorStore
from ..retriever.hybrid_retriever import HybridRetriever
from ..retriever.bm25_retriever import BM25Retriever
from ..reranker.llm_reranker import LLMReranker
from ..generator.outlines_generator import outlines_generator
from ..query_rewrite.query_rewriter import query_rewriter
from ..intent.intent_router import intent_router
from ..guardrails.hallucination_guard import hallucination_guard
from ..monitor.metrics_collector import metrics_collector
from ..core.logger import logger
from ..core.config import config
from ..api.schemas import (
    ChatRequest,
    ChatResponse,
    AnswerResponse,
    HealthResponse,
)


class RAGPipeline:
    """RAG全流程Pipeline"""

    def __init__(self):
        self.vector_store: Optional[BaseVectorStore] = None
        self.retriever: Optional[HybridRetriever] = None
        self.reranker: Optional[LLMReranker] = None
        self._initialized = False

    async def initialize(self) -> None:
        """初始化Pipeline所有组件"""
        if self._initialized:
            return

        logger.info("========== 初始化RAG Pipeline ==========")

        # 1. 初始化向量库（按配置延迟加载对应后端依赖）
        backend = config.vector_store_backend
        if backend == "milvus":
            from ..vector_store.milvus_store import MilvusStore
            store = MilvusStore()
        elif backend == "qdrant":
            from ..vector_store.qdrant_store import QdrantStore
            store = QdrantStore()
        else:
            raise ValueError(f"不支持的向量库后端: {backend}")

        await store.initialize()
        self.vector_store = store

        # 2. 初始化检索器
        self.retriever = HybridRetriever(
            vector_store=store,
            embedding_service=embedding_service,
        )

        # 3. 初始化重排序器
        self.reranker = LLMReranker()

        self._initialized = True
        logger.info("========== RAG Pipeline初始化完成 ==========")

    async def close(self) -> None:
        """关闭Pipeline"""
        if self.vector_store:
            await self.vector_store.close()
        self._initialized = False

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """
        对话主入口 - 完整RAG流程
        
        Args:
            request: 聊天请求
            
        Returns:
            ChatResponse包含结构化答案
        """
        start_time = time.time()
        session_id = request.session_id or str(uuid.uuid4())[:16]

        try:
            # [Step 1] Query预处理
            query = request.query.strip()

            # [Step 2] Query智能改写
            rewrite_result = await query_rewriter.rewrite(query)
            effective_query = rewrite_result.rewritten_query
            logger.info(f"Query改写 | 原始={query[:50]}... | 改写={effective_query[:50]}...")

            # [Step 3] 意图识别
            intent_result = await intent_router.classify(effective_query)
            logger.info(f"意图识别 | 类型={intent_result.intent_name}({intent_result.intent_id})")

            # [Step 4] 混合检索
            retrieval_results = await self.retriever.retrieve(
                query=effective_query,
                top_k=request.top_k or 10,
            )

            if not retrieval_results:
                return ChatResponse(
                    success=True,
                    data=AnswerResponse(
                        answer="抱歉，未找到相关信息。请尝试使用更具体的关键词或联系技术支持。",
                        confidence=0.0,
                        sources=[],
                        intent_type=intent_result.intent_id,
                        rewritten_query=effective_query,
                    ),
                )

            # [Step 5] LLM重排序 (Top50→Top10)
            reranked_results = await self.reranker.rerank(
                candidates=retrieval_results,
                query=effective_query,
            )

            # [Step 6] 上下文拼接
            context_text = self._build_context(reranked_results)
            sources_for_answer = [
                {
                    "doc_id": r.get("metadata", {}).get("doc_id", ""),
                    "doc_name": r.get("metadata", {}).get("doc_name", ""),
                    "page_num": r.get("metadata", {}).get("page_num"),
                    "snippet": r.get("metadata", {}).get("content_summary", "")[:200],
                    "score": r.get("final_score", r.get("rrf_score", r.get("score", 0))),
                }
                for r in reranked_results[:10]
            ]

            # [Step 7-9] Outlines生成 + 防幻觉校验
            answer_response = await outlines_generator.generate(
                context=context_text,
                question=query,
                sources=sources_for_answer,
                intent_type=intent_result.intent_id,
                rewritten_query=effective_query if rewrite_result.rewrite_applied else None,
                assumptions=rewrite_result.assumptions,
            )

            # 防幻觉校验
            answer_response = hallucination_guard.validate(
                answer_response,
                context_chunks=[r.get("metadata", {}) for r in reranked_results],
            )

            response_time_ms = int((time.time() - start_time) * 1000)

            # 记录指标
            metrics_collector.record_query(success=True, response_time_ms=response_time_ms)

            return ChatResponse(
                success=True,
                data=answer_response,
            )

        except Exception as e:
            logger.error(f"Pipeline执行失败: {e}", exc_info=True)
            metrics_collector.record_query(success=False, response_time_ms=int((time.time()-start_time)*1000))

            return ChatResponse(
                success=False,
                data=AnswerResponse(
                    answer=f"系统繁忙，请稍后重试。错误信息: {str(e)}",
                    confidence=0.0,
                    sources=[],
                    intent_type="error",
                ),
            )

    async def ingest_document(self, file_path: str, doc_type: str, **kwargs) -> Dict:
        """
        文档入库Pipeline：解析 → 切分 → 向量化 → 存入Milvus
        
        Returns:
            入库结果统计
        """
        start_time = time.time()
        logger.info(f"开始文档入库: {file_path}")

        # 1. 解析文档
        raw_docs = document_loader.load(file_path)
        if not raw_docs:
            return {"status": "error", "message": "文档解析无内容"}

        # 补充元数据
        for doc in raw_docs:
            doc["metadata"]["doc_type"] = doc_type
            doc["metadata"].update(kwargs)

        # 2. 文档切分
        chunks = adaptive_splitter.split(raw_docs, doc_type=doc_type)

        if not chunks:
            return {"status": "error", "message": "切分后无内容块"}

        # 3. 向量化
        texts = [chunk.content for chunk in chunks]
        vectors = embedding_service.embed_texts(texts)

        # 4. 存入向量库
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [
            {
                "doc_id": chunk.doc_id,
                "doc_name": chunk.metadata.get("file_name", ""),
                "doc_type": chunk.metadata.get("doc_type", "unknown"),
                "page_num": chunk.page_num,
                "product_model": chunk.product_model,
                "product_category": chunk.metadata.get("product_category"),
                "content_summary": chunk.content_summary,
            }
            for chunk in chunks
        ]

        success = await self.vector_store.insert(chunk_ids, vectors, metadatas)

        elapsed = int((time.time() - start_time) * 1000)
        result = {
            "status": "success" if success else "partial",
            "file_path": file_path,
            "doc_type": doc_type,
            "chunks_count": len(chunks),
            "vector_dim": vectors.shape[1] if len(vectors) > 0 else 0,
            "elapsed_ms": elapsed,
        }

        logger.info(f"文档入库完成 | {result}")
        return result

    async def health_check(self) -> HealthResponse:
        """健康检查"""
        components = {}

        # 向量库健康
        if self.vector_store:
            vs_health = await self.vector_store.health_check()
            components["vector_store"] = vs_health

        # Embedding服务
        try:
            test_vec = embedding_service.embed_query("health_check")
            components["embedding"] = {"status": "ok", "dimension": len(test_vec)}
        except Exception as e:
            components["embedding"] = {"status": "error", "message": str(e)}

        metrics = metrics_collector.get_metrics()

        return HealthResponse(
            status="healthy" if all(c.get("status") != "error" for c in components.values()) else "degraded",
            version="2.0.0",
            components=components,
        )

    def _build_context(self, results: List[Dict], max_chars: int = 6000) -> str:
        """构建LLM上下文文本"""
        parts = []
        total_chars = 0

        for i, r in enumerate(results):
            content = r.get("metadata", {}).get("content_summary", "")
            if not content:
                continue

            snippet = (
                f"[文档{i+1}](来源:{r.get('metadata', {}).get('doc_name', '')} "
                f"页码:{r.get('metadata', {}).get('page_num', '?')})\n{content}\n"
            )

            if total_chars + len(snippet) > max_chars:
                break

            parts.append(snippet)
            total_chars += len(snippet)

        return "\n---\n".join(parts)


# 全局Pipeline单例
rag_pipeline = RAGPipeline()
