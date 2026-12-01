# -*- coding: utf-8 -*-
"""Core unit tests for enterprise-multi-agent-rag (zero external network/DB dependencies)."""

import os
import pytest

from src.api.schemas import AnswerResponse, ChatRequest, DocumentChunk, SourceRef
from src.core.config import ConfigManager
from src.guardrails.hallucination_guard import HallucinationGuard
from src.monitor.metrics_collector import MetricsCollector
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_rewrite.query_rewriter import QueryRewriter
from src.reranker.llm_reranker import LLMReranker
from src.retriever.bm25_retriever import BM25Retriever
from src.retriever.rrf_fusion import RRFFusion
from src.splitter.adaptive_splitter import AdaptiveSplitter


def test_config_manager_loads_yaml_and_env_defaults(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "qdrant")
    monkeypatch.setenv("QDRANT_HOST", "qdrant-test")
    cfg = ConfigManager()
    cfg.reload()

    assert cfg.vector_store_backend == "qdrant"
    assert cfg.qdrant_config["host"] == "qdrant-test"
    assert cfg.api_config["port"] == 8000
    assert cfg.retrieval_config["rrf_k"] == 60


def test_bm25_retriever_matches_model_codes_and_chinese_phrases():
    bm25 = BM25Retriever()
    corpus = [
        {"chunk_id": "c1", "content": "AV-4K200 会议摄像机支持 4K60Hz HDMI2.1 视频输出与 PoE 供电"},
        {"chunk_id": "c2", "content": "DSP-800 数字音频处理器内置回声消除 AEC 与 16 路输入"},
        {"chunk_id": "c3", "content": "安装支架尺寸为 240mm，支持壁装和吊装两种方式"},
    ]
    bm25.build_index(corpus)

    model_hits = bm25.search("AV-4K200 支持 HDMI2.1 吗", top_k=2)
    assert model_hits[0]["chunk_id"] == "c1"
    assert model_hits[0]["score"] > 0

    cn_hits = bm25.search("数字音频处理器回声消除", top_k=2)
    assert cn_hits[0]["chunk_id"] == "c2"
    assert cn_hits[0]["score"] > 0


def test_rrf_fusion_boosts_consensus_chunks():
    fusion = RRFFusion()
    vector_list = [
        {"chunk_id": "doc_a", "score": 0.95},
        {"chunk_id": "doc_b", "score": 0.90},
        {"chunk_id": "doc_c", "score": 0.85},
    ]
    bm25_list = [
        {"chunk_id": "doc_b", "score": 12.5},
        {"chunk_id": "doc_d", "score": 9.1},
        {"chunk_id": "doc_a", "score": 4.2},
    ]
    fused = fusion.fuse([vector_list, bm25_list])
    ids = [r["chunk_id"] for r in fused]

    # doc_b appears at rank 2 (vector) and rank 1 (bm25) => highest combined RRF score
    assert ids[0] == "doc_b"
    assert ids[1] == "doc_a"
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]
    assert len(fused) == 4


def test_adaptive_splitter_selects_strategies_and_preserves_metadata():
    splitter = AdaptiveSplitter()
    raw_docs = [
        {
            "doc_id": "spec_01",
            "content": "AV-4K200 | 分辨率: 4K60Hz | 接口: HDMI2.1, USB3.0 | 供电: PoE+",
            "source": "excel_row",
            "is_table": True,
            "product_model": "AV-4K200",
            "metadata": {"file_name": "specs.xlsx"},
        },
        {
            "doc_id": "manual_01",
            "content": "第一章 安装指南。" + ("详细部署步骤与网络调试说明。" * 150),
            "source": "pymupdf",
            "is_table": False,
            "page_num": 3,
            "metadata": {"file_name": "manual.pdf", "section_title": "安装指南"},
        },
    ]
    chunks = splitter.split(raw_docs, doc_type="auto")

    assert len(chunks) >= 3
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert chunks[0].metadata["strategy"] == "excel_row"
    assert chunks[0].product_model == "AV-4K200"
    assert any(c.metadata["strategy"] == "user_manual" for c in chunks)


def test_hallucination_guard_triggers_fallback_and_penalizes_unsourced():
    guard = HallucinationGuard()

    low_conf = AnswerResponse(
        answer="猜测功率大概是 500W",
        confidence=0.35,
        sources=[],
        intent_type="product_query",
    )
    guarded_low = guard.validate(low_conf, context_chunks=[])
    assert guarded_low.confidence == 0.0
    assert guarded_low.model_version == "v2.0-fallback"
    assert "暂无相关信息" in guarded_low.answer

    unsourced = AnswerResponse(
        answer="AV-4K200 支持 4K60Hz 视频采集并通过 HDMI2.1 输出。",
        confidence=0.90,
        sources=[],
        intent_type="product_query",
    )
    guarded_unsourced = guard.validate(unsourced, context_chunks=[])
    assert guarded_unsourced.confidence == pytest.approx(0.72, rel=1e-3)

    sourced = AnswerResponse(
        answer="AV-4K200 支持 4K60Hz 视频采集并通过 HDMI2.1 输出。",
        confidence=0.92,
        sources=[
            SourceRef(
                doc_id="spec_01",
                doc_name="specs.xlsx",
                snippet="AV-4K200 支持 4K60Hz HDMI2.1",
                relevance_score=0.93,
            )
        ],
        intent_type="product_query",
    )
    guarded_sourced = guard.validate(sourced, context_chunks=[{"doc_id": "spec_01"}])
    assert guarded_sourced.confidence == 0.92


def test_query_rewriter_extracts_entities_and_expands_synonyms():
    rewriter = QueryRewriter()
    entities = rewriter._extract_entities("AV-4K200 摄像头 HDMI2.1 输出 4K 花屏怎么排查")
    assert any("AV-4K200" in e for e in entities)
    assert any("4K" in e.upper() for e in entities)

    expanded = rewriter._expand_synonyms("4K 摄像头花屏")
    assert "摄像机" in expanded
    assert "画面异常" in expanded


def test_metrics_collector_tracks_p99_and_alerts():
    mc = MetricsCollector()
    for latency in [40, 55, 80, 120, 320]:
        mc.record_query(success=True, response_time_ms=latency)
    mc.record_feedback("good")
    mc.record_feedback("bad")

    snap = mc.get_metrics()
    assert snap["total_queries"] == 5
    assert snap["successful_queries"] == 5
    assert snap["p99_response_time_ms"] == 320
    assert snap["positive_feedback"] == 1
    assert snap["negative_feedback"] == 1

    alerts = mc.check_alerts()
    assert any(a["type"] == "response_time" for a in alerts)


def test_pipeline_build_context_includes_document_body_and_reranker_parses_scores():
    pipeline = RAGPipeline()
    ctx = pipeline._build_context(
        [
            {
                "metadata": {
                    "doc_name": "AV-4K200_Spec.pdf",
                    "page_num": 2,
                    "content_summary": "最大功耗 18W，支持 PoE+ 802.3at 供电。",
                }
            }
        ]
    )
    assert "AV-4K200_Spec.pdf" in ctx
    assert "页码:2" in ctx
    assert "最大功耗 18W" in ctx

    reranker = LLMReranker()
    scores = reranker._parse_scores("结果如下：[0.91, 1.5, -0.2]", expected_count=3)
    assert scores == [0.91, 1.0, 0.0]


def test_fastapi_routes_registered():
    from src.api.main import create_app

    app = create_app()
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/metrics" in paths
    assert "/api/v1/chat/ask" in paths
    assert "/api/v1/documents/upload" in paths
