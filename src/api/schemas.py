# -*- coding: utf-8 -*-
"""
Pydantic数据模型定义 - 用于API请求/响应校验 + Outlines结构化输出
"""

from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, Field


# ==================== 请求模型 ====================

class ChatRequest(BaseModel):
    """聊天/问答请求"""
    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话ID（多轮对话）")
    top_k: int = Field(10, ge=1, le=50, description="返回结果数量")
    include_sources: bool = Field(True, description="是否包含来源引用")
    images: Optional[List[str]] = Field(None, description="上传的图片URL列表")


class DocumentUploadRequest(BaseModel):
    """文档上传请求"""
    file_name: str = Field(..., description="文件名")
    doc_type: str = Field(..., description="文档类型: spec/manual/bom/standard/sdk")
    product_models: Optional[List[str]] = Field(None, description="关联产品型号")
    product_category: Optional[str] = Field(None, description="产品类别")
    tags: Optional[List[str]] = Field(None, description="标签")


class FeedbackRequest(BaseModel):
    """用户反馈请求"""
    log_id: int = Field(..., description="查询日志ID")
    feedback: str = Field(..., pattern="^(good|bad|neutral)$", description="反馈类型")


# ==================== 响应模型（Outlines强制约束）====================

class SourceRef(BaseModel):
    """来源引用 - 每个答案的来源追溯"""
    doc_id: str = Field(..., description="文档唯一ID")
    doc_name: str = Field(..., description="文档名称")
    page_num: Optional[int] = Field(None, description="页码")
    chunk_index: Optional[int] = Field(None, description="Chunk索引")
    snippet: str = Field(..., description="引用原文片段")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="相关性得分")


class AnswerResponse(BaseModel):
    """标准答案输出格式 - Outlines/Pydantic双重约束"""
    answer: str = Field(..., description="答案正文")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度(0-1)")
    sources: List[SourceRef] = Field(default_factory=list, description="来源引用列表")
    intent_type: str = Field(..., description="识别的意图类型")
    model_version: str = Field(default="v2.0", description="模型版本")
    rewritten_query: Optional[str] = Field(None, description="改写后的Query")
    assumptions_made: Optional[List[str]] = Field(None, description="做出的假设(如型号推断)")
    response_time_ms: Optional[int] = Field(None, description="响应时间(ms)")


class ChatResponse(BaseModel):
    """聊天完整响应包装"""
    success: bool = True
    data: AnswerResponse
    message: str = "OK"


# ==================== 内部数据模型 ====================

class DocumentChunk(BaseModel):
    """文档切片 - 切分后的文本块"""
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    content_summary: Optional[str] = None
    page_num: Optional[int] = None
    section_title: Optional[str] = None
    product_model: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """检索结果"""
    chunk_id: str
    content: str
    score: float
    source_type: str  # vector/bm25/hybrid
    metadata: dict = Field(default_factory=dict)


class RerankResult(BaseModel):
    """重排序结果"""
    chunk_id: str
    content: str
    rerank_score: float
    original_score: float
    metadata: dict = Field(default_factory=dict)


class IntentResult(BaseModel):
    """意图识别结果"""
    intent_id: str
    intent_name: str
    confidence: float
    model_used: str  # roberta / llm_fallback


class QueryRewriteResult(BaseModel):
    """Query改写结果"""
    original_query: str
    rewritten_query: str
    entities_found: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    rewrite_applied: bool = False


# ==================== 健康检查 ====================

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str = "2.0.0"
    components: dict = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)


# ==================== 文档管理响应 ====================

class DocumentInfoResponse(BaseModel):
    """文档信息响应"""
    doc_id: str
    doc_name: str
    doc_type: str
    file_size: int
    page_count: int
    product_models: List[str]
    status: str
    created_at: datetime
    chunk_count: Optional[int] = None


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    total: int
    items: List[DocumentInfoResponse]
