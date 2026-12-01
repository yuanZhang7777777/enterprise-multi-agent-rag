# -*- coding: utf-8 -*-
"""
聊天/对话API接口 - RAG问答主接口
"""

from fastapi import APIRouter, HTTPException

from ...pipeline.rag_pipeline import rag_pipeline
from ..schemas import ChatRequest, ChatResponse, FeedbackRequest
from ...monitor.metrics_collector import metrics_collector
from ...core.logger import logger

router = APIRouter(prefix="/api/v1/chat", tags=["对话问答"])


@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest):
    """
    RAG智能问答主接口
    
    - 支持自然语言查询产品参数、兼容性、安装、故障排查等
    - 自动Query改写、意图识别、混合检索
    - 返回带来源标注的结构化答案
    """
    try:
        response = await rag_pipeline.chat(request)
        return response
    except Exception as e:
        logger.error(f"问答接口异常: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """提交用户反馈（用于持续优化）"""
    metrics_collector.record_feedback(request.feedback)
    return {"status": "ok", "message": "反馈已记录"}
