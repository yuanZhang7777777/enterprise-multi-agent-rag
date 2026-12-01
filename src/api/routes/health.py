# -*- coding: utf-8 -*-
"""
健康检查API接口
"""

from fastapi import APIRouter

from ...pipeline.rag_pipeline import rag_pipeline
from ..schemas import HealthResponse

router = APIRouter(tags=["系统"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """系统健康检查 - 检查各组件状态"""
    return await rag_pipeline.health_check()


@router.get("/metrics")
async def get_metrics():
    """获取系统运行指标"""
    from ...monitor.metrics_collector import metrics_collector
    return metrics_collector.get_metrics()
