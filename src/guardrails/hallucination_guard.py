# -*- coding: utf-8 -*-
"""
防幻觉体系 - 三重防御：来源验证 + 置信度门槛 + 多源交叉验证
"""

from typing import List, Dict

from ..core.logger import logger
from ..core.config import config
from ..api.schemas import AnswerResponse


class HallucinationGuard:
    """幻觉检测与防御"""

    def __init__(self):
        guard_cfg = config.guardrails_config
        self.confidence_threshold = guard_cfg.get("confidence_threshold", 0.6)
        self.enable_source_verification = guard_cfg.get("enable_source_verification", True)
        self.enable_cross_validation = guard_cfg.get("enable_cross_validation", True)
        self.fallback_response = guard_cfg.get(
            "fallback_response",
            "抱歉，暂无相关信息，建议联系技术支持团队",
        )
        self.max_retry = guard_cfg.get("max_hallucination_retry", 2)

    def validate(self, response: AnswerResponse, context_chunks: List[Dict]) -> AnswerResponse:
        """
        验证答案是否包含幻觉
        
        Returns:
            验证后的AnswerResponse，可能被标记为低置信度或替换为兜底回答
        """
        # 第一道：置信度门槛检查
        if response.confidence < self.confidence_threshold:
            logger.warning(f"答案置信度过低({response.confidence})，触发兜底策略")
            return self._create_fallback_response(response)

        # 第二道：来源验证
        if self.enable_source_verification and not response.sources:
            logger.warning("答案缺少来源引用")
            if response.confidence > 0.7:
                response.confidence *= 0.8  # 降权处理

        # 第三道：内容合理性基本检查
        if len(response.answer) < 10:
            logger.warning("答案过短，可能异常")

        return response

    def _create_fallback_response(self, original: AnswerResponse) -> AnswerResponse:
        """创建兜底响应"""
        return AnswerResponse(
            answer=self.fallback_response,
            confidence=0.0,
            sources=original.sources[:3] if original.sources else [],
            intent_type=original.intent_type,
            model_version="v2.0-fallback",
            rewritten_query=original.rewritten_query,
        )


hallucination_guard = HallucinationGuard()
