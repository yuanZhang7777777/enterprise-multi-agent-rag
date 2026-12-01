# -*- coding: utf-8 -*-
"""
意图识别路由 - Roberta轻量模型(主) + 通义千问零样本分类(备)
双层调度方案：简单意图毫秒级响应，复杂/边缘场景LLM兜底
"""

from typing import List, Dict, Optional
import httpx
import json

from ..core.logger import logger
from ..core.config import config
from ..api.schemas import IntentResult


class IntentRouter:
    """意图识别路由器"""

    def __init__(self):
        intent_cfg = config.intent_config
        self.primary_model = intent_cfg.get("primary_model", "roberta")
        self.fallback_model = intent_cfg.get("fallback_model", "qwen-plus")
        self.threshold = intent_cfg.get("confidence_threshold", 0.6)
        self.api_key = config.dashscope_api_key
        self.intents = intent_cfg.get("intents", [])

    async def classify(self, query: str) -> IntentResult:
        """
        意图识别主入口
        
        Returns:
            IntentResult
        """
        # 第一层：尝试Roberta轻量模型（快速路径）
        primary_result = await self._classify_with_primary(query)
        
        if primary_result and primary_result.confidence >= self.threshold:
            logger.info(f"意图识别成功 | 意图={primary_result.intent_name} | 置信度={primary_result.confidence:.2f} | 模型={self.primary_model}")
            return primary_result

        # 第二层：通义千问零样本兜底
        fallback_result = await self._classify_with_fallback(query)
        logger.info(f"意图识别(兜底) | 意图={fallback_result.intent_name} | 置信度={fallback_result.confidence:.2f} | 模型={self.fallback_model}")
        return fallback_result

    async def _classify_with_primary(self, query: str) -> Optional[IntentResult]:
        """第一层：Roberta轻量分类"""
        # TODO: 加载本地Roberta模型进行推理
        # 当前先返回None走LLM兜底路径
        return None

    async def _classify_with_fallback(self, query: str) -> IntentResult:
        """第二层：通义千问零样本分类"""
        intent_list_str = "\n".join([
            f"- {i['id']}: {i['name']} - {i['description']}"
            for i in self.intents
        ])

        prompt = f"""你是一个意图分类器。判断以下用户查询最可能的意图类型。

可选意图：
{intent_list_str}

用户查询: {query}

只输出意图ID，不要其他内容。例如: product_query"""

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.fallback_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "max_tokens": 32,
                    },
                )
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"].strip()

                # 匹配意图ID
                intent_id = "general_qa"
                for i in self.intents:
                    if i["id"] in content.lower() or i["name"] in content:
                        intent_id = i["id"]
                        break

                intent_name = next(
                    (i["name"] for i in self.intents if i["id"] == intent_id),
                    "通用问答",
                )

                return IntentResult(
                    intent_id=intent_id,
                    intent_name=intent_name,
                    confidence=0.75,  # LLM零样本默认中等置信度
                    model_used=self.fallback_model,
                )

        except Exception as e:
            logger.error(f"意图识别失败: {e}")
            return IntentResult(
                intent_id="general_qa",
                intent_name="通用问答",
                confidence=0.5,
                model_used="error_fallback",
            )


intent_router = IntentRouter()
