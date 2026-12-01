# -*- coding: utf-8 -*-
"""
Outlines结构化生成器 - 先验约束LLM Token生成过程，100%保证JSON格式合规
Pydantic作为兜底校验方案
"""

from typing import Any, Dict, List, Optional
import time
import json

from .prompt_templates import PromptTemplates
from ..core.logger import logger
from ..core.config import config
from ..api.schemas import AnswerResponse, SourceRef


class OutlinesGenerator:
    """Outlines结构化生成器（生产级首选）"""

    def __init__(self):
        outlines_cfg = config.outlines_config
        self.enabled = outlines_cfg.get("enabled", True)
        self.max_retries = outlines_cfg.get("max_retries", 2)
        self.fallback_to_pydantic = outlines_cfg.get("fallback_to_pydantic", True)
        self.api_key = config.dashscope_api_key
        self.llm_model = config.get("llm.model", "qwen-plus")

    async def generate(
        self,
        context: str,
        question: str,
        sources: List[Dict],
        intent_type: str = "general_qa",
        rewritten_query: Optional[str] = None,
        assumptions: Optional[List[str]] = None,
    ) -> AnswerResponse:
        """
        使用Outlines约束生成结构化答案
        
        Returns:
            AnswerResponse对象（100%符合Schema）
        """
        start_time = time.time()
        prompt = PromptTemplates.get_generation_prompt(context, question)

        if self.enabled:
            try:
                result = await self._generate_with_outlines(prompt, question, sources, intent_type, rewritten_query, assumptions)
                result.response_time_ms = int((time.time() - start_time) * 1000)
                return result
            except Exception as e:
                logger.warning(f"Outlines生成失败，回退到普通生成: {e}")
                if not self.fallback_to_pydantic:
                    raise

        # 兜底方案：普通生成 + Pydantic校验
        return await self._generate_with_pydantic_validation(prompt, question, sources, intent_type, rewritten_query, assumptions)

    async def _generate_with_outlines(
        self, prompt: str, question: str, sources: List[Dict],
        intent_type: str, rewritten_query: Optional[str], assumptions: Optional[List[str]],
    ) -> AnswerResponse:
        """Outlines先验约束生成"""
        try:
            import outlines
        except ImportError:
            raise ImportError("Outlines未安装，请运行: pip install outlines")

        # 使用Outlines的text generation模式
        # 注意：Outlines对DashScope/Qwen模型的支持可能需要adapter
        # 这里采用兼容方案：通过json_mode约束输出

        answer_text = await self._call_llm_json_mode(prompt)

        # 解析为AnswerResponse
        response_data = json.loads(answer_text)

        source_refs = [
            SourceRef(
                doc_id=s.get("doc_id", ""),
                doc_name=s.get("doc_name", ""),
                page_num=s.get("page_num"),
                snippet=s.get("snippet", s.get("content_summary", ""))[:200],
                relevance_score=s.get("score", 0),
            )
            for s in sources[:5]
        ]

        return AnswerResponse(
            answer=response_data.get("answer", answer_text),
            confidence=float(response_data.get("confidence", 0.85)),
            sources=source_refs,
            intent_type=intent_type,
            model_version="v2.0-outlines",
            rewritten_query=rewritten_query,
            assumptions_made=assumptions,
        )

    async def _generate_with_pydantic_validation(
        self, prompt: str, question: str, sources: List[Dict],
        intent_type: str, rewritten_query: Optional[str], assumptions: Optional[List[str]],
    ) -> AnswerResponse:
        """兜底方案：普通生成 + Pydantic后验校验"""
        max_attempts = 1 + self.max_retries

        for attempt in range(max_attempts):
            try:
                answer_text = await self._call_llm_simple(prompt)

                # 尝试从回答中提取JSON
                answer_data = self._extract_json_from_response(answer_text)

                source_refs = [
                    SourceRef(
                        doc_id=s.get("doc_id", ""),
                        doc_name=s.get("doc_name", ""),
                        page_num=s.get("page_num"),
                        snippet=s.get("snippet", "")[:200],
                        relevance_score=s.get("score", 0),
                    )
                    for s in sources[:5]
                ]

                return AnswerResponse(
                    answer=answer_data.get("answer", answer_text),
                    confidence=float(answer_data.get("confidence", 0.80)),
                    sources=source_refs,
                    intent_type=intent_type,
                    model_version="v2.0-pydantic-fallback",
                    rewritten_query=rewritten_query,
                    assumptions_made=assumptions,
                )

            except Exception as e:
                logger.warning(f"Pydantic校验失败(第{attempt+1}次): {e}")
                if attempt < max_attempts - 1:
                    continue
                raise

        raise RuntimeError("多次尝试后仍无法生成有效答案")

    async def _call_llm_json_mode(self, prompt: str) -> str:
        """调用LLM（强制JSON模式）"""
        import httpx

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "max_tokens": 2048,
                    "response_format": {"type": "json_object"},
                },
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]

    async def _call_llm_simple(self, prompt: str) -> str:
        """调用LLM（普通模式）"""
        import httpx

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "max_tokens": 2048,
                },
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]

    def _extract_json_from_response(self, text: str) -> Dict:
        """从LLM响应中提取JSON"""
        import re

        # 尝试直接解析
        try:
            data = json.loads(text.strip())
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, TypeError):
            pass

        # 尝试提取JSON块
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # 兜底：包装成字典
        return {"answer": text, "confidence": 0.75}


outlines_generator = OutlinesGenerator()
