# -*- coding: utf-8 -*-
"""
LLM重排序器 - 两层架构: 粗排(Top50) + LLM精排(Top10)
Query Attention机制: 仅做相关性打分，不生成冗余Token
"""

from typing import List, Dict
import json
import time

import httpx

from ..core.logger import logger
from ..core.config import config


class LLMReranker:
    """LLM重排序器"""

    def __init__(self):
        rerank_cfg = config.reranker_config
        self.coarse_top_k = rerank_cfg.get("coarse_top_k", 50)
        self.fine_top_k = rerank_cfg.get("fine_top_k", 10)
        self.score_weights = rerank_cfg.get("score_weights", {
            "vector_similarity": 0.3,
            "semantic_relevance": 0.7,
        })
        self.api_key = config.dashscope_api_key
        self.model = rerank_cfg.get("llm_model", "qwen-plus")

    async def rerank(self, candidates: List[Dict], query: str) -> List[Dict]:
        """
        LLM重排序
        
        Args:
            candidates: 候选文档列表 [{"chunk_id": "xxx", "content": ..., "score": ..., "metadata": {...}}, ...]
            query: 用户查询
        
        Returns:
            重排序后的结果列表
        """
        if not candidates or len(candidates) <= self.fine_top_k:
            return candidates

        start_time = time.time()

        # 第一层：粗排（基于已有分数筛选Top50）
        coarse_candidates = candidates[:self.coarse_top_k]

        # 第二层：LLM精排打分
        scored_candidates = await self._llm_score(coarse_candidates, query)

        # 加权计算最终分数
        for item in scored_candidates:
            vec_score = item.get("score", 0)
            llm_score = item.get("llm_score", 0)
            w_vec = self.score_weights.get("vector_similarity", 0.3)
            w_llm = self.score_weights.get("semantic_relevance", 0.7)
            item["final_score"] = round(vec_score * w_vec + llm_score * w_llm, 6)

        # 按最终分数降序排列
        scored_candidates.sort(key=lambda x: x.get("final_score", 0), reverse=True)

        # 截取Top-K
        final_results = scored_candidates[:self.fine_top_k]

        elapsed_ms = int((time.time() - start_time) * 1000)
        logger.info(f"LLM重排序完成 | 候选={len(candidates)} → 精排={len(final_results)} | 耗时={elapsed_ms}ms")

        return final_results

    async def _llm_score(
        self, candidates: List[Dict], query: str
    ) -> List[Dict]:
        """调用LLM进行相关性打分（Query Attention方式）"""
        prompt_parts = [
            "你是一个相关性评分专家。请对以下每个文档片段与用户查询的相关性进行打分。",
            f"用户查询: {query}",
            "\n请对以下文档逐一评分(0-1分)，只返回JSON数组格式:",
        ]

        for i, item in enumerate(candidates):
            content = item.get("content", "")[:500]
            prompt_parts.append(f"\n[{i}] {content}")

        prompt_parts.append("\n\n输出格式示例: [0.85, 0.72, 0.91, ...]")

        full_prompt = "\n".join(prompt_parts)

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": full_prompt}],
                        "temperature": 0.1,
                        "max_tokens": 256,
                    },
                )
                response.raise_for_status()
                result = response.json()

            content_text = result["choices"][0]["message"]["content"].strip()

            # 解析JSON数组
            scores = self._parse_scores(content_text, len(candidates))

            # 将分数绑定到候选结果
            for i, item in enumerate(candidates):
                if i < len(scores):
                    item["llm_score"] = scores[i]
                else:
                    item["llm_score"] = 0.0

            return candidates

        except Exception as e:
            logger.warning(f"LLM重排序失败(使用原始分数): {e}")
            for item in candidates:
                item["llm_score"] = item.get("score", 0)
            return candidates

    def _parse_scores(self, text: str, expected_count: int) -> List[float]:
        """解析LLM返回的分数数组"""
        try:
            # 尝试提取JSON数组
            import re
            match = re.search(r'\[.*?\]', text, re.DOTALL)
            if match:
                scores = json.loads(match.group())
                if isinstance(scores, list) and len(scores) > 0:
                    return [float(min(max(s, 0), 1)) for s in scores[:expected_count]]
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # 解析失败时返回均匀分布
        return [0.5] * expected_count
