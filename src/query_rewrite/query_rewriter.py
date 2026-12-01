# -*- coding: utf-8 -*-
"""
Query智能改写 - 解决真实用户说不清楚型号/规格的痛点
实体识别 → 型号标准化 → 同义词扩展 → Query扩写 → 多假设生成
"""

from typing import List, Dict, Optional
import re
import json
import httpx

from ..core.logger import logger
from ..core.config import config
from ..api.schemas import QueryRewriteResult


class QueryRewriter:
    """Query智能改写器"""

    def __init__(self):
        rewrite_cfg = config.query_rewrite_config
        self.enabled = rewrite_cfg.get("enabled", True)
        self.entity_extraction = rewrite_cfg.get("entity_extraction_enabled", True)
        self.synonym_expansion = rewrite_cfg.get("synonym_expansion_enabled", True)
        self.query_expansion = rewrite_cfg.get("query_expansion_enabled", True)
        self.multi_hypothesis = rewrite_cfg.get("multi_hypothesis_enabled", True)
        self.max_hypotheses = rewrite_cfg.get("max_hypotheses", 3)
        self.api_key = config.dashscope_api_key
        self.llm_model = config.get("intent_recognition.fallback_model", "qwen-plus")

        # 同义词映射表（音视频硬件领域）
        self.synonyms = {
            "摄像头": ["摄像机", "Camera", "cam", "IPC"],
            "麦克风": ["话筒", "Mic", "Microphone"],
            "会议终端": ["会议一体机", "终端", "codec", "endpoint"],
            "4K": ["超高清", "UHD", "3840x2160", "2160p"],
            "分辨率": ["解析度", "resolution", "显示精度"],
            "兼容": ["适配", "配合使用", "搭配", "一起用"],
            "安装": ["部署", "配置", "设置", "调试"],
            "故障": ["问题", "异常", "报错", "不工作"],
            "花屏": ["画面异常", "显示错误", "图像损坏", "雪花屏"],
            "HDMI": ["高清接口", "视频输出接口"],
            "SDK": ["开发包", "API库", "接口文档"],
        }

    async def rewrite(self, query: str, context: str = "") -> QueryRewriteResult:
        """
        Query智能改写主入口
        
        Args:
            query: 原始用户查询
            context: 对话上下文（多轮对话时传入）
        
        Returns:
            QueryRewriteResult
        """
        if not self.enabled or len(query.strip()) < 2:
            return QueryRewriteResult(
                original_query=query,
                rewritten_query=query,
                entities_found=[],
                assumptions=[],
                rewrite_applied=False,
            )

        # Step 1: 实体识别
        entities = self._extract_entities(query)
        
        # Step 2: 同义词扩展
        expanded_query = self._expand_synonyms(query)
        
        # Step 3: LLM深度改写（如果启用）
        if self.entity_extraction and (entities or len(query) < 20):
            try:
                llm_result = await self._llm_rewrite(query, context, entities)
                return llm_result
            except Exception as e:
                logger.warning(f"LLM改写失败(使用规则改写): {e}")

        # 规则改写结果
        return QueryRewriteResult(
            original_query=query,
            rewritten_query=expanded_query,
            entities_found=entities,
            assumptions=[],
            rewrite_applied=expanded_query != query,
        )

    def _extract_entities(self, query: str) -> List[str]:
        """提取产品型号/技术参数等实体"""
        entities = []
        
        # 型号模式匹配
        model_patterns = [
            r"[A-Za-z]+[-]?\d+[A-Za-z]*[-]?\d*(?:Ultra|Pro|Plus|Lite|HD|4K|8K)?",
            r"AV[-]?\w+",
            r"\d+K(?:摄像头|摄像机|mic)?",
        ]
        for pattern in model_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            entities.extend(matches)

        # 技术参数模式
        param_patterns = [
            r"\d+(?:K|Hz|fps|ms|bit|dB|W|V|A|mm|inch)",
            r"HDMI\s*\d[\.\d]*",
            r"[Hh]\.\d{3,}",
        ]
        for pattern in param_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            entities.extend(matches)

        return list(set(entities))

    def _expand_synonyms(self, query: str) -> str:
        """同义词扩展"""
        result = query
        for key, synonyms in self.synonyms.items():
            if key in result:
                synonym_str = "|".join(synonyms[:2])  # 只取前2个同义词避免过长
                result = result.replace(key, f"{key}({synonym_str})")
        return result

    async def _llm_rewrite(
        self, query: str, context: str, entities: List[str]
    ) -> QueryRewriteResult:
        """调用LLM进行深度Query改写"""
        prompt = f"""你是一个音视频硬件领域的查询优化专家。
将用户的口语化/模糊查询改写为精确的技术查询。

原始查询: {query}
上下文信息: {context or '无'}
已识别实体: {entities if entities else '无'}

同义词参考: 摄像头=摄像机=Camera, 麦克风=话筒=Mic, 分辨率=解析度, 兼容=适配=搭配, 故障=问题=异常

要求：
1. 标准化产品型号和术语
2. 补全省略的上下文
3. 保持原意不变
4. 输出JSON格式

输出JSON: {{"rewritten_query": "...", "entities_found": [...], "assumptions": [...]}}
"""

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 256,
                    "response_format": {"type": "json_object"},
                },
            )
            response.raise_for_status()
            result = response.json()
            content = result["choices"][0]["message"]["content"]

            data = json.loads(content)
            return QueryRewriteResult(
                original_query=query,
                rewritten_query=data.get("rewritten_query", query),
                entities_found=data.get("entities_found", entities),
                assumptions=data.get("assumptions", []),
                rewrite_applied=True,
            )


query_rewriter = QueryRewriter()
