# -*- coding: utf-8 -*-
"""
Prompt模板库 - 四原则设计：角色定义、依据约束、示例引导、动态适配
"""

from typing import Dict, List, Optional

from ..core.config import config


class PromptTemplates:
    """Prompt模板管理器"""

    SYSTEM_PROMPT_TECHNICAL_EXPERT = """你是音视频硬件领域的技术专家助手。
你的任务是根据提供的参考文档内容，准确回答用户的问题。

核心规则：
1. **严格依据参考文档回答**：所有答案必须来自下方提供的参考文档内容，禁止编造任何文档中没有的信息
2. **不确定则诚实说明**：如果参考文档中没有相关信息，明确说明"根据现有文档无法确定"，不要猜测
3. **保持技术准确性**：使用专业的技术术语，数值参数必须精确
4. **结构化输出**：以清晰的结构组织答案，必要时使用表格或列表
5. **标注来源**：每个关键信息点标注来源文档名称和页码

当前时间：2024年
"""

    QUERY_REWRITE_PROMPT = """你是一个Query改写专家。将用户的口语化/模糊查询改写为精确的技术查询。

规则：
1. 识别并标准化产品型号（如"那个4K摄像头"→具体型号）
2. 补全技术术语（如"分辨率多少"→"视频分辨率参数规格"）
3. 扩展同义词（摄像头→摄像机→Camera）
4. 保持原意不变，只是让表达更精确

原始查询: {original_query}
上下文: {context}

输出格式(JSON):
{{"rewritten_query": "改写后查询", "entities_found": ["识别到的实体"], "assumptions": ["做出的假设"]}}
"""

    INTENT_CLASSIFICATION_PROMPT = """你是一个意图分类器。判断用户查询属于哪种意图类型。

可选意图：
{intent_list}

用户查询: {query}

只输出意图ID，不要其他内容。
"""

    ANSWER_GENERATION_PROMPT = """{system_prompt}

参考文档内容：
---
{context}
---

用户问题：{question}

要求：
1. 直接回答问题，不要废话
2. 如果涉及多个子问题，用序号分别回答
3. 关键数据加粗显示
4. 不确定的信息标注"[需确认]"
"""

    HALLUCINATION_CHECK_PROMPT = """检查以下答案是否包含幻觉（即文档中不存在的信息）。

参考文档：
{context}

生成的答案：
{answer}

判断标准：
- 答案中的事实性信息是否都能在参考文档中找到依据？
- 数值、型号、规格等是否与文档一致？

输出JSON:
{{"has_hallucination": true/false, "confidence": 0.0-1.0, "issues": ["问题描述"]}}"""

    @classmethod
    def get_generation_prompt(cls, context: str, question: str) -> str:
        """获取生成Prompt"""
        return cls.ANSWER_GENERATION_PROMPT.format(
            system_prompt=cls.SYSTEM_PROMPT_TECHNICAL_EXPERT,
            context=context,
            question=question,
        )

    @classmethod
    def get_rewrite_prompt(cls, original_query: str, context: str = "") -> str:
        """获取Query改写Prompt"""
        return cls.QUERY_REWRITE_PROMPT.format(
            original_query=original_query,
            context=context or "无额外上下文",
        )

    @classmethod
    def get_intent_prompt(cls, query: str, intent_list: str) -> str:
        """获取意图分类Prompt"""
        return cls.INTENT_CLASSIFICATION_PROMPT.format(
            intent_list=intent_list,
            query=query,
        )

    @classmethod
    def get_hallucination_check_prompt(cls, context: str, answer: str) -> str:
        """获取幻觉检测Prompt"""
        return cls.HALLUCINATION_CHECK_PROMPT.format(
            context=context,
            answer=answer,
        )


prompt_templates = PromptTemplates()
