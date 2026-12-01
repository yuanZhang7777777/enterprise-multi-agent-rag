# -*- coding: utf-8 -*-
"""
自适应混合文档切分器 - 根据文档类型自动选择最优切分策略
5种策略: 规格书/用户手册/Excel行级/语义/固定Token兜底
"""

from typing import List, Optional
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..core.logger import logger
from ..core.config import config
from ..api.schemas import DocumentChunk


class AdaptiveSplitter:
    """自适应混合文档切分器"""

    def __init__(self):
        chunk_sizes = config.get("text_splitter.chunk_sizes", {})
        self.chunk_overlap = config.get("text_splitter.chunk_overlap", 128)
        self.separators = config.get("text_splitter.separators", [
            "\n\n", "\n", "。", "，", " ", ""
        ])

        # 各类型切分参数
        self.strategies = {
            "spec_document": {
                "chunk_size": chunk_sizes.get("spec_document", 512),
                "chunk_overlap": 64,
                "separators": ["\n", "|", ";", " ", ""],
            },
            "user_manual": {
                "chunk_size": chunk_sizes.get("user_manual", 1024),
                "chunk_overlap": 128,
                "separators": self.separators,
            },
            "excel_row": {
                "chunk_size": chunk_sizes.get("excel_row", 256),
                "chunk_overlap": 32,
                "separators": ["\n", "|", "", ],
            },
            "white_paper": {
                "chunk_size": chunk_sizes.get("white_paper", 1024),
                "chunk_overlap": 256,
                "separators": self.separators,
            },
            "fallback": {
                "chunk_size": chunk_sizes.get("fallback", 1024),
                "chunk_overlap": 128,
                "separators": self.separators,
            },
        }

    def split(
        self,
        documents: List[dict],
        doc_type: str = "auto",
    ) -> List[DocumentChunk]:
        """
        切分文档列表
        
        Args:
            documents: 解析后的原始文档内容列表
            doc_type: 文档类型，auto=自动检测
        
        Returns:
            切分后的DocumentChunk列表
        """
        if not documents:
            return []

        chunks = []
        for idx, doc in enumerate(documents):
            content = doc.get("content", "")
            if not content or not content.strip():
                continue

            # 确定切分策略
            strategy_name = self._detect_strategy(doc, doc_type)
            strategy = self.strategies[strategy_name]

            # 执行切分
            text_chunks = self._split_single(
                content,
                strategy["chunk_size"],
                strategy["chunk_overlap"],
                strategy["separators"],
            )

            # 构建DocumentChunk对象
            for chunk_idx, text_chunk in enumerate(text_chunks):
                chunk = DocumentChunk(
                    chunk_id=f"{doc.get('doc_id', 'unknown')}_{idx}_{chunk_idx}",
                    doc_id=doc.get("doc_id", ""),
                    chunk_index=chunk_idx,
                    content=text_chunk,
                    content_summary=self._generate_summary(text_chunk),
                    page_num=doc.get("page_num"),
                    section_title=doc.get("metadata", {}).get("section_title"),
                    product_model=doc.get("product_model") or doc.get("metadata", {}).get("product_model"),
                    metadata={
                        **doc.get("metadata", {}),
                        "strategy": strategy_name,
                        "source": doc.get("source", ""),
                        "is_table": doc.get("is_table", False),
                    },
                )
                chunks.append(chunk)

        logger.info(f"文档切分完成 | 输入{len(documents)}个内容块 → 输出{len(chunks)}个切片")
        return chunks

    def _detect_strategy(self, doc: dict, doc_type: str) -> str:
        """检测/确定使用的切分策略"""
        if doc_type != "auto":
            return doc_type if doc_type in self.strategies else "fallback"

        source = doc.get("source", "")
        is_table = doc.get("is_table", False)
        content_len = len(doc.get("content", ""))

        # 根据来源和特征判断
        if is_table and source == "excel_row":
            return "excel_row"
        elif is_table:
            return "spec_document"  # 表格类用小粒度
        elif source == "pymupdf":
            if content_len < 2000:
                return "spec_document"
            else:
                return "user_manual"
        else:
            return "fallback"

    def _split_single(
        self,
        text: str,
        chunk_size: int,
        chunk_overlap: int,
        separators: List[str],
    ) -> List[str]:
        """执行单文本切分"""
        splitter = RecursiveCharacterTextSplitter(
            separators=separators,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        return splitter.split_text(text)

    def _generate_summary(self, text: str, max_length: int = 200) -> str:
        """生成内容摘要（取前N字符+...）"""
        if len(text) <= max_length:
            return text
        return text[:max_length].rstrip() + "..."


# 全局单例
adaptive_splitter = AdaptiveSplitter()
