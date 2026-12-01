# -*- coding: utf-8 -*-
"""
BM25关键词检索 - 经典关键词匹配算法，弥补向量检索专业参数查不准的缺陷
"""

from typing import List, Dict, Optional
import re

from rank_bm25 import BM25Okapi

from ..core.logger import logger


class BM25Retriever:
    """BM25关键词检索器"""

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Dict] = []
        self.tokenized_docs: List[List[str]] = []

    def build_index(self, documents: List[Dict]) -> None:
        """
        构建BM25索引
        
        Args:
            documents: [{"chunk_id": "xxx", "content": "...", ...}, ...]
        """
        if not documents:
            return

        self.documents = documents
        self.tokenized_docs = [self._tokenize(doc.get("content", "")) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
        logger.info(f"BM25索引构建完成 | 文档数={len(documents)}")

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        BM25关键词检索
        
        Returns:
            [{"chunk_id": "xxx", "score": float, ...}, ...]
        """
        if not self.bm25:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # 取top-k
        top_indices = scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc["score"] = float(max(scores[idx], 0))
                doc["source_type"] = "bm25"
                results.append(doc)

        return results

    def _tokenize(self, text: str) -> List[str]:
        """中英混合分词：保留型号/参数编码，中文按字符 unigram + bigram 切分以兼顾精度与零外部词典依赖"""
        raw_tokens = re.findall(
            r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*"  # 英文型号、版本号、参数编码 (e.g. AV-4K200, HDMI2.1)
            r"|[\u4e00-\u9fff]+",                   # 连续中文段落
            text,
        )
        tokens: List[str] = []
        for tok in raw_tokens:
            if re.fullmatch(r"[\u4e00-\u9fff]+", tok):
                # 中文单字 + 双字切分（提升短语匹配精度，避免整句拼成单一 token）
                tokens.extend(list(tok))
                if len(tok) >= 2:
                    tokens.extend(tok[i : i + 2] for i in range(len(tok) - 1))
            else:
                low = tok.lower().strip()
                if low:
                    tokens.append(low)
        return tokens
