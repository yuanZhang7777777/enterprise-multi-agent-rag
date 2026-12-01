# -*- coding: utf-8 -*-
"""
通义千问 Embedding-2 向量化封装
支持批量向量化、异步处理、错误重试
"""

from typing import List, Optional
import time
import hashlib

import numpy as np

from ..core.logger import logger
from ..core.config import config


class DashScopeEmbedding:
    """通义千问 text-embedding-v2 向量化服务"""

    def __init__(self):
        emb_config = config.embedding_config
        self.model = emb_config.get("model", "text-embedding-v2")
        self.dimension = emb_config.get("dimension", 1024)
        self.batch_size = emb_config.get("batch_size", 25)
        self.max_tokens = emb_config.get("max_tokens", 2048)
        self.api_key = config.dashscope_api_key

        if not self.api_key:
            logger.warning("未配置DASHSCOPE_API_KEY，将在实际调用Embedding API时检查")

        logger.info(f"Embedding模型初始化完成 | model={self.model} | dim={self.dimension}")

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        批量将文本转为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            shape=(len(texts), dimension) 的numpy数组
        """
        if not texts:
            return np.array([]).reshape(0, self.dimension)

        all_embeddings = []
        total = len(texts)

        # 分批处理
        for i in range(0, total, self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            batch_num = i // self.batch_size + 1
            total_batches = (total + self.batch_size - 1) // self.batch_size

            try:
                embeddings = self._call_embedding_api(batch_texts)
                all_embeddings.extend(embeddings)

                if total_batches > 1:
                    logger.debug(
                        f"Embedding批次 {batch_num}/{total_batches} 完成 "
                        f"| 本批{len(batch_texts)}条"
                    )

            except Exception as e:
                logger.error(f"Embedding批次 {batch_num} 失败: {e}")
                # 失败时用零向量填充（避免数据错位）
                all_embeddings.extend([np.zeros(self.dimension)] * len(batch_texts))

        result = np.array(all_embeddings, dtype=np.float32)
        logger.info(f"Embedding完成 | 共{total}条文本 | 输出shape={result.shape}")
        return result

    def embed_query(self, query: str) -> np.ndarray:
        """单个Query向量化"""
        result = self.embed_texts([query])
        return result[0] if len(result) > 0 else np.zeros(self.dimension)

    def _call_embedding_api(self, texts: List[str]) -> List[List[float]]:
        """调用DashScope Embedding API（带重试）"""
        api_key = self.api_key or config.dashscope_api_key
        if not api_key:
            raise ValueError("未配置DashScope API Key，请在.env文件中设置DASHSCOPE_API_KEY")

        from dashscope import TextEmbedding

        max_retries = 2

        for attempt in range(max_retries + 1):
            try:
                resp = TextEmbedding.call(
                    model=self.model,
                    input=texts,
                    api_key=api_key,
                    text_type="document",
                )

                if resp.status_code == 200:
                    embeddings = []
                    for item in resp.output.embeddings:
                        embeddings.append(item.embedding)
                    return embeddings
                else:
                    error_msg = f"API返回错误: code={resp.code} message={resp.message}"
                    if attempt < max_retries:
                        logger.warning(f"Embedding API调用失败(第{attempt+1}次): {error_msg}, 重试中...")
                        time.sleep(1 * (attempt + 1))
                    else:
                        raise RuntimeError(error_msg)

            except Exception as e:
                if attempt < max_retries:
                    logger.warning(f"Embedding异常(第{attempt+1}次): {e}, 重试中...")
                    time.sleep(1 * (attempt + 1))
                else:
                    raise


# 全局单例
embedding_service = DashScopeEmbedding()
