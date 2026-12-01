# -*- coding: utf-8 -*-
"""
RRF融合算法 - Reciprocal Rank Fusion 多路检索结果融合
行业标准融合算法，对分数分布不敏感，比加权平均更鲁棒
"""

from typing import List, Dict

from ..core.logger import logger
from ..core.config import config


class RRFFusion:
    """RRF(Reciprocal Rank Fusion) 融合算法"""

    def __init__(self):
        self.k = config.get("hybrid_retrieval.rrf_k", 60)

    def fuse(self, result_lists: List[List[Dict]]) -> List[Dict]:
        """
        融合多路检索结果
        
        Args:
            result_lists: 多路检索结果列表
                每个元素: [{"chunk_id": "xxx", "score": 0.9, ...}, ...]
        
        Returns:
            融合排序后的结果列表
        """
        if not result_lists:
            return []

        # RRF打分
        rrf_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict] = {}

        for results in result_lists:
            for rank, item in enumerate(results):
                chunk_id = item.get("chunk_id")
                if not chunk_id:
                    continue

                # RRF公式: 1 / (k + rank)
                score = 1.0 / (self.k + rank + 1)
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + score

                # 保留原始数据
                if chunk_id not in chunk_data:
                    chunk_data[chunk_id] = item

        # 按RRF分数降序排列
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        fused_results = []
        for chunk_id in sorted_ids:
            result = chunk_data[chunk_id].copy()
            result["rrf_score"] = round(rrf_scores[chunk_id], 6)
            fused_results.append(result)

        logger.debug(f"RRF融合完成 | 输入{sum(len(r) for r in result_lists)}条 → 输出{len(fused_results)}条")
        return fused_results


rrf_fusion = RRFFusion()
