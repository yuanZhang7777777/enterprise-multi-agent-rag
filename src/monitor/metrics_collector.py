# -*- coding: utf-8 -*-
"""
监控指标采集器 - 收集系统运行指标用于分析和告警
"""

import time
from typing import Dict, Any, List, Optional
from datetime import datetime

from ..core.logger import logger
from ..core.config import config


class MetricsCollector:
    """指标采集器"""

    def __init__(self):
        self._metrics: Dict[str, Any] = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_response_time_ms": 0,
            "p99_response_time_ms": 0,
            "total_response_time_ms": 0,
            "response_times": [],
            "accuracy_count": 0,
            "positive_feedback": 0,
            "negative_feedback": 0,
            "start_time": datetime.now(),
        }
        self._config = config.monitoring_config

    def record_query(
        self,
        success: bool,
        response_time_ms: int,
        confidence: Optional[float] = None,
    ) -> None:
        """记录一次查询指标"""
        self._metrics["total_queries"] += 1
        if success:
            self._metrics["successful_queries"] += 1
        else:
            self._metrics["failed_queries"] += 1

        self._metrics["total_response_time_ms"] += response_time_ms
        self._metrics["response_times"].append(response_time_ms)

        # 计算平均值
        total = self._metrics["total_queries"]
        if total > 0:
            self._metrics["avg_response_time_ms"] = round(
                self._metrics["total_response_time_ms"] / total, 2
            )
        # 计算P99
        times = sorted(self._metrics["response_times"])
        if times:
            p99_idx = int(len(times) * 0.99)
            self._metrics["p99_response_time_ms"] = times[min(p99_idx, len(times)-1)]

    def record_feedback(self, feedback: str) -> None:
        """记录用户反馈"""
        self._metrics["accuracy_count"] += 1
        if feedback == "good":
            self._metrics["positive_feedback"] += 1
        elif feedback == "bad":
            self._metrics["negative_feedback"] += 1

    def get_metrics(self) -> Dict[str, Any]:
        """获取当前所有指标"""
        metrics = dict(self._metrics)
        metrics.pop("response_times")  # 不暴露原始数据
        metrics["uptime_seconds"] = int((datetime.now() - self._metrics["start_time"]).total_seconds())
        return metrics

    def check_alerts(self) -> List[Dict]:
        """检查是否触发告警阈值"""
        alerts = []
        cfg_metrics = self._config.get("metrics", {})

        # 响应时间告警
        p99 = self._metrics.get("p99_response_time_ms", 0)
        threshold_rt = cfg_metrics.get("response_time_threshold", 200)
        if p99 > threshold_rt:
            alerts.append({
                "type": "response_time",
                "current": p99,
                "threshold": threshold_rt,
                "message": f"P99响应时间{p99}ms超过阈值{threshold_rt}ms",
            })

        # 并发告警（简化版）
        # ... 其他告警规则

        return alerts


metrics_collector = MetricsCollector()
