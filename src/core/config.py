# -*- coding: utf-8 -*-
"""
配置管理器 - 统一加载和管理YAML配置文件
支持环境变量替换: ${ENV_VAR} 格式
"""

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局设置 - 从环境变量和config.yaml加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # DashScope API密钥(从环境变量读取)
    dashscope_api_key: str = ""

    # PostgreSQL密码
    postgres_password: str = ""

    # Redis密码
    redis_password: str = ""


class ConfigManager:
    """YAML配置管理器，支持环境变量替换"""

    _instance: Optional["ConfigManager"] = None
    _config: dict = {}

    def __new__(cls) -> "ConfigManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._config:
            self._load_config()

    def _load_config(self) -> None:
        """加载并解析YAML配置文件"""
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f)

        # 递归替换环境变量 ${ENV_VAR}
        self._config = self._resolve_env_vars(raw_config)

    def _resolve_env_vars(self, obj: Any) -> Any:
        """递归替换配置中的环境变量占位符，支持 ${ENV_VAR} 与 ${ENV_VAR:-default}"""
        import re

        if isinstance(obj, str):
            pattern = r"\$\{(\w+)(?::-(.*?))?\}"

            def replace_var(match):
                var_name = match.group(1)
                default_val = match.group(2) if match.group(2) is not None else ""
                value = os.environ.get(var_name)
                return value if value not in (None, "") else default_val

            return re.sub(pattern, replace_var, obj)
        elif isinstance(obj, dict):
            return {k: self._resolve_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._resolve_env_vars(item) for item in obj]
        return obj

    @property
    def config(self) -> dict:
        """获取完整配置字典"""
        return self._config

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        通过点分隔路径获取配置值
        示例: get("milvus.host") → 返回milvus.host的值
        """
        keys = key_path.split(".")
        value = self._config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

    # ==================== 便捷属性访问 ====================

    @property
    def project_name(self) -> str:
        return self.get("project.name", "RAG知识库系统")

    @property
    def api_config(self) -> dict:
        return self.get("api", {})

    @property
    def vector_store_backend(self) -> str:
        return self.get("vector_store.backend", "milvus")

    @property
    def milvus_config(self) -> dict:
        return self.get("milvus", {})

    @property
    def qdrant_config(self) -> dict:
        return self.get("qdrant", {})

    @property
    def embedding_config(self) -> dict:
        return self.get("embedding", {})

    @property
    def llm_config(self) -> dict:
        return self.get("llm", {})

    @property
    def retrieval_config(self) -> dict:
        return self.get("hybrid_retrieval", {})

    @property
    def reranker_config(self) -> dict:
        return self.get("reranker", {})

    @property
    def guardrails_config(self) -> dict:
        return self.get("guardrails", {})

    @property
    def intent_config(self) -> dict:
        return self.get("intent_recognition", {})

    @property
    def query_rewrite_config(self) -> dict:
        return self.get("query_rewrite", {})

    @property
    def outlines_config(self) -> dict:
        return self.get("outlines", {})

    @property
    def postgresql_config(self) -> dict:
        return self.get("postgresql", {})

    @property
    def redis_config(self) -> dict:
        return self.get("redis", {})

    @property
    def monitoring_config(self) -> dict:
        return self.get("monitoring", {})

    @property
    def dashscope_api_key(self) -> str:
        key = self.get("dashscope.api_key", "")
        if not key:
            settings = Settings()
            key = settings.dashscope_api_key
        return key

    def reload(self) -> None:
        """重新加载配置文件"""
        self._config = {}
        self._load_config()


# 全局单例
config = ConfigManager()
