# -*- coding: utf-8 -*-
"""
文档解析器基类 - 定义统一接口规范
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional

from ..api.schemas import DocumentChunk


class BaseDocumentParser(ABC):
    """文档解析器抽象基类"""

    @abstractmethod
    def parse(self, file_path: str | Path) -> List[Dict[str, Any]]:
        """
        解析文档，返回结构化数据
        
        Returns:
            [{"content": "文本内容", "page_num": 1, "metadata": {...}}, ...]
        """
        pass

    @abstractmethod
    def supports(self, file_path: str | Path) -> bool:
        """判断是否支持该文件格式"""
        pass

    def extract_metadata(self, file_path: str | Path) -> Dict[str, Any]:
        """提取文件基础元数据"""
        path = Path(file_path)
        return {
            "file_name": path.name,
            "file_size": path.stat().st_size if path.exists() else 0,
            "file_ext": path.suffix.lower(),
        }
