# -*- coding: utf-8 -*-
"""
统一文档加载入口 - 根据文件类型自动选择解析器
支持PDF、Excel、TXT、MD等多种格式
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import uuid

from .base import BaseDocumentParser
from .pdf_parser import PDFParser
from .excel_parser import ExcelParser
from ..core.logger import logger


class DocumentLoader:
    """统一文档加载管理器"""

    def __init__(self):
        self._parsers: List[BaseDocumentParser] = [
            PDFParser(),
            ExcelParser(),
        ]

    def register_parser(self, parser: BaseDocumentParser) -> None:
        """注册自定义解析器"""
        self._parsers.append(parser)

    def load(self, file_path: str | Path, doc_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        加载并解析文档
        
        Args:
            file_path: 文件路径
            doc_id: 可选的文档ID（不传则自动生成）
        
        Returns:
            解析后的文档内容列表
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 自动选择合适的解析器
        parser = self._get_parser(file_path)
        if parser is None:
            # 兜底：纯文本读取
            return self._load_text_file(file_path, doc_id)

        raw_results = parser.parse(file_path)

        # 统一添加元数据
        doc_id = doc_id or str(uuid.uuid4())[:16]
        for result in raw_results:
            result["doc_id"] = doc_id
            result.setdefault("metadata", {})["doc_id"] = doc_id
            result.setdefault("metadata", {})["file_name"] = file_path.name

        return raw_results

    def _get_parser(self, file_path: Path) -> Optional[BaseDocumentParser]:
        """根据文件扩展名获取匹配的解析器"""
        for parser in self._parsers:
            if parser.supports(file_path):
                return parser
        return None

    def _load_text_file(
        self, file_path: Path, doc_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """兜底方案：加载纯文本文件(TXT/MD等)"""
        encodings = ["utf-8", "gbk", "latin-1"]

        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    content = f.read()

                if content.strip():
                    return [{
                        "content": content,
                        "page_num": None,
                        "source": "text",
                        "doc_id": doc_id or str(uuid.uuid4())[:16],
                        "metadata": {"file_name": file_path.name},
                    }]
                break
            except UnicodeDecodeError:
                continue

        logger.warning(f"无法解码文件: {file_path.name}")
        return []


# 全局单例
document_loader = DocumentLoader()
