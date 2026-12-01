# -*- coding: utf-8 -*-
"""
PDF解析器 - Docling + PyMuPDF 双引擎混合解析
Docling负责复杂版面/表格精准识别，PyMuPDF负责纯文本/页码快速提取
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from .base import BaseDocumentParser
from ..core.logger import logger
from ..core.config import config


class PDFParser(BaseDocumentParser):
    """PDF双引擎解析器"""

    SUPPORTED_EXTENSIONS = {".pdf"}

    def __init__(self):
        self.engine = config.get("document_parser.pdf.engine", "hybrid")
        self.extract_tables = config.get("document_parser.pdf.extract_tables", True)

    def supports(self, file_path: str | Path) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED_EXTENSIONS

    def parse(self, file_path: str | Path) -> List[Dict[str, Any]]:
        """双引擎解析PDF文档"""
        import fitz  # PyMuPDF (lazy import so non-PDF environments stay lightweight)

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF文件不存在: {file_path}")

        logger.info(f"开始解析PDF: {file_path.name} | 引擎={self.engine}")

        results = []

        try:
            # 引擎1: PyMuPDF - 快速提取文本和页码
            doc = fitz.open(str(file_path))
            total_pages = len(doc)

            for page_num in range(total_pages):
                page = doc[page_num]
                text = page.get_text()

                if text and text.strip():
                    # 清理文本（去除多余空白）
                    cleaned_text = self._clean_text(text)
                    if cleaned_text:
                        results.append({
                            "content": cleaned_text,
                            "page_num": page_num + 1,
                            "source": "pymupdf",
                            "total_pages": total_pages,
                            "metadata": {
                                "file_name": file_path.name,
                                "page_width": page.rect.width,
                                "page_height": page.rect.height,
                            },
                        })

            doc.close()

            # 引擎2: Docling - 表格和版面识别（如果启用）
            if self.extract_tables:
                tables = self._extract_tables_with_docling(file_path)
                if tables:
                    logger.info(f"Docling提取到 {len(tables)} 个表格")
                    for table in tables:
                        results.append({
                            "content": table["content"],
                            "page_num": table.get("page_num"),
                            "source": "docling_table",
                            "is_table": True,
                            "metadata": {"table_structure": table.get("structure")},
                        })

            logger.info(f"PDF解析完成: {file_path.name} | 共{len(results)}个内容块")
            return results

        except Exception as e:
            logger.error(f"PDF解析失败: {file_path.name} | 错误: {e}")
            raise

    def _clean_text(self, text: str) -> str:
        """清理提取的文本"""
        # 去除多余空行
        text = re.sub(r"\n{3,}", "\n\n", text)
        # 去除首尾空白
        text = text.strip()
        # 合并空格
        text = re.sub(r"[ \t]+", " ", text)
        return text

    def _extract_tables_with_docling(self, file_path: Path) -> List[Dict[str, Any]]:
        """使用Docling提取表格"""
        tables = []
        try:
            from docling.document_converter import DocumentConverter

            converter = DocumentConverter()
            result = converter.convert(str(file_path))

            # 遍历文档元素提取表格
            for item, level in result.document.iterate_elements():
                if hasattr(item, "label") and "table" in str(item.label).lower():
                    table_content = self._table_to_markdown(item)
                    if table_content:
                        tables.append({
                            "content": table_content,
                            "page_num": getattr(item, "prov", [None])[0].page if hasattr(item, "prov") else None,
                            "structure": getattr(item, "data", {}).get("table", {}),
                        })

        except ImportError:
            logger.warning("Docling未安装，跳过表格提取。安装命令: pip install docling")
        except Exception as e:
            logger.warning(f"Docling表格提取失败(非致命): {e}")

        return tables

    def _table_to_markdown(self, table_element) -> str:
        """将表格元素转为Markdown格式"""
        try:
            data = getattr(table_element, "data", {})
            table_data = data.get("table", {})

            rows = []
            headers = None
            for cell in table_data.get("cells", []):
                row_idx = cell.get("row", 0)
                col_idx = cell.get("col", 0)
                content = cell.get("text", "").strip()

                while len(rows) <= row_idx:
                    rows.append([])

                while len(rows[row_idx]) <= col_idx:
                    rows[row_idx].append("")

                rows[row_idx][col_idx] = content

            if not rows:
                return ""

            # 转Markdown
            md_lines = []
            if len(rows) > 0:
                md_lines.append("| " + " | ".join(rows[0]) + " |")
                md_lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
                for row in rows[1:]:
                    md_lines.append("| " + " | ".join(row) + " |")

            return "\n".join(md_lines)
        except Exception as e:
            logger.debug(f"表格转Markdown失败: {e}")
            return ""
