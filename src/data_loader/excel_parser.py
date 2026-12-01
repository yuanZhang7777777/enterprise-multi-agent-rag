# -*- coding: utf-8 -*-
"""
Excel解析器 - 产品参数表/BOM物料清单专属结构化解析
智能识别表头 → 合并重复表头 → 行级切分生成「型号+参数名+值」标准结构
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Dict, Any, Optional

from .base import BaseDocumentParser
from ..core.logger import logger
from ..core.config import config

if TYPE_CHECKING:
    import pandas as pd


class ExcelParser(BaseDocumentParser):
    """Excel结构化解析器"""

    SUPPORTED_EXTENSIONS = {".xlsx", ".xls"}

    def __init__(self):
        self.skip_rows = config.get("document_parser.excel.skip_rows", 0)
        self.header_row = config.get("document_parser.excel.header_row", 0)
        self.merge_cells = config.get("document_parser.excel.merge_cells", True)

    def supports(self, file_path: str | Path) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED_EXTENSIONS

    def parse(self, file_path: str | Path) -> List[Dict[str, Any]]:
        """解析Excel为结构化数据"""
        import pandas as pd

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Excel文件不存在: {file_path}")

        logger.info(f"开始解析Excel: {file_path.name}")

        try:
            df = pd.read_excel(
                str(file_path),
                header=self.header_row,
                skiprows=self.skip_rows if self.skip_rows > self.header_row else None,
            )

            # 处理合并单元格
            if self.merge_cells:
                df = self._handle_merged_cells(df, file_path)

            results = []

            # 策略1: 如果是参数表格式（第一列为型号）→ 行级切分
            if self._is_parameter_table(df):
                results = self._parse_as_parameter_table(df, file_path)
            else:
                # 策略2: 通用表格 → 整体作为内容
                results = self._parse_as_general_table(df, file_path)

            logger.info(f"Excel解析完成: {file_path.name} | 共{len(results)}条记录")
            return results

        except Exception as e:
            logger.error(f"Excel解析失败: {file_path.name} | 错误: {e}")
            raise

    def _handle_merged_cells(self, df: pd.DataFrame, file_path: Path) -> pd.DataFrame:
        """处理合并单元格：用openpyxl读取合并信息并填充"""
        import pandas as pd

        try:
            from openpyxl import load_workbook

            wb = load_workbook(str(file_path), read_only=True)
            ws = wb.active

            merged_ranges = list(ws.merged_cells.ranges)
            wb.close()

            if not merged_ranges:
                return df

            df_filled = df.copy()
            for merged_range in merged_ranges:
                min_col, min_row, max_col, max_row = merged_range.min_col, merged_range.min_row, merged_range.max_col, merged_range.max_row
                # 获取左上角值作为填充值
                top_left_value = df.iloc[min_row - 1, min_col - 1] if min_row - 1 < len(df) and min_col - 1 < len(df.columns) else ""

                for row in range(min_row, max_row + 1):
                    for col in range(min_col, max_col + 1):
                        r_idx = row - 1
                        c_idx = col - 1
                        if r_idx < len(df_filled) and c_idx < len(df_filled.columns):
                            cell_val = df_filled.iloc[r_idx, c_idx]
                            if pd.isna(cell_val) or (isinstance(cell_val, float) and cell_val == 0):
                                df_filled.iloc[r_idx, c_idx] = top_left_value

            return df_filled

        except ImportError:
            logger.warning("openpyxl未安装，跳过合并单元格处理")
            return df
        except Exception as e:
            logger.warning(f"合并单元格处理失败(非致命): {e}")
            return df

    def _is_parameter_table(self, df: pd.DataFrame) -> bool:
        """判断是否为产品参数表格式（第一列通常为型号/名称）"""
        if len(df.columns) < 2 or len(df) == 0:
            return False
        first_col_values = df.iloc[:, 0].dropna().astype(str)
        # 检查第一列是否看起来像型号或产品名称
        model_patterns = ["AV-", "Pro", "HD", "4K", "型号", "Model", "产品"]
        for val in first_col_values.head(min(10, len(first_col_values))):
            for pattern in model_patterns:
                if pattern.lower() in val.lower():
                    return True
        return False

    def _parse_as_parameter_table(
        self, df: pd.DataFrame, file_path: Path
    ) -> List[Dict[str, Any]]:
        """按行级切分：每行生成「型号+参数名+值」标准结构"""
        import pandas as pd

        results = []
        columns = [str(c).strip() for c in df.columns]

        for idx, row in df.iterrows():
            model_value = str(row.iloc[0]) if pd.notna(row.iloc[0]) else ""
            if not model_value.strip():
                continue

            # 构建该行的完整描述
            param_parts = [f"{model_value}"]
            for col_idx in range(1, len(columns)):
                col_name = columns[col_idx]
                cell_value = row.iloc[col_idx]
                if pd.notna(cell_value):
                    param_parts.append(f"{col_name}: {cell_value}")

            content = " | ".join(param_parts)

            results.append({
                "content": content,
                "page_num": None,
                "source": "excel_row",
                "is_table": True,
                "row_index": int(idx),
                "product_model": model_value,
                "metadata": {
                    "file_name": file_path.name,
                    "columns": columns,
                    "row_data": {c: str(row[c]) if pd.notna(row[c]) else "" for c in df.columns},
                },
            })

        return results

    def _parse_as_general_table(
        self, df: pd.DataFrame, file_path: Path
    ) -> List[Dict[str, Any]]:
        """通用表格：整体转为Markdown格式"""
        markdown_table = df.to_markdown(index=False, tablefmt="grid")

        return [{
            "content": markdown_table,
            "page_num": None,
            "source": "excel_general",
            "is_table": True,
            "metadata": {
                "file_name": file_path.name,
                "columns": list(df.columns),
                "shape": df.shape,
            },
        }]
