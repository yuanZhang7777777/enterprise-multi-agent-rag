# -*- coding: utf-8 -*-
"""
文档管理API接口 - 上传/删除/列表文档
"""

from fastapi import APIRouter, HTTPException, UploadFile, File
from pathlib import Path

from ...pipeline.rag_pipeline import rag_pipeline
from ..schemas import DocumentInfoResponse, DocumentListResponse
from ...core.logger import logger
from ...core.config import config

router = APIRouter(prefix="/api/v1/documents", tags=["文档管理"])

DATA_DIR = Path(config.get("paths.raw_data", "data/raw"))


@router.post("/upload", response_model=dict)
async def upload_document(file: UploadFile, doc_type: str = "spec"):
    """
    上传文档并自动入库到向量数据库
    
    - 支持 PDF / Excel / TXT / MD 格式
    - 自动解析 → 切分 → 向量化 → Milvus存储
    """
    try:
        # 保存上传文件
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        save_path = DATA_DIR / file.filename

        with open(save_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 执行入库Pipeline
        result = await rag_pipeline.ingest_document(str(save_path), doc_type=doc_type)

        return result

    except Exception as e:
        logger.error(f"文档上传失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list", response_model=DocumentListResponse)
async def list_documents():
    """获取已入库文档列表"""
    count = await rag_pipeline.vector_store.count()
    return DocumentListResponse(total=count, items=[])


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """删除指定文档及其向量数据"""
    success = await rag_pipeline.vector_store.delete([doc_id])
    return {"status": "deleted" if success else "failed", "doc_id": doc_id}
