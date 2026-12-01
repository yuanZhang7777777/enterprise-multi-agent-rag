# -*- coding: utf-8 -*-
"""
RAG知识库系统启动入口
用法: python main.py
或: uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
from pathlib import Path

# 确保项目根目录在Python路径中
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    import uvicorn
    from src.core.config import config

    api_cfg = config.api_config
    host = api_cfg.get("host", "0.0.0.0")
    port = api_cfg.get("port", 8000)
    debug = api_cfg.get("debug", True)

    print(f"""
╔══════════════════════════════════════════════════════════╗
║     B2B音视频硬件 RAG知识库系统 v2.0 Enterprise Edition      ║
║                                                              ║
║   向量库: Milvus (HNSW) | 备用: Qdrant                   ║
║   结构化输出: Outlines | LLM: 通义千问                     ║
║   接口文档: http://{host}:{port}/docs                      ║
╚══════════════════════════════════════════════════════════╝
""")

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info",
    )


if __name__ == "__main__":
    main()
