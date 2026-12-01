# Enterprise Multi-Agent RAG

[![CI](https://github.com/yuanZhang7777777/enterprise-multi-agent-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/yuanZhang7777777/enterprise-multi-agent-rag/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

面向 **B2B 硬件 / 技术文档与复杂参数表** 的企业级多阶段 RAG 知识库与智能问答系统。覆盖 **多格式文档解析（PDF/Excel/Markdown）→ 自适应分块 → 双后端向量检索（Milvus / Qdrant）+ BM25 混合召回 → RRF 融合 → LLM 精排 → Outlines 结构化生成 → 三重防幻觉护栏** 的完整生产链路。

---

## 系统架构

```mermaid
flowchart TB
    subgraph Ingest["离线入库链路 (Ingestion Pipeline)"]
        D1["PDF / Excel / TXT / MD"] --> P1["DocumentLoader<br/>PyMuPDF + Docling + Excel 行级解析"]
        P1 --> S1["AdaptiveSplitter<br/>5 策略自适应切片"]
        S1 --> E1["DashScope Embedding<br/>1024-d 向量化"]
        E1 --> VS[("Milvus HNSW / Qdrant<br/>双后端可切换")]
        S1 --> BM[("BM25 关键词索引<br/>型号 + 中英混合分词")]
    end

    subgraph Online["在线问答链路 (Online RAG Pipeline)"]
        Q["用户查询"] --> QR["QueryRewriter<br/>实体抽取 + 同义词扩展 + 改写"]
        QR --> IR["IntentRouter<br/>双层意图路由 (轻量模型 + LLM 兜底)"]
        IR --> HR["HybridRetriever<br/>向量 Top-50 + BM25 Top-50"]
        VS --> HR
        BM --> HR
        HR --> RRF["RRF 倒数排名融合"]
        RRF --> RR["LLMReranker<br/>Top-50 → Top-10 精排"]
        RR --> GEN["OutlinesGenerator<br/>JSON Schema 先验约束 + Pydantic 兜底"]
        GEN --> GRD["HallucinationGuard<br/>置信度门槛 + 来源核验 + 拒答兜底"]
        GRD --> RESP["结构化溯源答案 + Metrics 监控"]
    end
```

---

## 核心工程亮点

| 模块 | 实现机制 | 解决的生产痛点 |
| :--- | :--- | :--- |
| **文档解析与自适应切分** | `PDFParser` + `ExcelParser`（合并单元格还原、BOM/规格表行级 `型号 \| 参数名: 值` 化）+ `AdaptiveSplitter` 5 策略分块 | 规格表按固定长度硬切导致型号与参数错位 |
| **Query 智能改写** | 产品型号/技术指标正则抽取 + 领域同义词扩展 + LLM 深度改写 | 用户口语化提问、型号简称或省略上下文导致召回遗漏 |
| **双后端混合检索 & RRF** | `BaseVectorStore` 抽象支持 **Milvus (HNSW)** 与 **Qdrant** 无缝切换；与 **BM25**（保留 `AV-4K200` / `HDMI2.1` 等型号编码 + 中文 unigram/bigram 分词）通过 **RRF** 融合 | 纯向量检索对精确型号/参数值不敏感，分数量纲无法直接相加 |
| **两阶段精排** | `LLMReranker` 按 `0.3 × 向量分 + 0.7 × 语义相关分` 重排 Top-50 → Top-10，异常时自动降级保留粗排分 | 降低长上下文噪声与 Token 成本 |
| **结构化生成与防幻觉** | `OutlinesGenerator`（JSON Mode / Outlines 先验约束 + Pydantic 重试兜底）+ `HallucinationGuard`（低置信度强制兜底拒答、无溯源降权） | 避免技术参数胡编乱造，确保输出 100% 符合接口 Schema |
| **全链路可观测** | `MetricsCollector` 采集 QPS、均值/P99 延迟、正负反馈与阈值告警，集成 `GET /health` 与 `GET /metrics` | 方便压测定位瓶颈与线上 SLA 巡检 |

更多架构选型与压测权衡说明见 [docs/TECH_SELECTION.md](docs/TECH_SELECTION.md)。

---

## 项目结构

```text
enterprise-multi-agent-rag/
├── config/
│   └── config.yaml                 # 全局配置（支持 ${ENV_VAR:-default} 注入）
├── docs/
│   └── TECH_SELECTION.md           # 向量库 / 检索 / 结构化输出技术选型文档
├── src/
│   ├── api/                        # FastAPI 路由（/api/v1/chat, /api/v1/documents, /health, /metrics）
│   ├── core/                       # 配置加载器、Redis 缓存、PostgreSQL、Loguru 日志
│   ├── data_loader/                # PDF / Excel / 文本多格式文档解析
│   ├── splitter/                   # 5 策略自适应文档切分器
│   ├── embedding/                  # DashScope 批量向量化封装
│   ├── vector_store/               # BaseVectorStore + MilvusStore / QdrantStore
│   ├── retriever/                  # BM25Retriever + RRFFusion + HybridRetriever
│   ├── reranker/                   # LLMReranker 两阶段精排
│   ├── query_rewrite/              # Query 实体抽取、同义词扩展与改写
│   ├── intent/                     # 双层意图路由器
│   ├── generator/                  # Outlines 结构化生成器 + Prompt 模板
│   ├── guardrails/                 # 三重防幻觉校验器
│   ├── monitor/                    # 指标与 P99 延迟告警采集器
│   └── pipeline/                   # 端到端 RAGPipeline 编排
├── tests/
│   └── test_rag_core.py            # 核心算法与编排单元测试
├── Dockerfile
├── docker-compose.yml              # 一键编排 API + Qdrant + PostgreSQL + Redis
├── main.py
└── requirements.txt
```

---

## 快速开始

### 1. 环境准备

```bash
cp .env.example .env
# 在 .env 中填入 DASHSCOPE_API_KEY 以及数据库密码
```

### 2. 本地运行

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
# 访问 Swagger 文档: http://localhost:8000/docs
```

### 3. Docker Compose 一键启动（Qdrant + PostgreSQL + Redis + API）

```bash
docker compose up -d --build
curl http://localhost:8000/health
```

### 4. 运行单元测试

```bash
pytest -v
```

---

## 核心 API

| Method | Endpoint | 说明 |
| :--- | :--- | :--- |
| `POST` | `/api/v1/chat/ask` | RAG 问答主接口（含 Query 改写、意图识别、混合检索与溯源输出） |
| `POST` | `/api/v1/chat/feedback` | 提交问答正负反馈（`good` / `bad`） |
| `POST` | `/api/v1/documents/upload` | 上传 PDF / Excel / TXT / MD 并执行全自动入库 |
| `GET` | `/api/v1/documents/list` | 查询已索引切片总量 |
| `DELETE` | `/api/v1/documents/{doc_id}` | 删除指定文档及其向量索引 |
| `GET` | `/health` | 组件级健康检查 |
| `GET` | `/metrics` | 运行指标与 P99 延迟快照 |

---

## License

MIT License © 2026 Arvin Liu
