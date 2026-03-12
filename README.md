# Arctic Tern

`Arctic Tern` 是一个面向 `Cessna Model 172S NAV III` 飞行手册知识问答的 Web 应用。当前仓库已经从 `Gradio` 展示层迁移到：

- `backend/`: `FastAPI` API 服务
- `frontend/`: `Next.js 15 + Tailwind CSS` Web 前端
- 根目录核心模块：继续复用现有的抽取、存储、检索逻辑

核心知识处理链仍然来自：

- [knowledge_generation.py](/Users/joshua/Projects/毕业设计/qa_c172s_v1/knowledge_generation.py)
- [knowledge_storage.py](/Users/joshua/Projects/毕业设计/qa_c172s_v1/knowledge_storage.py)
- [knowledge_retrieval.py](/Users/joshua/Projects/毕业设计/qa_c172s_v1/knowledge_retrieval.py)

## 项目结构

```text
qa_c172s_v1/
├── backend/
│   ├── app/
│   │   ├── api/routes/
│   │   ├── core/
│   │   ├── models/
│   │   ├── services/
│   │   └── main.py
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── app/
│   ├── components/
│   ├── lib/
│   ├── public/
│   ├── types/
│   ├── .env.example
│   ├── package.json
│   └── tailwind.config.ts
├── scripts/
│   └── dev.sh
├── knowledge_generation.py
├── knowledge_storage.py
├── knowledge_retrieval.py
├── prompt_v1.md
└── runtime_data/
```

## 当前能力

- Markdown 手册切分与三元组抽取
- 实体向量索引构建
- Neo4j 图谱写入
- 基于“问题解析 -> 实体向量召回 -> Neo4j 局部扩展 -> chunk 重排”的 RAG 问答
- Web 端会话历史、本地会话缓存、Recent Chats 删除

## 检索链路

当前问答主链路是：

1. 用户提问
2. 大模型解析问题关键词与焦点实体
3. 用实体向量库做余弦相似度召回，锚定候选实体
4. 用 Neo4j 对锚点做局部图扩展
5. 基于图命中结果重排 chunk
6. 大模型结合图证据与文本证据生成回答

如果没有可用缓存文档，或者用户选择直接问答，则回退到直接大模型回答。

## 数据目录

所有处理后的本地数据统一放在：

- [runtime_data/Cessna Model 172S NAV III](/Users/joshua/Projects/毕业设计/qa_c172s_v1/runtime_data/Cessna%20Model%20172S%20NAV%20III)

目录结构：

```text
runtime_data/Cessna Model 172S NAV III/
├── <doc_id>/
│   ├── chunks.json
│   ├── extracted_kg.json
│   ├── faiss.index
│   └── faiss_metadata.json
└── __automerge__/
    ├── chunks.json
    ├── extracted_kg.json
    ├── faiss.index
    └── faiss_metadata.json
```

说明：

- 单个文档缓存放在 `<doc_id>/`
- `__automerge__` 是自动合并知识库缓存，供前端“Database Selection”默认库使用

## API

当前后端提供这些接口：

- `GET /health`
- `GET /documents`
- `POST /documents/process`
- `POST /chat`

### `GET /health`

返回：

```json
{
  "status": "ok",
  "chat_provider": "zhipu",
  "chat_model": "glm-5",
  "workspace": "qa_c172s_v1"
}
```

### `GET /documents`

返回当前缓存文档列表，以及自动合并知识库状态。

返回字段：

- `documents`
- `auto_bundle_available`
- `auto_bundle_doc_count`
- `auto_bundle_label`

### `POST /documents/process`

请求：

```json
{
  "markdown_path": "/absolute/path/to/file.md",
  "store": true
}
```

响应字段：

- `doc_id`
- `chunks_path`
- `extracted_path`
- `chunk_count`
- `entity_count`
- `relation_count`
- `entity_vector_count`
- `neo4j_status`
- `warnings`

### `POST /chat`

请求：

```json
{
  "message": "起飞滑跑中发动机失效的处置步骤是什么？",
  "source": "auto",
  "document_id": null,
  "history": []
}
```

响应：

```json
{
  "reply": "……",
  "mode": "rag",
  "source_label": "Cessna Model 172S NAV III",
  "document_id": null,
  "graph_mode": "图数据库模式",
  "evidence_chunk_ids": ["chunk_C3S1_00001"],
  "warning": null
}
```

其中：

- `source = "auto"`：使用自动合并知识库
- `source = "direct"`：跳过 RAG，直接大模型回答
- `source = "document"`：只对指定 `document_id` 做 RAG

## 本地运行

### 方式一：一键同时启动前后端

如果你不想手动开两个终端，直接在仓库根目录运行：

```bash
cd /Users/joshua/Projects/毕业设计/qa_c172s_v1
./scripts/dev.sh
```

脚本会：

- 自动加载 `backend/.env`
- 优先使用 `backend/.venv/bin/python`
- 启动后端 `8000`
- 启动前端 `3000`
- 退出时一起关闭两个进程

前提：

- `backend/.env` 已配置好
- `backend/.venv` 已安装依赖
- `frontend/` 已执行 `npm install`

如果你在 macOS 上希望直接双击启动，也可以使用：

- [Arctic Tern.command](/Users/joshua/Projects/毕业设计/qa_c172s_v1/Arctic%20Tern.command)

### 方式二：分别启动

#### 1. 启动后端

```bash
cd /Users/joshua/Projects/毕业设计/qa_c172s_v1/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

然后编辑 `backend/.env`，至少配置：

```bash
ZHIPU_API_KEY=你的智谱 Key
POH_CHAT_PROVIDER=zhipu
POH_CHAT_MODEL=glm-5
POH_EMBEDDING_PROVIDER=ollama
POH_EMBEDDING_MODEL=bge-m3
POH_OLLAMA_BASE_URL=http://localhost:11434
POH_WORKSPACE=qa_c172s_v1
POH_LLM_MAX_CONCURRENCY=3
POH_LLM_RESPONSE_MAX_TOKENS=16384
POH_DIRECT_CHAT_TEMPERATURE=0.3
POH_DIRECT_CHAT_MAX_TOKENS=2048
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=你的 Neo4j 密码
BACKEND_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

注意：后端不会自动读取 `.env`，手动启动时需要先把它导入到当前 shell：

```bash
set -a
source .env
set +a
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

后端健康检查：

- [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

#### 2. 启动前端

```bash
cd /Users/joshua/Projects/毕业设计/qa_c172s_v1/frontend
npm install
cp .env.example .env.local
```

设置：

```bash
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

启动：

```bash
npm run dev
```

前端地址：

- [http://127.0.0.1:3000](http://127.0.0.1:3000)

## 前端当前交互

当前 Web 界面是桌面优先的双栏 AI Chat：

- 左侧 sidebar
  - `New Chat`
  - `Database Selection`
  - `Recent Chats`
- 右侧主聊天面板
  - 左上角 Arctic Tern logo
  - 空态提示与居中输入框
  - 会话状态下的消息列表
  - 底部固定输入框

当前 `Database Selection` 只保留一个总库：

- `Cessna Model 172S NAV III`

`Recent Chats` 支持：

- 新建会话
- 切换会话
- 删除单条会话
- 浏览器本地持久化

## 前后端联通

前端通过 `NEXT_PUBLIC_API_BASE_URL` 请求后端。

本地开发默认：

- 前端：`http://127.0.0.1:3000`
- 后端：`http://127.0.0.1:8000`

如果前端提示 `Failed to fetch`，优先检查：

- 后端是否真的在运行
- 当前后端进程是否拿到了 `ZHIPU_API_KEY`
- `NEXT_PUBLIC_API_BASE_URL` 是否正确
- Neo4j 是否可连接

## 处理文档

当前前端主界面不直接展示文档处理面板。文档处理建议通过后端接口完成：

```bash
curl -X POST http://127.0.0.1:8000/documents/process \
  -H "Content-Type: application/json" \
  -d '{
    "markdown_path": "/absolute/path/to/file.md",
    "store": true
  }'
```

处理成功后，数据会写入：

- `runtime_data/Cessna Model 172S NAV III/<doc_id>/`

随后前端会在 `GET /documents` 和自动合并知识库中识别到它。

## 当前默认配置

- 聊天模型：`zhipu / glm-5`
- embedding：`ollama / bge-m3`
- 抽取并发：`3`
- 抽取输出上限：`16384`
- 直接问答温度：`0.3`

## 备注

- [gradio_app.py](/Users/joshua/Projects/毕业设计/qa_c172s_v1/gradio_app.py) 仍保留在仓库里，但当前 Web 主入口已经不是 Gradio
- 如果你只想使用 Web 版本，主要关注 `backend/`、`frontend/` 和根目录 3 个核心知识模块即可
