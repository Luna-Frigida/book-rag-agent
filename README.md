# Books Agent · 书籍问答与角色对话

**换模型只需改 `.env` 中对应的 `BASE_URL`、`API_KEY`、`MODEL`，然后重启。**
复制 `.env.example` 为 `.env`，先填聊天和向量服务。重排默认关闭，按需在 `config.toml` 将
`[rerank]` 下的 `enabled` 改为 `true` 并填写重排服务。程序自动匹配常用接口和向量维度。

支持 EPUB / TXT 书籍。当前默认流程（数量来自 `config.toml`）：

```text
书籍 -> 章节内分块 -> Embedding 模型 -> Chroma 持久化
问题 -> BM25 关键词召回（每路 retrieval_k = 100）------┐
     -> Embedding 模型 -> Chroma 向量召回（100）--------┤
                                                        ↓
     RRF 融合去重 -> 展示前 100 个 -> 可选重排前 rerank_k = 50 个（默认关闭）
     -> 取前 top_k = 20 个 -> LlamaIndex 补同章原文 -> LLM 带引用回答
```

`config.toml` 保存所有非敏感运行参数；`.env` 只保存三类模型的连接信息；
`app/prompts.py` 集中保存全部提示词。Embedding 用于建库和每次问题向量化，
启用后，Reranker 只在查询时为候选原文评分，LLM 最后根据原文回答，检索阶段不会先生成一份答案。

## 配置与目录职责

| 位置 | 职责 |
| --- | --- |
| `.env` | **只放连接信息**：每类模型各一组 `BASE_URL + API_KEY + MODEL`，共 9 个字段 |
| `.env.example` | 9 个连接字段的模板；本地模型也提供非空占位密钥 |
| `config.toml` | **全部非敏感运行参数**：重排开关、超时、分块、RAG 数量、路径、本地模型参数等 |
| `app/prompts.py` | **全部提示词与模板**：RAG、追问改写、引用重试、人物档案、场景路由与演绎、Embedding 指令、Qwen3 Reranker 模板 |
| `app/config.py` | 读取并校验 `.env + config.toml`，生成不可变 `Settings` |
| `app/ingestion/` | EPUB/TXT 解析、分块、显式导入与续建 |
| `app/retrieval/` | BM25、Chroma、章节范围、RRF 融合与重排 |
| `app/rag/` | 书籍问答、证据上下文、追问改写及引用检查 |
| `app/agents/` | 角色档案提取、LangGraph 场景对话和 SQLite |
| `app/inference/`、`app/llm/` | Embedding / Reranker 适配器与 OpenAI 兼容聊天客户端 |

### `.env`：三组连接信息

`.env` 只读取以下 9 个字段，一组对应一个模型服务：

| 模型用途 | BASE_URL | API_KEY | MODEL |
| --- | --- | --- | --- |
| 聊天回答（OpenAI 兼容） | `LLM_BASE_URL` | `LLM_API_KEY` | `LLM_MODEL` |
| 向量化 | `EMBEDDING_BASE_URL` | `EMBEDDING_API_KEY` | `EMBEDDING_MODEL` |
| 重排 | `RERANK_BASE_URL` | `RERANK_API_KEY` | `RERANK_MODEL` |

```dotenv
LLM_BASE_URL="https://your-llm-endpoint.example/v1"
LLM_API_KEY="your-llm-api-key"
LLM_MODEL="your-chat-model"

EMBEDDING_BASE_URL="http://127.0.0.1:11434"
EMBEDDING_API_KEY="local-placeholder-key"
EMBEDDING_MODEL="qwen3-embedding:0.6b"

RERANK_BASE_URL="http://127.0.0.1:11434"
RERANK_API_KEY="local-placeholder-key"
RERANK_MODEL="B-A-M-N/qwen3-reranker-0.6b-fp16:latest"
```

- 真实配置复制 `.env.example` 为 `.env` 后修改；`.env` 已被 `.gitignore` 忽略。
- 每个启用的服务填写一组非空的 `BASE_URL / API_KEY / MODEL`。本地无鉴权服务沿用占位密钥。
  **重排默认关闭**，可以省略全部 `RERANK_*` 字段。仅导入书籍时只需 Embedding 连接。
- 进程环境变量可覆盖上述 9 个连接字段，便于容器化部署；`config.toml` 中的
  重排开关、超时、RAG 和路径等参数**不受进程环境变量影响**。
- `.env` 中旧的 `RAG_*`、`EMBEDDING_DIMENSIONS`、`LLM_TIMEOUT` 等变量不再读取。
- 旧的 `key.env` 不再被代码或文档使用，仅保留为历史文件；确认 `.env` 迁移完整后可自行删除。

### `config.toml`：全部非敏感配置

完整可编辑模板见项目根目录的 `config.toml`。主要配置表如下：

```toml
[llm]
timeout = 60
temperature = 0.2

[rerank]
enabled = false

[local_model]
context_length = 4096
keep_alive = "10m"

[paths]
# 相对路径按 config.toml 所在目录解析，也可以填写绝对路径。
books_dir = "data/books"
index_dir = "data/index"
# chroma_dir = "F:/your-data/books-chroma"

[chroma]
collection = "books"

[rag]
# 两路各召回 retrieval_k 个，RRF 融合后最多重排 rerank_k 个，再取前 top_k 个作为参考资料。
retrieval_k = 100
rerank_k = 50
rrf_constant = 60
top_k = 20
max_context_chars = 12000
context_mode = "llamaindex"  # llamaindex 或 original
quality_mode = "enhanced"    # enhanced 或 baseline
chunk_size = 1000
chunk_overlap = 150
max_history_messages = 6
min_similarity = 0.0
```

- `config.toml` 会校验 TOML 语法、未知配置表/项、字段类型、数值范围、provider 和集合名；
  错误统一以 `ConfigError` 报告，并指向具体表与字段。
- 相对路径以 `config.toml` 所在目录为基准解析，不依赖启动时的工作目录。
- 修改 `.env` 或 `config.toml` 后重启程序生效。

### 换模型

例如，将向量服务从本地 Ollama 换成 OpenAI，在 `.env` 中只替换这三行：

```dotenv
EMBEDDING_BASE_URL="https://api.openai.com/v1"
EMBEDDING_API_KEY="your-embedding-key"
EMBEDDING_MODEL="text-embedding-3-small"
```

重启后，如果程序提示索引不匹配，在交互界面输入 `/ingest all`。换聊天模型、切换重排开关或更换重排服务无需重建索引。

| 服务 | BASE_URL 示例 | 支持的接口 |
| --- | --- | --- |
| 聊天 | `https://api.openai.com/v1` | OpenAI 兼容 Chat Completions |
| 向量 | `http://127.0.0.1:11434` | Ollama 原生 `/api/embed` |
| 向量 | `https://api.openai.com/v1`、`https://api.siliconflow.cn/v1` | OpenAI 兼容 `/embeddings` |
| 重排 | `https://api.cohere.com/v2`、`https://api.jina.ai/v1`、`https://api.siliconflow.cn/v1` | 返回 `results[].index` 和 0～1 `relevance_score` 的批量 `/rerank` |
| 重排 | `http://127.0.0.1:11434` | Ollama Qwen3，要求 `/api/generate` 支持 yes/no token 概率 |

- 可以填写服务商给出的版本前缀或完整操作地址。只填根地址时，聊天和常见远程接口默认补 `/v1`，
  Cohere 官方重排补 `/v2`，11434 端口的向量和重排优先使用 Ollama 原生接口。
  反向代理有自定义路径时，请填写包含完整前缀的地址。
- 自动模式在每个书库实例首次需要向量时用短文本 `test` 获取实际输出维度。空书库启动不请求模型。
  重排用第一批候选确认路由。服务可能对请求计费；使用远程模型会向对应服务商发送问题或书籍片段。
- 对于不确定的根地址，仅当接口路径不存在或方法不支持时才尝试同一服务下的其他常用路径。
  鉴权失败、超时或服务故障时不会换路径重试。
- 关闭重排时，直接按 BM25 和向量检索的 RRF 融合顺序取前 `top_k` 条。重排初始化失败会提示并使用混合检索，
  修正配置后重启。重排请求失败或结果无效时显示 `【重排警告】`，本轮沿用 RRF 顺序继续回答，
  下一次检索会重新尝试。Embedding 和索引错误仍正常报错。

#### 从旧配置升级

使用新版 `config.toml` 时保留自己的 `.env` 即可。如保留旧版 TOML，删除 `[embedding]` 下的
`provider`、`dimensions` 和 `[rerank]` 下的 `provider` 即可启用自动识别。旧版显式配置仍会固定对应参数。
旧配置省略 `enabled` 时沿用开启行为。`[embedding].batch_size`、`[embedding].timeout`、`[rerank].timeout`
仍可选填，默认分别为 8、180 秒和 180 秒。

仅自行启动本机 Windows Vulkan 进程时需要显式指定程序和权重文件。将已有的 `[rerank]` 表改为：

```toml
[rerank]
enabled = true
provider = "llamacpp_vulkan_qwen3"
vulkan_server = "路径/到/llama-server.exe"
model_file = "路径/到/qwen3-reranker.gguf"
vulkan_device = "Vulkan0"
```

此模式仍需填写三项连接字段，实际请求使用动态回环端口。Ollama 查询向量生成后释放显存供重排使用。

## 直接运行

1. 确认 `.env` 中已启用的连接信息完整且密钥非空；本地 Ollama 需先启动并准备对应模型。
2. 将 EPUB 或 TXT 放到 `config.toml` 中 `books_dir` 指向的目录（默认 `data/books/`），
   支持子目录和大小写扩展名。
3. 使用虚拟环境解释器 `.venv/Scripts/python.exe`（macOS/Linux 为 `.venv/bin/python`），从项目根目录运行 `main.py`，无需命令行参数。
4. 已入库的书可以直接问答。要加入新书时，输入 `/ingest`，选择书籍编号。

依赖统一安装到已有虚拟环境，见 `requirements.txt`，不要另建环境。
安装会读取 `constraints.txt`，保持与父级环境中 CrewAI、现有 OpenTelemetry 依赖兼容。
导入长篇书籍时会显示批次进度。每批完成就写入 Chroma，中断后用 `/ingest` 再选该书即可续建。
整本书成功导入后才提交索引。新书放进目录后可以暂缓处理，已入库的书可以继续聊。
聊天或 Embedding 单次失败后保留输入循环。重排失败时提示并继续使用混合检索。
BM25 倒排索引在启动或 `/reload` 时由当前书籍清单中的片段构建，在输入循环中复用。
首次运行会按 `.env` 与 `config.toml` 初始化。重排连接字段缺失时会提示并跳过重排。

| 命令 | 作用 |
| --- | --- |
| `/ingest` | 列出书籍文件，选择一本导入。输入 `all` 同步整个目录 |
| `/reload` | 重新读取已入库的索引 |
| `/clear` | 清空对话历史 |
| `/books` | 列出已经入库的书 |
| `/role` | 选书、章节、角色与场景，开始演绎对话 |
| `/scenes` | 查看并恢复保存的场景 |
| `/profile` | 查看当前角色档案及原文证据 |
| `/qa` | 回到书籍问答 |
| `/help` | 查看命令 |
| `/exit`、`/quit` | 退出，也支持 Ctrl+C |

也可以用 `/ingest "D:/Books/一本书.epub"` 导入外部文件，或用 `/ingest all` 迁移已有索引。

## 角色场景

输入 `/role` 后选一本已入库的书，指定剧情上限（含该章），再填写角色名和相遇场景。
例如选《逆天邪神》第 1 章，角色填「萧澈」，场景填「我是大婚前来拜访你的客人」。
可用逗号分隔原文中出现的别名，辅助寻找角色的台词和行动。

人物档案从所选范围内的多个出场片段取样。每条性格、关系或说话习惯的观察带有章节、片段 ID 和经程序核对的原文摘录。
同书同版本、同一剧情上限和角色名称组合可以复用档案。档案、场景设定及已完成的对话轮次保存在
`data/index/characters.sqlite3`。重启后用 `/scenes` 恢复，模型会收到最近 8 轮对话。

LangGraph 每轮加载场景与历史，判断是直接接话还是查原著，然后生成角色回复并保存该轮。
查原著时，BM25 和 Chroma 都先按书籍和剧情上限过滤，再走 RRF 与可选重排。
假想情节作为场景历史传给模型。角色能否知道某件原著事实以及回复是否泄露模型已有的后续剧情，仍取决于模型遵守提示词的效果。
角色档案提取、场景路由和角色回复分别使用 `app/prompts.py` 中的
`PROFILE_EXTRACTION_SYSTEM_PROMPT`、`SCENE_ROUTE_SYSTEM_PROMPT`、`SCENE_ROLE_REPLY_SYSTEM_PROMPT`。

## 对照测试 LlamaIndex

`main.py` 默认使用 `[rag].context_mode = "llamaindex"`。LlamaIndex 按书籍、章节和片段顺序连接已有正文，
复用 Chroma 向量。检索后给每个命中补入同章节相邻的前后各一块，受 `[rag].max_context_chars` 限制。
相连片段按原书顺序合并，去掉已识别的切块重叠，并显示片段范围。
终端的 `【LLM 请求内容】` 会显示补充后实际发给模型的原文。

要和原版对照，在 `config.toml` 把 `[rag].context_mode` 设为 `"original"` 并重启，用同一个问题分别提问；
改回 `"llamaindex"` 可重新启用上下文扩展。`search` 子命令用于检查混合召回和重排，
`ask` 和连续问答会组装回答上下文。

## 问答质量与对照评测

`main.py` 默认使用 `[rag].quality_mode = "enhanced"`。把明确的单章范围放在问题开头，
比如「序章里，云澈为什么跳下绝云崖？」或「《逆天邪神》第八百八十章中，云澈为什么跳下绝云崖？」。
系统会在 BM25 和 Chroma 召回时同时限定章节，以免相似情节混入本轮证据。请输入书库中的实际书名。
跨章、章节范围和「某章之后」仍走全书检索。

连续问答中，识别到「那他后来怎么样？」一类指代追问时，会用最近几条对话生成独立的检索问题。
`[rag].max_history_messages` 控制带入问答的最近消息条数（不是轮数）。终端显示采用的问题，改写失败时沿用原问。
使用 LlamaIndex 时，资料组装给同章前后文预留约三分之一的字符预算，剩余空间再纳入其他检索命中。
回答的引用编号缺失或超出本轮资料范围时，使用同一份原文重试一次。编号检查只覆盖引用格式和范围。

在 `config.toml` 把 `[rag].quality_mode` 设为 `"baseline"` 并重启，可以关闭这组增强功能做对照。
它和 `[rag].context_mode` 是两个开关，评测时可保留 LlamaIndex。

评测使用已有书库、当前配置的模型 API，以温度 0 跑两版。题集标注了预期章节、证据关键词、答案要点词和超出书库范围的反例。

```powershell
..\.venv\Scripts\python.exe evaluation/run.py --output data/index/novelqa-evaluation.json
```

报告逐题记录最终检索证据命中（`evidence_in_retrieved`）、重排证据命中（未执行或降级时为 null）、实际发给模型的证据命中、章外资料数、各阶段耗时、引用编号检查和最终回答。
可用 `--cases` 传入新题集，或用 `--mode enhanced` 只看增强版。

| 《逆天邪神》小样本对照 | 基线 | 增强 |
| --- | ---: | ---: |
| 预期章节和证据词同时出现在回答上下文 | 3 / 4 | 4 / 4 |
| 三道单章题混入的章外资料总数 | 26 | 0 |
| 三道单章题的端到端耗时中位数 | 24.81 秒 | 12.99 秒 |
| 查询不存在的第 999999 章 | 调用回答模型 | 跳过回答模型 |

以上为前期小样本初测记录；调整模型、检索数量或提示词后应重新评测。
关键词匹配只能用来定位回归，事实是否准确、引用是否支撑结论，还要逐题对读原文。

用于实习展示时，建议按下面的优先级往下做：

1. 标注 30–50 道独立题，覆盖局部事实、同一人物的相似事件、跨章因果、多轮追问和证据不足。为每题写出金标准章节、证据片段及答案要点，留出一批题做最终验收。报告 Recall@K、证据覆盖率、人工评定的回答正确率和引用支持率，以及 P50/P95 延迟。
2. 分别关闭章节过滤、追问改写和前后文扩展，测清每项改动对正确率和耗时的影响。用错例决定下一步优先做场景级切块，还是对跨章问题引入分步检索和章节摘要。
3. 做一个可复跑的演示。选一段可公开分享的小说文本，准备一条从建库到评测的运行说明。演示同一人物的两次相似事件，展示原文、引用和前后对照结果。

## 运行输出与 LLM 请求

IDE 直接运行 `main.py` 时默认实时输出，无须额外参数，也不会为状态提示额外请求 LLM。
以下示例已启用重排，数量对应 `config.toml` 的当前默认值 `retrieval_k = 100`、`rerank_k = 50`、`top_k = 20`：

```text
【本轮问答】开始：混合检索 → 整理资料 → LLM 回答
【关键词检索】开始：BM25 查找关键词匹配片段，最多 100 个
【关键词检索】完成：召回 100 个片段（... 秒）
【向量检索】开始：Embedding + Chroma，最多 100 个
【问题向量化】开始：调用 Embedding 模型生成本次问题向量
【问题向量化】完成：向量维度 1024（... 秒）
【Chroma 查询】完成：得到 100 个片段（... 秒）
【混合融合】完成：合计 200 条命中，去重后 131 个，展示前 100 个，选取 50 个（... 秒）
【混合检索结果】共 100 个片段（按排名顺序，全文如下）：
  [1] 《书名》 / 章节标题 (RRF=..., 关键词=..., 向量=...)
      定位：...
      完整原文……
  ...（逐个输出，包含第 100 个片段的完整原文）
【重排】完成：保留 20 个片段供回答使用（... 秒）
【重排最终结果】共 20 个片段（按排名顺序，全文如下）：
  ...（书名、章节、各项分数、定位和完整原文）
【整理资料】完成：16 个片段，参考资料共 ... 字符（... 秒）
【LLM 回答】开始：调用配置的聊天模型，基于原文生成带引用的回答
【LLM 请求内容】以下为实际发送的完整消息，按发送顺序排列：
--- 消息 1 / role=system（系统提示词）---
你是一个基于指定书籍回答问题的知识库助手。
...（完整系统提示词）
--- 消息 2 / role=user（用户消息）---
请结合系统提示词、下面经检索筛选的参考资料，以及用户问题作答。
...（重排后的参考原文和本次用户问题）
【LLM 回答】完成：回答已生成，共 ... 字符（... 秒）
【本轮问答】完成（... 秒）
助手>
大模型返回的实际回答
```

数字仅为示例，实际数量由 `config.toml` 决定。输出中的向量检索包含其内部的问题向量化和 Chroma 查询，时间不能重复相加。
混合结果默认显示融合去重后的前 `retrieval_k` 个片段，不是两路分别重复打印；不足时展示实际数量。
原文不做摘要或省略。显示数量与模型重排数量独立，当前最多对融合后的前 `rerank_k` 个候选评分，最终取前 `top_k` 个。
不打印重排开始和逐条进度，只输出重排完成后的最终结果。
失败时会标记失败阶段并保留下一次输入；空知识库或没有候选时会提示跳过 LLM。
LLM 请求预览在实际调用前输出，复用同一份 messages，包含 system、保留的历史消息和本次 user 消息；
本次 user 消息中的原文受上下文预算控制，与实际发送内容一致。仅输出消息正文，不打印认证密钥。
最后显示模型返回的回答。阶段提示是运行日志，不是发送给模型的提示词。

全部提示词集中在 `app/prompts.py`：

| 提示词 / 模板 | 用途 |
| --- | --- |
| `RAG_SYSTEM_PROMPT`、`RAG_EVIDENCE_RULES`、`RAG_USER_PROMPT_TEMPLATE` | 书籍问答系统提示、增强证据规则和用户模板 |
| `CITATION_RETRY_SUFFIX_TEMPLATE` | 引用编号检查失败后的重试附加说明 |
| `FOLLOWUP_REWRITE_SYSTEM_PROMPT` | 把指代追问改写为独立检索问题 |
| `PROFILE_EXTRACTION_SYSTEM_PROMPT` | 从原文提取带证据的角色档案 |
| `SCENE_ROUTE_SYSTEM_PROMPT`、`SCENE_ROLE_REPLY_SYSTEM_PROMPT` | 场景路由与角色回复 |
| `EMBEDDING_QUERY_INSTRUCTION`、`EMBEDDING_QUERY_PROMPT_TEMPLATE` | 查询向量任务指令与拼接模板 |
| `QWEN3_RERANK_PREFIX`、`QWEN3_RERANK_SUFFIX` | Qwen3 Reranker 官方 yes/no 模板 |

模板函数（`build_rag_system_prompt`、`build_rag_user_prompt`、`build_embedding_query_prompt`、
`build_citation_retry_prompt`、`qwen3_rerank_prompt`）也位于 `app/prompts.py`。

作为库使用时默认只记录降级警告，需要日志可包裹调用：

```python
from app.progress import progress_scope

with progress_scope(lambda message: print(message, flush=True)):
    answer = service.ask("你的问题")
```

## 模型调用与适配器

业务层依赖 `app/inference/base.py` 中的协议，实际 HTTP 格式留在适配器内部：

```python
from app.config import load_settings
from app.inference.factory import create_embedding_model, create_reranker

settings = load_settings()
settings.validate_llm()
settings.validate_embedding()
settings.validate_rerank()

embedding = create_embedding_model(settings)
reranker = create_reranker(settings)

vectors = embedding.embed_documents(["文档一", "文档二"])  # float32 [N, D]，归一化
query_vector = embedding.embed_query("检索问题")          # float32 [D]，归一化
if reranker is not None:
    ranked = reranker.rerank("检索问题", ["文档一", "文档二"], top_n=2)
# 每项为 RerankResult(index, relevance_score, score_method, score_bounds)
```

- `OllamaEmbedding` 使用 `EMBEDDING_*` 连接，通过 `/api/embed` 请求，并携带
  `Authorization: Bearer <EMBEDDING_API_KEY>`。
- `OllamaQwen3Reranker` 使用 `RERANK_*` 连接，通过 `/api/generate` 请求，并携带
  `Authorization: Bearer <RERANK_API_KEY>`。
- `LlamaVulkanReranker` 使用 `config.toml` 中的 `vulkan_server`、`model_file`、
  `vulkan_device`、`num_gpu`、`strict` 等参数，通过 `RERANK_API_KEY` 为本地
  `llama-server` 和客户端设置同一个密钥。
- `LLMClient` 使用 `LLM_*` 连接 OpenAI 兼容接口；`LLM_MODEL` 映射为 `Settings.llm_model`
  （兼容旧代码别名 `llm_model_id`）。

Vulkan 后端通过 llama.cpp 的 `/completion` 获取官方提示下的 `yes` 和 `no` token 概率。
两者都存在时为 `exact_yes_no`；只缺一个时为 `top20_bound_midpoint`，保留概率上下界并以中点排序。
`[rerank].strict = true` 要求同时取得精确的 `yes` 和 `no` 概率；关闭严格模式后，缺一项时可以估算，两项都缺失时评分失败。
界面分别显示 BM25、向量、RRF 融合和重排分数；某一路未命中则不显示该通道分数。
估计重排分数还显示区间。区间重叠不能保证候选的严格先后顺序，这些分数也不是事实置信度。

## 混合检索与开销控制

- BM25 使用中文单字/双字片段和英文单词构建紧凑倒排表，补充人名、地名、招式等字面匹配。
  查询只访问匹配词的倒排表，不逐个片段扫描整本书；没有新增分词或推理服务依赖。
- 两路使用同一份已提交的书籍清单，未完成导入和旧版本不会出现在关键词通道。
- `[rag].retrieval_k` 是**每个通道**的召回数量；`[rag].rerank_k` 是融合后送重排的数量。
  默认同时展示融合后的前 `retrieval_k` 个片段；请求数量超过该值时相应扩大展示范围。
  同一片段出现在两路时按稳定 ID 去重，只重排一次；不同片段即使正文相似也不会擅自合并。
- RRF 按名次计算 `sum(1 / (rrf_constant + rank))`，默认两路等权，不直接相加量纲不同的 BM25 与余弦分数。
  RRF 分数通常很小，不能与余弦/重排分数使用同一阈值。
- GPU 重排逐条打分，耗时随候选数增加。启用重排后默认两路各召回 100 个，只重排融合后的前 50 个，
  最后选 `[rag].top_k` 个（默认 20）；请求的 top-k 大于 `rerank_k` 时会自动扩大召回和重排数量。
  这限制了模型评分次数，也可能丢弃融合名次靠后的正确片段，应使用真实小说问题评估后调参。
- `[rag].min_similarity` 只筛选向量通道，不筛选 BM25 或 RRF。单路没有命中时仍可使用另一通道；
  服务报错则明确报告失败，不会静默降级。
- 普通问答通常只为生成回答调用聊天 API。增强模式在识别到短追问或发现引用异常时，可额外调用 API。

调参时先看各阶段耗时，再检查正确段落是否出现在最终来源中。
修改 `config.toml` 中的 `[rag].retrieval_k`、`[rag].rerank_k`、`[rag].rrf_constant`、`[rag].top_k` 后重启即可，
这些查询配置不触发书籍重新 embedding。当前方案已通过小样本链路测试，小说准确率仍需独立评估。

## Chroma 持久化与旧索引

- 默认数据库：`data/index/chroma/`（可用 `[paths].chroma_dir` 指定），使用 `PersistentClient`，不需要额外启动 Chroma 服务器。
- 分块正文、章节/书名/定位元数据和向量都保存在 Chroma。查询使用余弦距离的 HNSW 向量检索。
- `data/index/index.json` 保留为书籍清单与可迁移的正文快照，兼容旧 v1/v2 索引，不再用于内存矩阵检索。
- 旧 `embeddings.sqlite3` 保留，但不再读取或写入，768 维远程向量不会混入 1024 维本地集合。
- 集合名称为 `[chroma].collection + 处理配置签名`，包含 provider、模型名、向量维度、查询指令和分块配置。
  更换向量模型、查询指令或分块参数会创建新集合并重新建库；更换重排模型不重建文档向量。
- 每批 upsert 使用稳定分块 ID，支持断点续建。整书成功后才提交 JSON 清单，查询只检索清单中的书籍版本。
  未完成导入和被替换旧版本即使仍保留在 Chroma，也不会作为当前结果返回。
- 为保留恢复能力，不自动物理删除旧版本和旧集合；后续书库增大时可以增加清理功能。
- 移走源文件不会自动删除已入库书籍。只有旧 JSON、找不到原文件时会沿用旧分块生成向量并提示。
- 使用同一模型名覆盖了底层权重时，请修改 `[chroma].collection` 或模型别名，以生成独立集合。

## 书籍分块与格式扩展

EPUB 按 spine 阅读顺序提取 XHTML 正文和章节标题，不支持 DRM。TXT 支持 UTF-8、GB18030/GBK、
带 BOM 的 UTF-16/UTF-32，识别「第一章」「第1章」「Chapter 1」等独占一行的标题。

默认每块最多 1000 **字符**，重叠预算 150 字符（`[rag].chunk_size` / `chunk_overlap`）；字符不是 token。
章节之间不混块，优先段落、句末，其次空白；只有超长句才硬切。
尾块不足约 30% 预算时提前调整上一块边界，原本很短的章节保留短块。
向量和重排输入都使用「书名 + 章节名 + 正文」，仅模型名含 Qwen3 的 Ollama 查询向量另加 `EMBEDDING_QUERY_INSTRUCTION` 任务指令。
这是中文书籍的初始参数，应结合自己的问题样本评估，而非宣称对所有书最优。

新增格式：实现 `parse_xxx(path: Path) -> Book`，注册到 `app/ingestion/loaders.py` 的
`BOOK_LOADERS`，修改解析规则时更新 `LOADER_VERSION`。其余流程不依赖具体书籍格式。

## 调试和测试

日常只需 IDE 运行 `main.py`。仍保留 `ingest`、`ask`、`search`、`chat`、`books` 脚本入口。
`search` 执行混合检索和可选重排，但不调用聊天模型；`ask/search` 要求先完成书库同步。

```powershell
# 在项目根目录激活虚拟环境后运行
python -m pip install -r requirements.txt
python -m unittest discover -s evaluation -v

# 只检查真实 .env + config.toml 能否通过已启用服务的连接校验，不发起模型请求
python -c "from app.config import load_settings; s=load_settings(); s.validate_llm(); s.validate_embedding(); s.validate_rerank(); print('config ok')"
```

`evaluation/test_adapters.py` 使用模拟 HTTP 接口和临时 Chroma 书库，覆盖批量向量顺序、
自动路由、维度检测、索引迁移、重排开关、请求鉴权、失败回退、章节过滤和服务恢复，无需真实 API 密钥。
