# NL2SQL Experiment

这是一个关于自然语言转 SQL (Text-to-SQL) 的实验性项目。
核心目标是测试并评估以 **DeepSeek-v3.2** 为核心的多种 Text-to-SQL 策略（包括 Baseline, Chain-of-Thought, Agentic Workflow 等）在标准数据集上的准确率。

## 📂 文档索引 (Documentation)

### 1. 项目定义
- **[项目目标](文档/项目定义/项目目标.md)**: 详细描述了实验的核心目标、待测试的策略（如 Agent 角色拆解）、以及使用的测试数据集。

### 2. 项目管理
- **[开发规则](开发规则.md)**: 包含项目的文件结构规范、开发流程（6阶段法）及编码原则。
- **[任务列表 (Todo)](todo.md)**: 当前项目的待办事项与进度追踪。
- **[历史与规划](开发状况、历史与规划.md)**: 记录项目的开发日志、当前状态概览及未来规划。

### 3. 项目研究
- **[评估流程研究报告](文档/项目研究/评估流程研究报告.md)**: Spider / BIRD / Spider 2.0 / CoSQL 四套评估脚本的机制分析与适配计划。
- **[LLM与框架可行性验证报告](文档/项目研究/LLM与框架可行性验证报告.md)**: GPT-4o-mini / Gemini / DeepSeek API 接入测试，以及 Vanna AI 框架扩展性验证。

### 4. L1 模块设计
- **[数据加载器设计](文档/项目文档/L1/数据加载器设计.md)**: 统一的 Sample / SchemaInfo / DatasetBundle 数据结构及工厂模式加载器设计。
- **[实验日志格式设计](文档/项目文档/L1/实验日志格式设计.md)**: JSONL 日志 Schema，覆盖 Baseline 到 Multi-Role Agent 的全策略记录格式。
- **[向量数据库选型报告](文档/项目文档/L1/向量数据库选型报告.md)**: ChromaDB vs FAISS 选型分析，最终选定 ChromaDB。
- **[数据准备指南](文档/项目文档/数据准备指南.md)**: 各数据集的下载与放置说明。

### 5. L2 模块设计
待补充：文档/项目文档/L2/

## 🚀 当前状态 (Status)

> **当前阶段**: 阶段6 — 综合测试与优化 (Final Review) - **进行中**

已完成的里程碑：
- ✅ 阶段1：项目定义 — 目标、策略、数据集已明确
- ✅ 阶段2：项目研究 — 数据集获取、评估工具链调研、LLM API 验证、框架可行性确认
- ✅ 阶段3：L1 模块定义 — 四大核心模块的高层设计完成
- ✅ 阶段4：L2 模块思路 — 所有模块的详细设计完成
- ✅ 阶段5：模块实现 — 所有核心功能已实现并通过测试
- ✅ 阶段6.6：高级策略实现 — FewShotPro, Workflow, Agent, Vanna 全部实现

当前正式代码模块：
- `src/common/llm_client.py` — 统一 LLM 客户端（GPT-4o-mini / Gemini / DeepSeek）
- `src/data_loader/` — 数据加载器模块（支持 Spider, BIRD, CoSQL, Spider 2.0）
- `src/strategies/` — 策略执行器模块（Direct Baseline, Few-shot, Self-correction）
- `src/evaluator/` — 评估器模块（集成官方评估脚本）
- `src/runner/` — 实验运行器模块（CLI 接口、日志记录、进度追踪）
- `test/` — 完整的单元测试和集成测试（34个测试，全部通过）

## 🛠️ 使用说明 (Usage)

### 环境要求

- Python 3.10+
- 依赖包：见下方安装说明

### 安装步骤

1. **克隆仓库**
```bash
git clone https://github.com/GSY707/NL2SQL_experiment.git
cd NL2SQL_experiment
```

2. **安装依赖**
```bash
pip install tiktoken jsonlines pyyaml openai google-genai
```

3. **配置 API Keys**

创建 `keys.yaml` 文件（参考 `keys.yaml.example`）：
```yaml
api_keys:
  vectorengine: "your-vectorengine-key"
  gemini: "your-gemini-api-key"
  deepseek: "your-deepseek-api-key"
```

4. **准备数据集**

按照 [数据准备指南](文档/项目文档/数据准备指南.md) 下载并放置数据集到 `data/` 目录。

### 基本用法

#### 1. 运行实验

```bash
# 基础实验：在 Spider 数据集上运行 Direct Baseline 策略
python -m src.runner \
  --dataset spider \
  --strategy baseline_direct \
  --model gpt-4o-mini \
  --n-per-difficulty 10 \
  --difficulties easy medium
```

#### 1.1 Vertex 真批处理（成本优先，异步）

`src.scripts.run_batch_test --batch` 只是提高并发，不是云端 Batch API。

如果你要使用 Vertex 的真批处理（GCS 输入/输出，异步任务），请使用新脚本：

```bash
# 第一步：仅生成本地批处理请求 JSONL
python -m src.scripts.run_vertex_batch_submit \
  --dataset spider \
  --strategy baseline_direct \
  --model gemini-3.1-flash-lite-preview \
  --samples 100

# 第二步：上传 + 提交 + 轮询
python -m src.scripts.run_vertex_batch_submit \
  --dataset spider \
  --strategy baseline_direct \
  --model gemini-3.1-flash-lite-preview \
  --samples 100 \
  --input-uri gs://your-bucket/nl2sql/requests/ \
  --output-uri-prefix gs://your-bucket/nl2sql/outputs/ \
  --project-id your-project-id \
  --location us-central1 \
  --upload --submit --wait
```

说明：
- 当前真批处理脚本支持 `baseline_direct` 和 `baseline_fewshot`。
- 请求文件和 manifest 会写入 `log/batch_requests/`。

#### 2. 使用采样

```bash
# 按难度采样：每个难度级别采样 20 个样本
python -m src.runner \
  --dataset spider \
  --strategy baseline_direct \
  --model gpt-4o-mini \
  --n-per-difficulty 20 \
  --difficulties easy medium hard extra
```

#### 3. 使用不同策略

```bash
# Few-shot 策略
python -m src.runner \
  --dataset spider \
  --strategy baseline_fewshot \
  --model gpt-4o-mini \
  --n-samples 100

# Self-correction 策略
python -m src.runner \
  --dataset spider \
  --strategy self_correction \
  --model gpt-4o-mini \
  --n-samples 50

# Few-shot Pro 策略（LLM 自动生成逻辑链参考案例）
python -m src.runner \
  --dataset spider \
  --strategy baseline_fewshot_pro \
  --model gpt-4o-mini \
  --n-per-difficulty 50

# Workflow 策略（三阶段推理）
python -m src.runner \
  --dataset spider \
  --strategy workflow \
  --model gpt-4o-mini \
  --n-samples 50

# Agent 策略（启发式提示词 + 工具使用）
python -m src.runner \
  --dataset spider \
  --strategy agent_heuristic \
  --model gpt-4o-mini \
  --n-samples 50

# Multi-Role Agent 策略（Selector → Decomposer → Refiner）
python -m src.runner \
  --dataset spider \
  --strategy agent_multi_role \
  --model gpt-4o-mini \
  --n-samples 50

# Vanna 策略（RAG 框架）
python -m src.runner \
  --dataset spider \
  --strategy framework_vanna \
  --model gpt-4o-mini \
  --n-samples 50
```

#### 4. 仅评估已有日志

```bash
# 评估之前运行的实验日志
python -m src.runner \
  --evaluate-only \
  --log log/experiments/spider_baseline_direct_gpt-4o-mini_20260208.jsonl
```

#### 5. 断点续跑

实验会自动保存进度到 JSONL 日志文件。如果实验中断，再次运行相同命令会自动从上次中断的地方继续。

### CLI 参数说明

| 参数 | 说明 | 示例值 |
|------|------|--------|
| `--dataset` | 数据集名称 | `spider`, `bird`, `cosql`, `spider2` |
| `--strategy` | 策略名称 | `baseline_direct`, `baseline_fewshot`, `self_correction`, `baseline_fewshot_pro`, `workflow`, `agent_heuristic`, `agent_multi_role`, `framework_vanna` |
| `--model` | LLM 模型 | `gpt-4o-mini`, `gemini-2.0-flash-lite`, `deepseek-chat` |
| `--n-samples` | 总样本数 | `100` |
| `--n-per-difficulty` | 每个难度的样本数 | `20` |
| `--difficulties` | 难度级别列表 | `easy medium hard` |
| `--split` | 数据集划分 | `dev` (默认), `train`, `test` |
| `--evaluate-only` | 仅评估模式 | （开关参数） |
| `--log` | 日志文件路径 | `log/experiments/xxx.jsonl` |

### 输出说明

#### 实验日志

日志保存在 `log/experiments/` 目录，采用 JSONL 格式：
- 文件名格式：`{dataset}_{strategy}_{model}_{date}.jsonl`
- 每行一个 JSON 对象，包含完整的样本信息、预测结果和评估指标

示例日志条目：
```json
{
  "sample_id": "dev_0001",
  "dataset": "spider",
  "db_id": "concert_singer",
  "question": "How many singers do we have?",
  "gold_sql": "SELECT count(*) FROM singer",
  "predicted_sql": "SELECT COUNT(*) FROM singer",
  "status": "success",
  "execution_match": true,
  "exact_match": true,
  "input_tokens": 245,
  "output_tokens": 12,
  "execution_time_ms": 850
}
```

#### 评估报告

评估结果保存在 `log/reports/` 目录：
- 整体准确率（Execution Accuracy, Exact Match Accuracy）
- 按难度分级的准确率统计
- 错误样本分析

## 🧪 测试 (Testing)

运行所有测试：
```bash
python -m pytest test/ -v
```

运行特定模块的测试：
```bash
# 数据加载器测试
python -m pytest test/test_data_loader.py -v

# 策略执行器测试
python -m pytest test/test_strategies.py -v

# 评估器测试
python -m pytest test/test_evaluator.py -v

# 集成测试
python -m pytest test/test_integration.py -v
```

当前测试状态：**34/34 测试通过** ✅

## 📊 支持的数据集

| 数据集 | 支持 | 特性 |
|--------|------|------|
| Spider | ✅ | 难度分级、Execution + Exact Match 评估 |
| BIRD | ✅ | Column descriptions、Execution 评估 |
| CoSQL | ✅ | 多轮对话、Per-turn 评估 |
| Spider 2.0 | ✅ | SQLite 后端、JSONL 格式 |

## 🎯 支持的策略

| 策略 | 状态 | 说明 |
|------|------|------|
| Direct Baseline | ✅ | 零样本直接生成 |
| Few-shot Baseline | ✅ | 基于固定示例的少样本学习 |
| Self-correction | ✅ | 带执行反馈的自我纠错 |
| Few-shot Pro | ✅ | 利用llm生成相似样本 |
| Workflow Strategy | ✅ | 三阶段推理工作流 (分析→生成→验证) |
| Agent Strategy | ✅ | 工具使用型 Agent (execute_sql, inspect_values) |
| Vanna Strategy | ✅ | Vanna RAG 框架集成 |

## 💻 开发指南 (Development)

请严格遵守 [开发规则](开发规则.md) 进行贡献。

1. **文件结构**: 所有新功能开发请在 `ongoing_tasks/` 下进行。
2. **配置管理**: 敏感信息 (API Keys) 存放在 `keys.yaml`，全局配置存放在 `config.yaml`。
3. **日志**: 使用 Python logging 模块，开发过程中请查看 `log/` 目录。
4. **测试**: 所有新功能必须包含单元测试。

### 代码结构

```
src/
├── common/              # 公共模块
│   └── llm_client.py   # 统一 LLM 客户端
├── data_loader/         # 数据加载器
│   ├── models.py       # 数据模型
│   ├── base.py         # 抽象基类
│   ├── spider_loader.py
│   ├── bird_loader.py
│   ├── cosql_loader.py
│   ├── spider2_loader.py
│   ├── factory.py      # 工厂模式
│   └── ...
├── strategies/          # 策略执行器
│   ├── models.py       # 策略模型
│   ├── base.py         # 抽象基类
│   ├── baseline_direct.py
│   ├── baseline_fewshot.py
│   ├── self_correction.py
│   ├── fewshot_selector.py     # Few-shot 示例选择器
│   ├── fewshot_pro.py          # Few-shot Pro (LLM生成案例，存在问题，需要修改)
│   ├── workflow.py             # Workflow 策略 (三阶段推理)
│   ├── agent.py                # Agent 策略 (工具使用)
│   ├── vanna_strategy.py       # Vanna RAG 策略
│   ├── build_fewshot_pro_index.py  # Few-shot Pro 索引构建脚本
│   ├── factory.py      # 工厂模式
│   └── ...
├── evaluator/           # 评估器
│   ├── models.py       # 评估模型
│   ├── base.py         # 抽象基类
│   ├── spider_adapter.py
│   ├── bird_adapter.py
│   ├── cosql_adapter.py
│   ├── spider2_adapter.py
│   └── evaluator.py    # 主评估器
└── runner/              # 实验运行器
    ├── config.py       # 配置模型
    ├── log_writer.py   # 日志写入器
    ├── progress_tracker.py  # 进度追踪
    ├── experiment_runner.py # 主运行器
    └── __main__.py     # CLI 入口
config/
└── fewshot_examples.yaml   # Few-shot 示例配置
```

## 📝 许可证 (License)

MIT License

## 🤝 贡献 (Contributing)

欢迎提交 Issue 和 Pull Request！

---

