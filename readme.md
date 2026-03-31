# NL2SQL Experiment

这是一个关于自然语言转 SQL (Text-to-SQL) 的实验性项目。
核心目标是测试并评估多种 LLM（DeepSeek-v3.2、GPT-4o-mini、Gemini 等）在 **8 种 Text-to-SQL 策略**（Baseline / Self-Correction / Agentic Workflow 等）下的准确率，覆盖 Spider、BIRD、CoSQL、Spider 2.0 四个标准数据集。

## 📂 文档索引 (Documentation)

### 1. 项目定义
- **[项目目标](文档/项目定义/项目目标.md)**: 实验核心目标、8 种待测策略、测试数据集与评估指标。

### 2. 项目管理
- **[开发规则 / AI 指令](开发规则.md)**: 项目文件结构规范、AI 协作规则、当前阶段任务说明。
- **[任务列表 (Todo)](todo.md)**: 当前项目待办事项与进度追踪。

### 3. 项目研究
- **[评估流程研究报告](文档/项目研究/评估流程研究报告.md)**: Spider / BIRD / Spider 2.0 / CoSQL 官方评估脚本机制分析与适配方案。
- **[LLM 与框架可行性验证报告](文档/项目研究/LLM与框架可行性验证报告.md)**: GPT-4o-mini / Gemini / DeepSeek API 接入测试，Vanna AI 框架扩展性验证。

### 4. L1 模块设计（高层设计）
- **[数据加载器设计](文档/项目文档/L1/数据加载器设计.md)**: Sample / SchemaInfo / DatasetBundle 数据结构与工厂模式设计。
- **[实验日志格式设计](文档/项目文档/L1/实验日志格式设计.md)**: JSONL 日志 Schema，覆盖全策略记录格式。
- **[向量数据库选型报告](文档/项目文档/L1/向量数据库选型报告.md)**: ChromaDB vs FAISS 对比，最终选定 ChromaDB。
- **[数据准备指南](文档/项目文档/数据准备指南.md)**: 各数据集下载与放置说明。

### 5. L2 模块设计（详细设计）
- **[数据加载器 L2](文档/项目文档/L2/数据加载器L2详细设计.md)**: Schema 序列化、DB 连接池、采样器详细实现。
- **[实验运行器 L2](文档/项目文档/L2/实验运行器L2详细设计.md)**: CLI 参数解析、批量执行、断点续跑逻辑。
- **[策略执行器 L2](文档/项目文档/L2/策略执行器L2详细设计.md)**: 全策略系统提示词、SQL 提取正则、工具调用。
- **[评估器 L2](文档/项目文档/L2/评估器L2详细设计.md)**: 各数据集评估逻辑与后处理。
- **[Vanna 框架说明](文档/项目文档/L2/Vanna框架生成SQL说明.md)**: Vanna 集成细节与训练流程。
- **[LLM 速率限制与并发配置](文档/项目文档/LLM供应商速率限制与并发配置.md)**: 各供应商速率测试结果与并发参数。

## 🚀 当前状态 (Status)

> **当前阶段**: 阶段6 — 综合测试与优化 (Final Review) - **进行中**

已完成的里程碑：
- ✅ 阶段1：项目定义 — 目标、策略、数据集已明确
- ✅ 阶段2：项目研究 — 数据集获取、评估工具链调研、LLM API 验证、框架可行性确认
- ✅ 阶段3：L1 模块定义 — 四大核心模块的高层设计完成
- ✅ 阶段4：L2 模块思路 — 所有模块的详细设计完成
- ✅ 阶段5：模块实现 — 所有核心功能已实现并通过测试
- ✅ 阶段6.6：高级策略实现 — FewShotPro, Workflow, Agent, MultiRoleAgent, Vanna 全部实现
- 🔄 阶段6：综合测试与优化 — 进行中（待完成各数据集完整测试与性能优化）

当前正式代码模块：
- `src/common/llm_client.py` — 统一 LLM 客户端（DeepSeek / GPT-4o-mini / Gemini / LongCat）
- `src/data_loader/` — 数据加载器（Spider, BIRD, CoSQL, Spider 2.0）
- `src/strategies/` — 8 种策略执行器（见下方策略表）
- `src/evaluator/` — 评估器（集成官方评估脚本）
- `src/runner/` — 实验运行器（CLI 接口、JSONL 日志、断点续跑、进度追踪）
- `src/scripts/` — 批量测试、Vertex AI 批处理、ELO 可视化等工具脚本
- `test/` — 完整的单元测试（34个测试，全部通过）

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
pip install tiktoken jsonlines pyyaml openai google-genai chromadb vanna matplotlib numpy pytest
```

3. **配置 API Keys**

创建 `keys.yaml` 文件（参考 `keys.yaml.example`）：
```yaml
api_keys:
  vectorengine: "your-vectorengine-key"
  gemini_api_key: "your-google-ai-api-key"   # 推荐：支持所有 Gemini 模型
  deepseek_direct: "your-deepseek-api-key"
  longcat: "your-longcat-api-key"
```

> **Gemini 调用方式说明**
>
> - 若 `keys.yaml` 中配置了 `gemini_api_key`（或旧字段名 `gemini`），客户端将使用
>   **Google AI API**（`generativelanguage.googleapis.com`）并通过 `google-genai` SDK 发起请求，
>   支持所有公开的 Gemini 模型（`gemini-2.0-flash`、`gemini-2.5-pro`、`gemini-exp-*` 等）。
> - 若未配置 API Key，客户端将回退到 **Vertex AI 全局端点**
>   （`aiplatform.googleapis.com`），需要配置 `gcloud` CLI 并设置
>   `vertex.project_id`（在 `config.yaml`）。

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

#### 6. 生成 ELO 可视化图表

使用 [src/scripts/visualize_elo.py](src/scripts/visualize_elo.py) 可以把批量测试报告中的执行准确率换算成 NL2SQL-ELO，并生成多策略折线图。

```bash
# 使用批量测试报告生成图表
python -m src.scripts.visualize_elo \
  --input log/reports/e2e_test_report_20260323_040614.json

# 合并多次测试结果并生成图表（重复数据点按样本数加权平均）
python -m src.scripts.visualize_elo \
  --input log/reports/run1.json log/reports/run2.json

# 指定输出路径
python -m src.scripts.visualize_elo \
  --input log/reports/e2e_test_report_20260323_040614.json \
  --output log/reports/elo_chart_latest.png

# 仅绘制某个数据集
python -m src.scripts.visualize_elo \
  --input log/reports/e2e_test_report_20260323_040614.json \
  --dataset spider

# 使用内置演示数据
python -m src.scripts.visualize_elo --demo
```

说明：
- 输入文件应为 `src.scripts.run_batch_test` 生成的 JSON 汇总报告，典型位置是 `log/reports/e2e_test_report_*.json`。
- 可同时传入多个 `--input` 文件，脚本会自动合并，对相同 (数据集/模型/策略) 的重复数据点按测试样本数加权平均。
- 脚本会把横轴设为模型公开 Arena ELO，纵轴设为按执行准确率换算的 NL2SQL-ELO。
- 若某个模型未在 `MODEL_ELO` 中配置公开 ELO，该模型会被跳过并在控制台提示。
- 不传 `--output` 时，图表默认输出到 `log/reports/elo_chart_<timestamp>.png`。

#### 7. 合并多次测试报告

使用 [src/scripts/merge_reports.py](src/scripts/merge_reports.py) 可以将多次运行 `run_batch_test.py` 生成的 `.json` 报告合并为单份报告，同时生成对应的 `.md` 文件。

```bash
# 合并多个 JSON 报告
python -m src.scripts.merge_reports \
  --input log/reports/run1.json log/reports/run2.json \
  --output log/reports/merged_report.json

# 只生成 JSON，不生成 Markdown
python -m src.scripts.merge_reports \
  --input run1.json run2.json \
  --output merged.json --no-markdown
```

说明：
- 对相同 (数据集/模型/策略) 的重复条目，按 `total`（样本数）加权平均执行准确率和各难度准确率。
- 输出的 `.json` 文件可直接作为 `visualize_elo.py` 的输入。

#### 8. 汇总全部历史测试并生成固定报告 / 图表

使用 [src/scripts/generate_historical_report.py](src/scripts/generate_historical_report.py) 可以扫描 `log/experiments/` 和 `log/reports/` 下的历史测试数据，按同一条测试 `(dataset, strategy, model, sample_id)` 取最新记录，自动更新项目根目录 `report/` 下的统一报告、样本级清单和分析图。

```bash
# 使用默认路径，自动更新 report/
python -m src.scripts.generate_historical_report

# 指定输出目录
python -m src.scripts.generate_historical_report \
  --output-dir report

# 跳过旧日志 evaluation 补算（更快，但兼容性较弱）
python -m src.scripts.generate_historical_report \
  --skip-backfill-evaluation

# 指定旧 analysis 目录或其父目录，作为已有 canonical/backfill 标注增强源
python -m src.scripts.generate_historical_report \
  --analysis-source-dir log/reports/merged_analysis_20260331_current_plus_20260324_3strategies

# 若失败样本缺少已完成的 reflection / canonical attribution，自动补跑并继续生成图表
python -m src.scripts.generate_historical_report \
  --auto-complete-reflection-analysis \
  --auto-analysis-model deepseek-chat
```

输出说明：
- `report/historical_test_report.json`：统一汇总结果
- `report/historical_test_report.md`：可读报告
- `report/latest_sample_records.jsonl`：样本级最新记录清单
- `report/charts/`：自动生成的热力图、排行榜、ELO 图、效率图、难样本图、错误集中度图
- `report/reflection_analysis/analysis_manifest.json`：按 `(dataset, strategy, model)` 汇总的错误分析清单
- `report/reflection_analysis/error_analysis_records.jsonl`：全部失败测试的统一错误分析记录
- `report/reflection_analysis/`：按数据集拆分的样本错误率图、全局/分数据集错误分布图、归因来源覆盖率图
- `log/reports/auto_reflection_analysis_*/`：自动补跑缺失 reflection / canonical attribution 时生成的中间分析目录

补充说明：
- 错误分析图现在以 `report/latest_sample_records.jsonl` 为主数据源，覆盖当前仓库全部历史测试数据，不再只依赖某个单独的 spider 分析目录。
- 若 `log/reports/` 下存在旧的 `wrong_runs_backfill.jsonl` / `sample_analysis_canonical.jsonl`，脚本会自动把这些 Canonical 标注合并进来；未覆盖到的失败样本会回退到日志启发式归因，并在 `family_source_coverage.png`、`mechanism_source_coverage.png` 中显示覆盖率。
- 若启用 `--auto-complete-reflection-analysis`，脚本会先检查失败样本中哪些缺少已完成的 reflection / canonical attribution：
  - 已有旧 backfill reflection 的样本会直接复用。
  - 原始日志里已有 reflection explanation 的样本会直接送入归因。
  - 仍缺 reflection 且满足项目 debug reflection 条件的样本，会按现有 `backfill_reflection_from_reports.py` 同款逻辑自动补跑 reflection。
  - 完成后再按 `analyze_reflections_with_llm.py` 的现有 Stage A/B/C 流程自动生成 canonical 归因目录，并把它并入最终绘图。
- 自动生成的错误分析图包括：
  - 按数据集拆分的样本错误率排序图（按错误类型 / 模型 / 策略 / 高层机制 / 按模型分区）
  - 全项目聚合 + 分数据集的错误分布堆叠图
  - 全项目聚合 + 分数据集的高层机制分布堆叠图
  - 错误大类 / 高层机制的归因来源覆盖率图
- 若你只想保留总榜、热力图等基础汇总图，可使用 `--skip-reflection-analysis-charts` 跳过这部分。
- 自动补跑会触发真实 LLM 调用，耗时和 token 成本明显高于只消费已有分析目录，因此默认关闭，需要显式传入 `--auto-complete-reflection-analysis`。
- 若你需要先生成新的 Canonical 标注输入数据，仍可使用现有链路：
  - `src/scripts/backfill_reflection_from_reports.py`
  - `src/scripts/analyze_reflections_with_llm.py`

### CLI 参数说明

| 参数 | 说明 | 示例值 |
|------|------|--------|
| `--dataset` | 数据集名称 | `spider`, `bird`, `cosql`, `spider2` |
| `--strategy` | 策略名称 | `baseline_direct`, `baseline_fewshot`, `self_correction`, `baseline_fewshot_pro`, `workflow`, `agent_heuristic`, `agent_multi_role`, `framework_vanna` |
| `--model` | LLM 模型 | `deepseek-chat`, `gpt-4o-mini`, `gemini-2.0-flash-lite` |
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

| 策略名称（`--strategy`） | 说明 |
|--------------------------|------|
| `baseline_direct` | 零样本直接生成 |
| `baseline_fewshot` | 基于固定示例的少样本学习 |
| `baseline_fewshot_pro` | LLM 即时生成逻辑链参考案例（运行时调用，无需预建索引） |
| `self_correction` | 带执行反馈的自我纠错（最多 3 次重试） |
| `workflow` | 三阶段推理工作流（Schema 分析 → SQL 生成 → 结果验证） |
| `agent_heuristic` | 工具使用型 Agent（启发式提示，工具：execute_sql / search_schema / inspect_values） |
| `agent_multi_role` | 多角色 Agent 流水线（Selector → Decomposer → Refiner） |
| `framework_vanna` | Vanna RAG 框架集成（ChromaDB 向量检索） |

## 💻 开发指南 (Development)

请参阅 [开发规则 / AI 指令](开发规则.md)。

1. **文件结构**: 严格遵守目录规范，禁止在根目录随意创建文件。
2. **配置管理**: 敏感信息（API Keys）存放在 `keys.yaml`，全局配置在 `config.yaml`。
3. **日志**: 使用 Python logging 模块，日志文件存放在 `log/` 目录。
4. **测试**: 所有新功能必须包含单元测试。

### 代码结构

```
src/
├── common/                  # 通用基础设施
│   ├── llm_client.py        # 统一 LLM 客户端（路由调度 + 公共API）
│   ├── llm_models.py        # LLMUsage / LLMResponse 数据类
│   ├── error_handler.py     # 错误分类、重试逻辑、Provider 状态管理
│   ├── gcloud_auth.py       # Google Cloud / Vertex AI 认证
│   └── providers/           # LLM 供应商实现
│       ├── base.py          # Provider 抽象基类
│       ├── deepseek.py      # DeepSeek
│       ├── longcat.py       # LongCat（思维链推理支持）
│       ├── gemini.py        # Gemini（API + Vertex，含 thinking token）
│       └── vectorengine.py  # VectorEngine（OpenAI 兼容）
├── data_loader/             # 数据加载器
│   ├── models.py            # Sample, SchemaInfo, TableInfo, ColumnInfo
│   ├── base.py              # 抽象基类
│   ├── spider_loader.py
│   ├── bird_loader.py
│   ├── cosql_loader.py
│   ├── spider2_loader.py
│   ├── schema_serializer.py # create_table / compact / detailed 三种格式
│   └── factory.py           # 工厂模式
├── strategies/              # 策略执行器
│   ├── models.py
│   ├── base.py
│   ├── baseline_direct.py
│   ├── baseline_fewshot.py
│   ├── fewshot_pro.py
│   ├── self_correction.py
│   ├── workflow.py
│   ├── agent.py             # agent_heuristic
│   ├── agent_multi_role.py  # agent_multi_role
│   ├── vanna_strategy.py    # framework_vanna
│   ├── prompt_builder.py    # Prompt 路由（分发到 prompts/ 子包）
│   ├── prompts/             # 策略专用 Prompt 构建器
│   │   ├── baseline.py      # direct / fewshot
│   │   ├── correction.py    # self_correction / fewshot_pro
│   │   ├── workflow.py      # 三阶段工作流
│   │   ├── agent.py         # agent_heuristic（含反思 prompt）
│   │   └── multi_role.py    # 多角色（selector/decomposer/refiner）
│   ├── sql_extractor.py
│   └── factory.py
├── evaluator/               # 评估器
│   ├── models.py
│   ├── base.py
│   ├── spider_adapter.py
│   ├── bird_adapter.py
│   ├── cosql_adapter.py
│   ├── spider2_adapter.py
│   └── evaluator.py
├── runner/                  # 实验运行器
│   ├── config.py
│   ├── log_writer.py
│   ├── progress_tracker.py
│   ├── experiment_runner.py
│   └── __main__.py          # CLI 入口
├── scripts/                 # 工具脚本
│   ├── run_batch_test.py    # 批量实验（多供应商并发）
│   ├── run_vertex_batch_submit.py  # Vertex AI 真批处理
│   ├── run_selected_samples.py     # 指定样本 ID 重跑
│   ├── filter_error_prone_samples.py  # 易错题筛选（≥50% / ≥70%）
│   ├── merge_reports.py     # 合并多次测试报告（JSON + Markdown）
│   ├── visualize_elo.py     # ELO 评分可视化（支持多文件合并输入）
│   ├── plot_sample_error_rates.py  # 样本错误率可视化
│   ├── analyze_sample_error_concentration.py  # 错误集中度分析
│   └── download_bird.py     # BIRD 数据集下载
└── evaluation/              # 集成官方评估脚本
    ├── spider/
    ├── bird/
    ├── cosql/
    └── spider2/
config/
└── fewshot_examples.yaml    # Few-shot 示例配置
```

## 📝 许可证 (License)

MIT License

## 🤝 贡献 (Contributing)

欢迎提交 Issue 和 Pull Request！

---

