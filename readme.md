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

## 🚀 当前状态 (Status)

> **当前阶段**: 阶段3 — L1 模块定义 (High Level Design)

已完成的里程碑：
- ✅ 阶段1：项目定义 — 目标、策略、数据集已明确
- ✅ 阶段2：项目研究 — 数据集获取、评估工具链调研、LLM API 验证、框架可行性确认
- 🔧 阶段3（进行中）：数据加载器 L1 设计已完成，剩余实验运行器 / 策略执行器 / 评估器的 L1 定义

当前正式代码模块：
- `src/common/llm_client.py` — 统一 LLM 客户端（GPT-4o-mini / Gemini / DeepSeek）+ Vanna 适配器
- `src/evaluation/` — Spider / BIRD / Spider 2.0 / CoSQL 评估脚本（已添加 `__init__.py`）
- `src/scripts/` — 数据下载与完整性检查脚本

## 🛠️ 使用说明 (Usage)

*(待补充 — 实验环境搭建完成后更新)*

详见 `文档/项目文档/L2/` (规划中)。

## 💻 开发指南 (Development)

请严格遵守 [开发规则](开发规则.md) 进行贡献。

1.  **文件结构**: 所有新功能开发请在 `ongoing_tasks/` 下进行。
2.  **配置管理**: 敏感信息 (API Keys) 存放在 `keys.yaml`，全局配置存放在 `config.yaml`。
3.  **日志**: 开发过程中请查看模块内的 `log/` 目录。
