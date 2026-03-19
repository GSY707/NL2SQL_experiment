# 项目任务列表 (Todo)

## 阶段1：项目定义 (Project Definition)
- [x] 编写项目大致目标 (`文档/项目定义/项目目标.md`)
- [x] 确立开发规则与文件结构 (`开发规则.md`)
- [x] 统一文件格式

## 阶段2：项目研究 (Project Research)
### 2.1 数据集与评估标准
- [x] **数据集获取**
    - [x] Spider 数据集下载与结构分析
    - [x] Spider 2.0 数据集下载与结构分析
    - [x] BIRD 数据集下载与结构分析
    - [x] CoSQL 数据集下载与结构分析
- [x] **评估工具链**
    - [x] 调研各数据集官方评估脚本 (Python): Spider, BIRD, Spider 2.0, CoSQL
    - [x] 确认 Evaluation Metric 输出格式

### 2.2 技术可行性验证
- [x] **LLM API**
    - [x] 编写测试脚本验证 API连通性
    - [x] 测试 "Thinking Mode" (CoT) 的输出解析 (Gemini Lite 隐式支持, 4o-mini 不支持, DeepSeek Direct 支持但需直连)
    - [x] 封装统一的 API Client (`src/common/llm_client.py`, 支持 GPT/Gemini/DeepSeek)
- [x] **Vanna AI**
    - [x] 调研 Vanna 是否支持完全自定义 LLM Endpoint (通过 subclass VannaBase 支持)
    - [ ] 验证 Vanna 的 RAG 检索效果 (留到 L1/L2 阶段结合具体数据验证)

### 2.3 架构预研
- [x] 确定 Agent 框架 (Vanna + UnifiedLLMClient)
- [x] 设计实验记录格式 (Log schema) → `文档/项目文档/L1/实验日志格式设计.md`
- [x] 确定 RAG 向量数据库选型 (ChromaDB vs Faiss) → `文档/项目文档/L1/向量数据库选型报告.md`

## 阶段3：L1 模块定义 (High Level Design)
- [x] 定义核心模块划分
    - [x] 实验运行器 (Experiment Runner) → `文档/项目文档/L1/实验运行器设计.md`
    - [x] 数据加载器 (Data Loader) → `文档/项目文档/L1/数据加载器设计.md`
    - [x] 策略执行器 (Strategy Executors) → `文档/项目文档/L1/策略执行器设计.md`
    - [x] 评估器 (Evaluator) → `文档/项目文档/L1/评估器设计.md`

## 阶段4：L2 模块思路 (Detailed Design)
- [x] 数据加载器 L2 详细设计 → `文档/项目文档/L2/数据加载器L2详细设计.md`
- [x] 实验运行器 L2 详细设计 → `文档/项目文档/L2/实验运行器L2详细设计.md`
- [x] 策略执行器 L2 详细设计 → `文档/项目文档/L2/策略执行器L2详细设计.md`
- [x] 评估器 L2 详细设计 → `文档/项目文档/L2/评估器L2详细设计.md`

## 阶段5：模块实现 (Implementation)
### 5.1 基础模块
- [x] 数据加载器核心组件
    - [x] 数据模型 (Sample, SchemaInfo, TableInfo, ColumnInfo)
    - [x] SchemaParser - Schema 解析器
    - [x] SchemaSerializer - Schema 序列化器 (支持 create_table, compact, detailed 三种格式)
    - [x] DBConnector - 数据库连接器
    - [x] 数据验证工具
    - [x] BaseDataLoader 抽象基类

### 5.2 数据加载器实现
- [x] SpiderLoader - Spider 数据集加载器 (含难度计算)
- [x] BIRDLoader - BIRD 数据集加载器 (含 evidence 处理)
- [x] CoSQLLoader - CoSQL 数据集加载器 (多轮对话处理)
- [x] Spider2Loader - Spider 2.0 数据集加载器 (SQLite 后端)
- [x] Sampler - 采样器 (按难度采样)
- [x] DataLoaderFactory - 数据加载器工厂

### 5.3 策略执行器实现
- [x] 基础组件
    - [x] SQLExtractor - SQL 提取器 (多种正则模式)
    - [x] PromptBuilder - Prompt 构建器
    - [x] BaseStrategyExecutor 抽象基类
- [x] 基础策略
    - [x] DirectBaseline - 直接生成策略
    - [x] FewShotBaseline - Few-shot 策略
    - [x] SelfCorrectionStrategy - 自我纠错策略
- [x] StrategyFactory - 策略工厂
- [x] 高级策略
    - [x] FewShotProStrategy (`baseline_fewshot_pro`) - LLM 即时生成逻辑链
    - [x] WorkflowStrategy - 工作流策略
    - [x] AgentStrategy (`agent_heuristic`) - 启发式 Agent 策略
    - [x] MultiRoleAgentStrategy (`agent_multi_role`) - 多角色 Agent 策略
    - [x] VannaStrategy (`framework_vanna`) - Vanna 框架集成

### 5.4 评估器实现
- [x] BaseEvalAdapter 抽象基类
- [x] SpiderAdapter - Spider 评估适配器
- [x] BIRDAdapter - BIRD 评估适配器
- [x] CoSQLAdapter - CoSQL 评估适配器
- [x] Spider2Adapter - Spider 2.0 评估适配器
- [x] Evaluator - 主评估器 (含按难度统计)

### 5.5 实验运行器实现
- [x] ExperimentConfig - 实验配置模型
- [x] LogWriter - 日志写入器 (JSONL 格式, 支持断点续跑)
- [x] ProgressTracker - 进度追踪器
- [x] ExperimentRunner - 实验运行器主类
- [x] CLI 入口 (__main__.py)
- [ ] RateLimiter - API 限流器 (后续添加)

### 5.6 测试与文档
- [x] 数据加载器单元测试 (12 tests)
- [x] 策略执行器单元测试 (9 tests)
- [x] 评估器单元测试 (6 tests)
- [x] 端到端集成测试 (7 tests)
- [x] 测试通过率: 34/34 (100%)
- [x] 更新 README.md (完整使用文档)
- [x] 编写开发报告 (PHASE5_DEVELOPMENT_REPORT.md)
- [x] 更新开发状况、历史与规划.md
- [x] 更新 todo.md

## 阶段6：综合测试与优化 (Final Review)
### 6.1 集成测试
- [x] 端到端实验流程测试
- [ ] Spider 数据集完整测试
- [ ] BIRD 数据集完整测试
- [ ] CoSQL 数据集完整测试
- [ ] Spider2 数据集完整测试

### 6.2 性能优化
- [x] 在API出现错误时停止当前API的使用：如果遇到：没有此模型，配额达到上限等回复，停止使用这个API。如果遇到：资源耗尽，API错误，停止使用这个API 30秒。
- [x] 每轮对话记录：记录每轮对话，用于调试，记录要求存放在：文档/项目定义/项目目标.md - 日志格式
- [ ] Token 使用优化
- [ ] Schema 序列化性能优化
- [ ] 并发处理优化
- [ ] Rate Limiter 实现
- [ ] 内存使用优化

### 6.3 功能增强
- [ ] 批量实验模式
- [ ] 对比报告生成
- [ ] 错误分析工具
- [x] 可视化报告 (`src/scripts/visualize_elo.py` — ELO 折线图，横坐标模型 ELO，纵坐标执行准确率换算 ELO，按策略连线)

### 6.4 测试完善
- [ ] 单元测试套件（目标覆盖率 80%+）
- [ ] 集成测试套件
- [ ] 性能基准测试
- [ ] 错误场景测试

### 6.5 文档完善
- [ ] 用户使用手册
- [ ] API 文档生成
- [ ] 故障排除指南
- [ ] 贡献者指南

### 6.6 高级策略实现
- [x] Workflow 策略 - 多步推理
- [x] Agent 启发式策略 (`agent_heuristic`) - 工具使用
- [x] Multi-Role Agent (`agent_multi_role`) - Selector → Decomposer → Refiner 三阶段流水线
- [x] Vanna 集成 (`framework_vanna`) - Vanna RAG 框架
- [x] 修正 Few-shot Pro (`baseline_fewshot_pro`) - 改为 LLM 按 gold_sql 即时生成逻辑链，不再使用向量检索

### 6.7 文档与代码对齐 (Doc-Code Alignment)
- [x] 检查文档与代码策略命名一致性
  - [x] `fewshot_pro` → `baseline_fewshot_pro`
  - [x] `agent` → `agent_heuristic`
  - [x] `vanna` → `framework_vanna`
- [x] 补充实现 `agent_multi_role` 策略
- [x] 修正 FewShotPro 实现（LLM 生成逻辑链替代 ChromaDB 向量检索）
- [x] 更新 README、config.yaml 策略名称
- [x] 删除 `build_fewshot_pro_index.py`（向量检索索引构建脚本，已废弃）

## 阶段7：项目总结 (Final Report)
- [ ] 最终开发报告
- [ ] 实验结果分析
- [ ] 论文撰写准备
- [ ] 项目演示视频

