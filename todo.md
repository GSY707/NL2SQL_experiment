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
- [ ] 待定

## 阶段6：综合测试与优化 (Final Review)
- [ ] 待定
