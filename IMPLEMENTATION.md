# NL2SQL Experiment - Phase 5 Implementation

## 概述

本项目实现了一个完整的 NL2SQL 实验框架，支持多个数据集（Spider、BIRD、CoSQL、Spider 2.0）和多种策略。

## 已实现的模块

### 1. 数据加载器 (`src/data_loader/`)

- **核心组件**:
  - `models.py` - 数据模型定义
  - `schema_parser.py` - Schema 解析器
  - `schema_serializer.py` - Schema 序列化器（支持 3 种格式）
  - `db_connector.py` - SQLite 数据库连接器
  - `validation.py` - 数据验证工具
  - `base.py` - 抽象基类

- **数据集加载器**:
  - `spider_loader.py` - Spider 数据集（含难度计算）
  - `bird_loader.py` - BIRD 数据集（含列描述）
  - `cosql_loader.py` - CoSQL 数据集（多轮对话）
  - `spider2_loader.py` - Spider 2.0 数据集
  - `sampler.py` - 按难度采样
  - `factory.py` - 工厂模式统一接口

### 2. 策略执行器 (`src/strategies/`)

- **核心组件**:
  - `base.py` - 策略基类
  - `models.py` - 策略结果模型
  - `sql_extractor.py` - SQL 提取器（多种模式）
  - `prompt_builder.py` - Prompt 构建器

- **已实现策略**:
  - `baseline_direct.py` - 直接生成
  - `baseline_fewshot.py` - Few-shot 学习
  - `self_correction.py` - 自我纠错
  - `factory.py` - 策略工厂

### 3. 评估器 (`src/evaluator/`)

- `base.py` - 评估适配器基类
- `evaluator.py` - 主评估器
- **数据集适配器**:
  - `spider_adapter.py` - Spider 评估
  - `bird_adapter.py` - BIRD 评估
  - `cosql_adapter.py` - CoSQL 评估
  - `spider2_adapter.py` - Spider 2.0 评估

### 4. 实验运行器 (`src/runner/`)

- `experiment_runner.py` - 实验主类
- `log_writer.py` - JSONL 日志写入（支持断点续跑）
- `progress_tracker.py` - 进度追踪
- `config.py` - 配置模型
- `__main__.py` - CLI 入口

## 使用方法

### 基本用法

```bash
# 运行单个实验
python -m src.runner \
  --dataset spider \
  --strategy baseline_direct \
  --model gpt-4o-mini

# 带采样参数
python -m src.runner \
  --dataset spider \
  --strategy baseline_direct \
  --model gpt-4o-mini \
  --n-per-difficulty 10 \
  --difficulties easy medium

# 仅评估现有日志
python -m src.runner \
  --evaluate-only \
  --log log/experiments/spider_baseline_direct_gpt-4o-mini_20260208.jsonl
```

### 配置文件

- `config.yaml` - 全局配置（采样、模型、策略参数）
- `path.yaml` - 数据路径配置

### 日志格式

实验日志以 JSONL 格式保存在 `log/experiments/` 目录，每行包含：
- 数据集、策略、模型信息
- 样本 ID、问题、Gold SQL
- 预测 SQL、执行状态
- Token 消耗、执行时间等指标

## 依赖

核心依赖已安装：
- tiktoken - Token 计数
- jsonlines - JSONL 文件读写
- chromadb - 向量数据库
- sentence-transformers - 文本嵌入
- pandas - 数据处理
- pyyaml - 配置文件解析

## 特性

### 数据加载
- ✅ 支持 4 个数据集
- ✅ 自动 Schema 解析
- ✅ 3 种 Schema 序列化格式
- ✅ Schema 截断策略（按相关性）
- ✅ 按难度采样
- ✅ 数据完整性校验

### 策略执行
- ✅ 模块化策略设计
- ✅ SQL 自动提取（多种模式）
- ✅ 自我纠错机制
- ✅ Token 统计

### 评估
- ✅ Execution Accuracy 评估
- ✅ Exact Match 评估（Spider/CoSQL）
- ✅ 按难度统计
- ✅ 集成官方评估脚本

### 实验运行
- ✅ CLI 界面
- ✅ 断点续跑
- ✅ 实时进度显示
- ✅ 自动评估
- ✅ JSONL 日志格式

## 待完成

- [ ] API Rate Limiter
- [ ] 高级策略（Few-shot Pro、Agent、Vanna）
- [ ] 单元测试
- [ ] 集成测试
- [ ] 使用文档
- [ ] 开发报告

## 开发规则

实现严格遵守 `开发规则.md` 中的要求：
- 模块化设计
- 清晰的文件组织
- 日志规范（避免控制台输出）
- 配置与代码分离
