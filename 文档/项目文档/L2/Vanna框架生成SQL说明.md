# Vanna 框架生成 SQL 说明（对外版）

## 1. 报告目的

本文面向项目协作者，说明本项目如何使用 Vanna 生成 SQL，重点解释：

- Vanna 在整体 NL2SQL 系统中的作用
- 我们如何把 Vanna 接入现有执行框架
- 真实运行时如何判断是否真的走了 Vanna，而不是回退路径

---

## 2. Vanna 在本项目中的角色

在本项目中，Vanna 对应策略名是 framework_vanna。
它的定位是框架型 RAG 方案：

1. 先把数据库结构信息写入向量库
2. 按问题检索相关上下文
3. 让 LLM 在检索结果基础上生成 SQL

与 baseline_direct 的区别是：

- baseline_direct 直接把当前样本 Schema 放进 prompt
- framework_vanna 通过 Vanna 内部检索流程组织上下文，再调用统一 LLM 客户端生成 SQL

---

## 3. 端到端执行链路

### 3.1 入口与路由

- 实验运行器在每个样本上调用 StrategyFactory
- StrategyFactory 将 framework_vanna 映射到 VannaStrategy
- VannaStrategy 执行 Vanna 生成与必要回退

### 3.2 每个样本的执行步骤

1. 可用性检查
- 尝试导入 vanna.legacy API
- 若导入失败，进入 direct baseline 回退路径

2. 按 db_id 获取 Vanna 实例
- 每个 db_id 维护一个缓存实例（单次 run 内复用）
- 如果缓存中已存在，直接复用
- 不存在则创建并训练

3. 构建实例
- 采用多重继承：ChromaDB_VectorStore + VannaBase
- 将 submit_prompt 接到 UnifiedLLMClient.call_chat
- 向量库存储目录使用 data/vanna_chromadb/{db_id}

4. 训练（当前实现）
- DDL 训练：把 Schema 序列化为 CREATE TABLE 后 train(ddl=...)
- 文档训练：仅在 BIRD 数据集，按列描述 train(documentation=...)

5. 生成 SQL
- 调用 vanna_instance.generate_sql(question)
- 再用项目内 SQLExtractor 做一次 SQL 提取兜底

6. 指标记录
- api_calls +1
- 从 llm_client.last_usage 累加 input/output token

---

## 4. 我们对 Vanna 的接入方式

### 4.1 统一模型复用

项目已接入 DeepSeek、Gemini、VectorEngine、LongCat 等模型。
Vanna 不直接绑死某个厂商 SDK，而是通过 UnifiedLLMClient 统一调用。

具体做法：

- Vanna 子类里实现 system_message / user_message / assistant_message
- submit_prompt 直接转发到 UnifiedLLMClient.call_chat

这样做的好处：

- framework_vanna 与其他策略复用同一套模型配置与鉴权
- 运行日志与 token 统计可在项目层统一管理

### 4.2 Prompt 与检索的项目化优化

为了降低 token 消耗，我们在 Vanna 侧做了两类控制：

1. 紧凑 Prompt（compact_prompt）
- 用更短的规则替代默认冗长说明
- 保留 SQL-only 输出与语义正确性约束

2. 检索与上下文预算
- n_results：控制检索召回规模
- max_prompt_tokens：控制加入上下文时的 token 上限

当前默认配置：

- n_results: 6
- max_prompt_tokens: 7000
- compact_prompt: true

---

## 5. 回退机制与可观测性

### 5.1 会在哪些情况下回退

framework_vanna 有明确回退条件：

1. vanna_unavailable
- 环境中无法导入 vanna.legacy

2. vanna_init_failed
- 初始化向量库或构建实例失败

3. vanna_generate_failed
- generate_sql 抛异常

以上情况都会回退到 direct baseline 的 prompt 生成路径，保证实验可继续。

### 5.2 如何在日志中确认是否真的使用了 Vanna

现在每条样本日志都写入：

- output.intermediate_outputs.vanna_used
- output.intermediate_outputs.fallback
- output.intermediate_outputs.fallback_reason（仅回退时）
- output.final_answer_sql

判断原则：

- vanna_used=true 且 fallback=false：本条样本真实走了 Vanna 生成
- vanna_used=false 且 fallback=true：本条样本发生回退

---

## 6. 真实运行样例（本仓库）

在日志文件 log/experiments/spider_framework_vanna_deepseek-v3.2_20260319.jsonl 的第二条记录中：

- strategy = framework_vanna
- intermediate_outputs.vanna_used = true
- intermediate_outputs.fallback = false
- metrics.total_input_tokens = 183
- metrics.total_output_tokens = 86

这说明该样本使用了 Vanna 路径，且 token 统计已记录。

---

## 7. 当前实现边界（重要）

1. train_with_sql / max_sql_examples 目前是配置占位
- 当前代码中已读取该配置，但尚未在 _train_vanna 中执行 question-SQL 对训练

2. 文档训练目前仅对 BIRD 生效
- 依赖列描述字段，Spider/CoSQL 通常没有同等粒度的描述文本

3. 缓存作用域是单次运行进程
- 同一进程内按 db_id 复用实例
- 跨进程依赖 ChromaDB 持久化目录，不共享内存缓存

---

## 8. 小结

本项目对 Vanna 的使用不是“黑盒调用”，而是做了工程化封装：

- 以策略方式接入统一实验框架
- 以 UnifiedLLMClient 复用多模型能力
- 以可回退机制保证稳定性
- 以日志字段保证可审计性
- 以紧凑 prompt 与检索预算控制 token 成本

这使 framework_vanna 可以被稳定纳入与 baseline、agent、workflow 的同一评测管线中进行横向对比。
