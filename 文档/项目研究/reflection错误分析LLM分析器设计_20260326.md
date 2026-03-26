# Reflection 错误分析 LLM 分析器设计

## 1. 背景

当前项目已经能够为错误样本生成较长的 reflection 文本，但这些文本仍然是逐条阅读的形态，存在三个问题：

1. 难以快速统计高频错误模式
2. 难以比较不同策略、模型、数据库上的错误差异
3. 如果先给模型一组固定错误标签，会把模型限制在我们预设的分类里，漏掉新的失败模式

因此需要一个新的 LLM 分析器，用来读取大量 reflection 与上下文信息，自动归纳错误模式并输出可统计结果。

本设计只定义目标、输入输出、流程和质量控制，不包含代码实现。

## 2. 设计目标

分析器必须满足以下目标：

1. 不依赖预设错误类别，允许模型开放归纳
2. 能处理大规模样本，至少支持数百到数千条 reflection
3. 结果既能保留原始文本证据，也能形成结构化统计
4. 支持按策略、模型、数据库、难度切片分析
5. 输出必须可审阅，不能只给一个黑盒结论

## 3. 非目标

本分析器当前不负责以下事情：

1. 不直接修改 prompt 或代码
2. 不自动生成最终实验结论
3. 不替代 execution evaluator
4. 不把 reflection 当作绝对真相

reflection 只是错误解释的候选证据，仍需和 SQL、执行结果、schema 上下文联合判断。

## 4. 输入数据

每条分析单元建议至少包含以下字段：

1. 基础标识
   - dataset
   - strategy
   - model
   - sample_id
   - db_id
   - difficulty

2. 任务内容
   - question
   - gold_sql
   - predicted_sql

3. 评估信息
   - execution_match
   - exact_match
   - evaluation_error

4. 反思信息
   - reflection.explanation
   - reflection.steps
   - reflection_log

5. 可选辅助信息
   - 主求解 conversation_log
   - execute_sql 诊断摘要
   - 结果形状摘要
   - duplicate 摘要

## 5. 输出目标

分析器输出分为三层。

### 5.1 样本层输出

对每条错误样本输出一条结构化记录：

1. primary_failure_modes
2. secondary_failure_modes
3. confidence
4. evidence_spans
5. minimal_fix_direction
6. notes

其中 `failure_mode` 不是从固定枚举中选，而是模型在开放归纳后给出的短语，例如：

1. join path missing bridge table
2. wrong aggregation granularity
3. forgot distinct under one-to-many join
4. filtered wrong year boundary
5. projected entity from wrong table alias

### 5.2 归一化类别层输出

由于开放归纳会产生大量近义短语，需要第二层归一化输出：

1. canonical_failure_mode
2. variant_labels
3. definition
4. representative_examples

这一步的目标不是压制新类别，而是把语义相近的短语合并，形成可统计的主类别。

### 5.3 报告层输出

最终给审阅者的报告需要包括：

1. 总体 Top-K 错误模式
2. 按策略分布
3. 按模型分布
4. 按数据库分布
5. 按难度分布
6. 每类错误的代表样本
7. 可执行的改进建议

## 6. 总体流程

建议采用四阶段流程，而不是一次 prompt 直接得到最终统计。

### 阶段 A：样本级开放编码

输入是一条错误样本的完整上下文。

模型任务：

1. 阅读 question、gold_sql、predicted_sql、evaluation_error、reflection
2. 判断这个样本失败的最主要原因
3. 允许给出 1 到 3 个开放式 failure mode
4. 为每个 failure mode 提供证据句和修复方向

此阶段不允许从预设标签中选择。

输出建议为严格 JSON。

### 阶段 B：短语聚类与归一化

输入是阶段 A 产出的开放标签集合。

模型任务：

1. 合并近义标签
2. 区分真正不同的机制性错误
3. 为每个 canonical mode 写出定义
4. 给出哪些开放标签应归入该 mode

这一阶段的关键不是简单字符串去重，而是语义归并。

### 阶段 C：样本重新映射

输入是：

1. 阶段 A 的样本级开放标签
2. 阶段 B 的 canonical mode 集合

模型任务：

1. 把每个样本重新映射到标准化类别
2. 保留主因和次因
3. 保留证据引用

这样最终统计会稳定，不会因为开放标签命名差异而失真。

### 阶段 D：统计与结论生成

这一步不再要求模型“发明”类别，而是基于结构化结果生成总结：

1. 统计频次
2. 比较切片差异
3. 识别策略专属错误
4. 总结优先修复项

## 7. Prompt 设计原则

### 7.1 样本级分析 Prompt

Prompt 必须强调：

1. 不允许套用预先给定类别
2. 必须结合 gold_sql 与 predicted_sql 的差异
3. reflection 只是证据，不是最终答案
4. 必须给出简短、可归并的 failure phrase

推荐输出字段：

1. summary
2. failure_modes
3. evidence
4. fix_direction
5. confidence

### 7.2 聚类 Prompt

Prompt 必须强调：

1. 目标是合并语义相近的标签
2. 不要为了整齐而过度合并
3. 如果两个标签的修复方式不同，应保持分离
4. 每个 canonical mode 必须有边界定义

### 7.3 报告 Prompt

Prompt 必须强调：

1. 先报事实，再给建议
2. 每条建议都要能回溯到统计证据
3. 不要生成泛泛而谈的 prompt engineering 建议

## 8. 数据模型建议

建议把分析器结果拆成三类 JSONL 或表。

### 8.1 sample_analysis.jsonl

每条记录对应一个错误样本。

核心字段：

1. sample_id
2. dataset
3. strategy
4. model
5. primary_failure_modes
6. secondary_failure_modes
7. evidence_spans
8. fix_direction
9. confidence

### 8.2 canonical_modes.json

每条记录对应一个归一化后的错误类别。

核心字段：

1. canonical_mode_id
2. canonical_label
3. definition
4. merged_variants
5. example_sample_ids

### 8.3 analysis_report.json 或 md

面向人类阅读，聚合统计与结论。

## 9. 质量控制

开放归纳最大的风险是分析结果漂移，因此需要三层质量控制。

### 9.1 证据约束

每条 failure mode 都必须带证据，证据至少来自以下之一：

1. gold_sql 与 predicted_sql 的关键差异
2. evaluation_error
3. reflection explanation
4. execute_sql 结果反馈

没有证据的 failure mode 不进入统计主表。

### 9.2 双阶段一致性检查

建议对一部分样本做二次分析：

1. 第一轮独立开放编码
2. 第二轮在不知道第一轮答案的前提下再编码
3. 比较主因是否一致

如果一致率过低，说明 prompt 还不稳定。

### 9.3 人审抽样

建议每个 canonical mode 至少人工抽查：

1. 高频类别 10 条
2. 中频类别 5 条
3. 长尾类别 2 条

目标是确认：

1. 聚类边界合理
2. 代表样本没有错归
3. 改进建议确实对应该类错误

## 10. 统计维度

建议至少提供以下切片：

1. 按 strategy
2. 按 model
3. 按 difficulty
4. 按 db_id
5. 按是否涉及聚合
6. 按是否涉及多表 join
7. 按是否涉及 set operation

后面三项如果当前没有现成字段，可以通过 SQL 静态解析补充。

## 11. 输出示例

### 样本级示例

```json
{
  "sample_id": "spider_dev_151",
  "primary_failure_modes": [
    "forgot distinct under one-to-many join"
  ],
  "secondary_failure_modes": [
    "result shape contradicts question"
  ],
  "fix_direction": "Check whether the answer asks for unique entities and add DISTINCT after validating join multiplicity.",
  "confidence": 0.86
}
```

### 归一化类别示例

```json
{
  "canonical_label": "missing_distinct_on_join_expansion",
  "definition": "The query joins a one-to-many relation and returns duplicated entities because DISTINCT or equivalent deduplication is missing.",
  "merged_variants": [
    "forgot distinct under one-to-many join",
    "duplicate rows caused by join expansion",
    "entity dedup missing after join"
  ]
}
```

## 12. 预期收益

这个分析器落地后，应该能回答三类关键问题：

1. 当前最值得优先修的错误机制是什么
2. 哪些错误是某个策略独有的，哪些是跨策略共有的
3. 哪些 reflection 结论只是表面描述，哪些已经足够支持 prompt 或工具改造

## 13. 推荐实施顺序

建议按以下顺序推进实现：

1. 先做样本级开放编码
2. 再做 canonical mode 归并
3. 再做统计报告生成
4. 最后再考虑交互式可视化

原因是前两步决定了数据质量，报告和可视化只是展示层。

## 14. 待确认问题

正式实现前建议你确认下面几项：

1. 样本级分析是否允许一个样本对应多个主因
2. canonical mode 的粒度希望偏机制级还是偏现象级
3. 最终报告以 Markdown 为主，还是同时输出 JSON 供二次分析
4. 是否要把 SQL 静态结构特征也纳入分析输入

如果这四项明确，后续实现可以直接进入 prompt 和数据结构细化阶段。