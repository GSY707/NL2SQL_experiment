# 下一轮 prompt/tooling 改造优先级（基于 full_v2 报告）

## 1. 结论先行

基于 [log/reports/reflection_analysis_full_v2_20260326/analysis_report.json](log/reports/reflection_analysis_full_v2_20260326/analysis_report.json) 的 1397 条 Spider extra 错误样本，下一轮改造不应该再平均撒网，而应集中处理以下四类高频机制：

1. join condition / join path 错误
2. filtering 错误
3. column usage / column reference 错误
4. aggregation / grouping 错误

按优先级排序，建议本轮把资源放在：

1. 先增强 execute_sql 的判错信息密度，让模型更容易在验证阶段识别 join/filter/shape 错误
2. 再收紧 agent prompt，把工具调用顺序从“建议”提升为“近似硬约束”
3. 然后补一个专门面向过滤字面量和候选值确认的轻量工具或 profile_column 输出升级
4. 最后才考虑新增更重的工具，如 query diff、SQL critique、planner 类工具

核心判断是：当前主问题已经不是“能不能调用工具”，而是“工具返回是否足够支持模型发现自己错在哪里”。

## 2. full_v2 报告给出的直接信号

来自 [log/reports/reflection_analysis_full_v2_20260326/analysis_report.json](log/reports/reflection_analysis_full_v2_20260326/analysis_report.json)：

- Top primary mode 第 1 位是 incorrect_join_condition，88 次
- 第 2 位是 Incorrect filtering，62 次
- 第 3 位是 Wrong Column Usage，51 次
- 第 4 位是 Incorrect Query Logic，46 次
- 第 5 位是 Incorrect grouping，42 次
- 第 7 位是 Incorrect Column Reference，41 次
- 第 8 位是 Incorrect Aggregation，32 次
- 第 10 位是 Missing Join，20 次

这组分布说明，当前最大收益区不是 schema 发现本身，而是：

1. 模型拿到 schema 后，仍经常选错 join 边
2. 模型能写出可运行 SQL，但 filter literal / filter boundary / filter column 常错
3. 模型在 SELECT / GROUP BY / aggregation 的最终收口阶段缺少足够强的自检依据

## 3. 当前实现的约束位置

这轮改造主要落点会在这三处：

1. [src/strategies/base.py](src/strategies/base.py)
2. [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)
3. [src/strategies/agent.py](src/strategies/agent.py)

当前状态简述：

- [src/strategies/base.py](src/strategies/base.py) 里的 execute_sql 已经返回结构化 JSON，也已经提供 result_shape、duplicate_summary、hints，但对 join/filter 错误的诊断仍偏弱
- [src/strategies/base.py](src/strategies/base.py) 里的 profile_column 已能给出 top_values 或 min/max，但还没有显式告诉模型“这个列适不适合当前过滤条件”
- [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py) 已经要求先 get_schema、再 profile_column、再 execute_sql，但这些规则目前更像 SOP 文本，不是严格的决策约束
- [src/strategies/agent.py](src/strategies/agent.py) 已经有 pre_final_check 和 final_answer 自动验证，但这个检查还是太晚，主要发生在 candidate SQL 已经基本定型之后

## 4. 改造优先级

### P0：增强 execute_sql 的诊断价值

这是最高优先级。

原因：Top failure modes 里 join/filter/column/grouping/aggregation 都属于“SQL 已经成型，但语义错了”。这类问题最依赖 execute_sql 返回能否让模型看出错位，而不是单纯知道“SQL 能跑”。

建议改造：

1. 在 execute_sql 返回里补充更明确的 validation_flags
2. 把现有 hints 从自然语言提示升级为稳定字段
3. 增加 projection sanity 信息，帮助判断 SELECT 形状是否匹配问题要求
4. 增加 join expansion 风险信号，帮助模型更快识别 DISTINCT / GROUP BY / join path 问题

建议新增字段：

- validation_flags.possible_empty_filter
- validation_flags.possible_wrong_grain
- validation_flags.possible_join_expansion
- validation_flags.possible_projection_mismatch
- validation_flags.scalar_expected_but_multirow
- validation_flags.list_expected_but_scalar
- key_column_profile.first_column_unique_ratio
- key_column_profile.first_column_repeat_hint

为什么先做这个：

- incorrect_join_condition、Missing Join、Incorrect grouping、Incorrect Aggregation 都能直接从结果形状和重复模式中受益
- Incorrect filtering、Incorrect condition 也常表现为空结果、异常行数、异常 shape
- 这是“一次增强，多类错误受益”

预期收益：

- 降低 join/filter/grouping 类错误
- 降低模型把“能跑通”误判为“语义正确”的概率

### P1：收紧 prompt，把工具顺序从软建议变成强约束

这是第二优先级。

原因：当前 prompt 已经写了 SOP，但从历史行为看，激进模型仍会跳过 profile / execute 的中间验证，直接收口到 final_answer。虽然现在 final_answer 会自动验证，但那一步太晚了。

建议改造 [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)：

1. 明确区分两类问题：
   - schema uncertainty
   - literal/filter uncertainty
2. 对 literal/filter uncertainty 增加强制动作要求
3. 把 final_answer 的前置条件写成 if-then 约束，而不是一般性建议
4. 把“shape check”写得更具体，要求模型先判断问题目标是 scalar、entity list、ranked rows、grouped table 中哪一种

建议新增的 prompt 约束：

1. 如果 WHERE 依赖字符串、枚举值、状态值、国家/语言/类别名，且值不是问题中显式给出，必须先 profile_column
2. 如果 SQL 含 JOIN 且输出不是聚合标量，必须先 execute_sql 检查是否出现重复实体或异常行数
3. 如果问题要求的是“数量/最大值/最小值/唯一值”，必须在 final_answer 前做一次口头 shape classification
4. 如果 execute_sql 返回 possible_join_expansion 或 possible_projection_mismatch，则禁止直接 final_answer

为什么放在 P1 而不是 P0：

- prompt 只能约束动作顺序，但不能替代 execute_sql 的观察质量
- 如果工具结果不够强，单独加 prompt 只是提高调用次数，不一定提高准确率

### P1：升级 profile_column，使其更偏“过滤决策工具”

这和上一条同级。

原因：Top 失败模式第 2 位就是 Incorrect filtering，且多类 column usage / column reference 错误都和“到底该在哪列上过滤、字面量是否合理”有关。

当前 [src/strategies/base.py](src/strategies/base.py) 的 profile_column 已能输出 top_values 和 min/max，但还缺两类关键能力：

1. 没有直接告诉模型某列值域是否像 category/filter column
2. 没有把 literal matching 的可疑情况显式暴露出来

建议改造：

1. 在 profile_column 返回中加入 column_role_hints
2. 给 text 列加入 normalized_top_values
3. 给 text 列加入 distinct_ratio 和 null_ratio
4. 增加 value_examples_exact 与 value_examples_fuzzy 的区分

建议新增字段：

- column_role_hints.likely_categorical
- column_role_hints.likely_identifier
- column_role_hints.likely_free_text
- distribution.distinct_ratio
- distribution.null_ratio
- normalized_top_values

如果只允许新增一个工具，而不是只升级现有工具，那么最值得新增的是：

- resolve_filter_value(table_name, column_name, mention)

这个工具的目标不是做复杂语义检索，而是把问题里的 mention 和数据库里的真实值做轻量对齐，解决：

- 单复数
- 大小写
- 空格/前后缀
- 缩写/全称

这是针对 filtering 错误的最高性价比工具。

### P2：把 pre_final_check 前移，增加中间阶段自检

原因：现在 [src/strategies/agent.py](src/strategies/agent.py) 里的 pre_final_check 发生在 final_answer 临门一脚，属于 late-stage correction。它能兜底，但对 join/filter 这类结构性错误来说，发现得太晚。

建议改造：

1. 在 execute_sql 成功后，如果结果是 multi-row table，自动插入一次 shape/grain self-check
2. 对含 JOIN 的查询，在 execute_sql 后自动追加一句固定提示：
   - check join multiplicity
   - check whether DISTINCT is required
   - check whether grouping grain matches the question
3. 对含 GROUP BY 或聚合函数的 SQL，在 execute_sql 后自动追加 aggregation-specific self-check

这一层不需要新增工具，只需要更细的 tool result prompt 模板。

落点：

- [src/strategies/agent.py](src/strategies/agent.py)
- [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)

为什么不是 P1：

- 它本质上是 agent loop 细化，而不是新信息来源
- 若 execute_sql/profile_column 自身信息密度不够，前移自检收益有限

### P2：针对 column/reference 错误增加列选择约束

原因：Wrong Column Usage 与 Incorrect Column Reference 合计很高，说明模型并不只是 join 错，也经常在“哪列才是语义目标列”上出错。

建议做法：

1. 在 get_schema 返回里对主键、外键、文本列、数值列增加更明显的 role 标记
2. 在 prompt 里明确区分：
   - identifier column
   - label/name column
   - measure column
3. 在 final_answer 前要求模型检查：SELECT 的列是否对应题目要的对象，而不是关联表里的 ID 或技术列

如果要加轻量工具，可考虑：

- explain_column_role(table_name, column_name)

但这不是首选。更优先的做法是直接增强 get_schema 的输出语义。

### P3：暂缓重型新工具

这一轮不建议优先做：

1. SQL diff against gold 类工具
2. query planner / explain plan 工具
3. 多个细碎 execute_scalar / execute_exists / execute_count 工具
4. 复杂 schema graph reasoning 工具

原因：

1. full_v2 报告里的高频错误，还可以先通过更强的验证反馈解决
2. 新工具过多会抬高选择成本
3. 当前 agent 已经不是“无工具可用”，而是“验证观察质量不足”

## 5. 推荐实施顺序

建议下一轮按下面顺序推进：

1. 先改 [src/strategies/base.py](src/strategies/base.py) 的 execute_sql 返回结构
2. 再改 [src/strategies/base.py](src/strategies/base.py) 的 profile_column 返回结构，或补一个 resolve_filter_value 工具
3. 再改 [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py) 的 agent 初始 prompt 和 tool result prompt
4. 最后改 [src/strategies/agent.py](src/strategies/agent.py) 的中间自检插入逻辑

换句话说：

- 先增强观察
- 再增强约束
- 最后增强控制流

## 6. 如果只能做一件事

如果下一轮只能做一项改造，我建议选：

1. 升级 execute_sql 的结构化验证信号

不是因为 prompt 不重要，而是因为当前 top failure modes 的共同点都是：

- 模型已经写出了可执行 SQL
- 但没有从执行结果里足够快地识别语义错位

这时，最有效的不是再告诉它“请认真一点”，而是让 tool result 本身更像一个可机器消费的语义诊断接口。

## 7. 建议验证方式

下一轮改造后，不要直接全量重跑全部策略。建议按以下顺序验证：

1. 先只跑 agent_heuristic + 1 个模型的小样本回归
2. 再挑 full_v2 里 join/filter/column/grouping 的代表错例做定向复验
3. 如果这组错例改善明显，再扩大到 Spider extra 全量

建议重点回看的指标：

1. incorrect_join_condition 是否下降
2. Incorrect filtering 是否下降
3. final_answer 前 execute_sql 的有效验证率是否上升
4. 模型是否减少“能跑就交”的行为

## 8. 最终优先级清单

按工程顺序压缩成一句话：

1. P0：增强 execute_sql 的 validation_flags、projection/grain/join expansion 诊断
2. P1：收紧 prompt 中对 profile_column 和 execute_sql 的前置约束
3. P1：升级 profile_column，必要时新增 resolve_filter_value
4. P2：把 pre_final_check 前移到 execute_sql 之后的中间阶段
5. P2：增强 get_schema 对列角色的显式标注
6. P3：暂缓重型新工具，先看验证层增强后的收益