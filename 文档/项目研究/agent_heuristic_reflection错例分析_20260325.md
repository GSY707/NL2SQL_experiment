# agent_heuristic reflection 错例分析（2026-03-25）

## 1. 分析对象

本报告基于以下实验日志：

- [log/experiments/spider_agent_heuristic_gemini-3-flash-preview_20260325.jsonl](log/experiments/spider_agent_heuristic_gemini-3-flash-preview_20260325.jsonl)

实验配置：

- 数据集：Spider
- 难度：extra
- 策略：agent_heuristic
- 模型：gemini-3-flash-preview

## 2. 总体结果

本轮共 100 个样本：

- 成功产出 predicted_sql：91
- 无 predicted_sql：9
- execution_match = true：59
- execution_match = false：32

针对这 32 个 execution wrong 样本，反思链路触发情况如下：

- 触发 reflection：32
- 成功产出 explanation：18
- reflection 触发了但未产出 final_reflection：13
- reflection 因传输/API 错误失败：1

结论很明确：

1. reflection 机制已经实际生效，不是“写了代码但没被调用”。
2. 当前最大短板不是 trigger，而是收口率，尤其是模型在查完工具之后没有稳定输出 final_reflection。

## 3. 已成功解释的主错误类型

下面按主错误类型做一版归类。这里是“主标签”归类，不是多标签统计，因此总数接近 explanation 成功数。

### 3.1 聚合目标或题目目标理解错误

数量：9

典型表现：

- 把题目要的 aggregate value 错做成 ID 列表
- 把“most popular”理解成总量最大，而 gold 采用出现频次最大
- 把“youngest”类题目按不同目标函数求解

代表样本：

- spider_dev_917
	说明：模型返回了 student ID 列表，而题目要的是最低分 min(grade)。
- spider_dev_756
	说明：模型把“most popular language”解释成 speaker 总量最大，gold 则按国家出现次数计数。

这类错误说明主代理仍然会在“题目真正要求的输出对象”上偏移，reflection 在这类 case 上相对能给出比较具体的诊断。

### 3.2 join 路径或关系约束错误

数量：5

典型表现：

- 把需要独立判断的条件过早 join 在一起
- 因 join 方式不同而过滤掉本不该丢失的实体
- 缺失 DISTINCT，导致关系展开后重复行影响结果

代表样本：

- spider_dev_151
	说明：预测 SQL 用 UNION 和 join 组合方式不同于 gold，导致包含了缺少对应 cars_data/car_names 记录的模型。
- spider_dev_944
	说明：缺少 DISTINCT，关系展开后同一 professional 被重复返回。

这类错误说明主代理已经能找到大致相关表，但在“何时 join、在哪一层去重、哪些约束必须独立验证”上仍不稳定。

### 3.3 字面量或表面形式错误

数量：1

代表样本：

- spider_dev_240
	说明：模型根据真实数据使用了带前导空格的机场代码，但 gold 使用无空格写法，最终结果集不一致。

这类错误数量不多，但反映出一个很重要的事实：有些失败并不是“模型不会”，而是“数据真实值”和 gold 逻辑存在张力”。

### 3.4 投影形状或列顺序错误

数量：1

代表样本：

- spider_dev_541
	说明：题目同时要求输出 id 和 student id，模型只保留了一次 student_id，导致投影形状不匹配。

这说明主代理在 SQL 语义接近正确时，仍可能在最终 SELECT 形状上丢细节。

### 3.5 gold 或评估口径可疑

数量：至少 2 个可明确识别样本

代表样本：

- spider_dev_561
	说明：题目说 all lines，但 gold 只取了 line_1 和 line_2。
- spider_dev_945
	说明：gold 的 cross join 逻辑并不符合题意，但 evaluation 仍按 gold 行为判定。

这类样本不应简单归因于模型失误。它们更适合作为“数据集/评估异常样本”单独沉淀。

## 4. 未产出 final_reflection 的失败模式

数量：13

这是当前 reflection 覆盖率的核心瓶颈。

从最后几步的行为模式看，主要分两类：

### 4.1 工具越查越多，但不收口

典型末尾模式：

- execute_sql -> execute_sql -> execute_sql

代表样本：

- spider_dev_231
- spider_dev_548

这说明模型已经进入“对比 predicted SQL 和 gold SQL”的正确轨道，但缺少一个稳定的停止条件，最后在步数耗尽前没有给出总结。

### 4.2 连续 unrecognized 或空响应

典型末尾模式：

- unrecognized -> unrecognized -> unrecognized

代表样本：

- spider_dev_547

这说明有一部分 reflection 失败并不是 reasoning 问题，而是输出协议不稳或者 API 返回异常内容。

## 5. reflection 自身的传输失败

数量：1

代表样本：

- spider_dev_222

错误表现：

- reflection 阶段再次遭遇 Gemini 断连，超过 transient retry window

现在这类错误已经被 runner 记录为：

- output.reflection.status = error
- output.reflection.error_message = ...

并且不会再中断整轮实验。这一点已经修复完成。

## 6. 当前阶段判断

这轮日志给出的信息比之前清楚很多：

1. 反思机制已经能帮助我们识别“主代理到底错在什么地方”。
2. 主错误类型集中在：
	 - 目标对象/聚合理解偏移
	 - join 路径与去重控制不稳
	 - 少量字面量和投影形状问题
3. 当前反思链路最大的工程问题不是准确性，而是收口率。

也就是说，下一阶段比起继续加很多新工具，更值得先做的是：

1. 提高 reflection 的 final_reflection 输出率
2. 把 gold/评估可疑样本单独标记出来，避免把数据问题误算成模型问题

## 7. 本轮后续优化

基于本报告，本轮已同步做了两项优化：

1. 将 reflection 默认最大步数从 6 提高到 8。
2. 当 reflection 达到步数上限仍未给出 final_reflection 时，额外追加一次强制收口提示，要求模型立即输出 final_reflection，而不是继续调用工具。

对应代码位置：

- [src/strategies/agent.py](src/strategies/agent.py)
- [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)
- [config.yaml](config.yaml)

这一步的目标不是“让 explanation 更长”，而是提高这 13 个未收口样本里的收口率。

## 8. 定向复验结果

为了验证上面的收口优化是否真的有效，我们没有直接重跑整套 100 题，而是做了两轮更便宜的定向复验。

### 8.1 第一轮：复验原先 14 个“未解释或报错”样本

输入样本：

- spider_dev_231
- spider_dev_548
- spider_dev_547
- spider_dev_907
- spider_dev_168
- spider_dev_227
- spider_dev_760
- spider_dev_226
- spider_dev_819
- spider_dev_542
- spider_dev_166
- spider_dev_937
- spider_dev_222
- spider_dev_232

复验日志：

- [log/experiments/spider_agent_heuristic_gemini-3-flash-preview_reflection_probe_20260325_183736.jsonl](log/experiments/spider_agent_heuristic_gemini-3-flash-preview_reflection_probe_20260325_183736.jsonl)

结果：

- 14 / 14 触发 reflection
- 9 / 14 产出 explanation
- 2 / 14 仍无 explanation
- 3 / 14 因 API 断连失败

但这轮复验也暴露了一个新的工程问题：

- 其中 2 个所谓的“成功 explanation”实际上是假阳性
- 模型在 forced closeout 阶段又返回了一个 tool-call JSON
- 当时的 fallback 逻辑把这段 JSON 文本误记成 explanation

所以，这一轮只能说明 forced closeout 有帮助，但不能直接把 9 / 14 视为最终可信覆盖率。

### 8.2 第二轮：修复假阳性后，仅复验 5 个 forced-closeout 样本

修复点：

1. forced closeout 如果收到错误的 tool-call，不再直接把它当 explanation
2. 遇到错误 tool-call 时，会追加一次明确纠错重试
3. 只有真正的 final_reflection，或非 JSON 的自由文本，才会被当作 explanation

复验样本：

- spider_dev_222
- spider_dev_226
- spider_dev_227
- spider_dev_231
- spider_dev_819

复验日志：

- [log/experiments/spider_agent_heuristic_gemini-3-flash-preview_reflection_probe_20260325_190442.jsonl](log/experiments/spider_agent_heuristic_gemini-3-flash-preview_reflection_probe_20260325_190442.jsonl)

结果：

- 5 / 5 全部成功产出真正的 final_reflection
- 不再出现“tool-call JSON 被误算为 explanation”的假阳性
- 这 5 个样本全部带有 forced_closeout 标记，说明确实是新 closeout 逻辑在起作用，而不是普通 reflection 路径偶然恢复

这说明当前优化至少在一类典型 failure mode 上已经是有效且干净的：

- 模型先走对了排查路径
- 但在步数耗尽时不会自然收口
- 经过强制 closeout 和一次纠错重试后，可以稳定给出 final_reflection

## 9. 当前结论

截至目前，我们对 reflection 的判断可以更新为：

1. trigger 已经没有问题，wrong case 会稳定进入 reflection。
2. best-effort 降级已经没有问题，reflection 自己失败不会拖垮主实验。
3. forced closeout 对“查很多工具但不收口”的样本是有效的。
4. 仍然剩下两类问题：
	- API 断连 / 429 导致的 reflection 失败
	- 连续 unrecognized 或空响应导致的协议失稳

因此，下一步如果继续优化，优先级应该是：

1. 提高 unrecognized/空响应场景下的收口率
2. 降低 Gemini 429/断连对 reflection 子流程的影响
3. 将 gold/评估可疑样本单列，避免错把评估问题归因为模型问题
