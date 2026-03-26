# agent_heuristic 策略专家咨询说明

## 1. 这份文档的目的

这份文档面向对本项目完全不了解的外部专家，目的是让对方快速理解：

- 我们在做什么项目
- agent_heuristic 策略当前是如何实现的
- 我们为该策略提供了哪些工具
- 我们在 Gemini 系列模型上观察到了什么异常现象
- 我们已经定位并修复了哪些实现问题
- 我们仍然不确定的点是什么
- 希望专家重点给出哪些方面的建议

如果专家时间有限，建议至少阅读本文件，并配合查看本文最后列出的 3 到 5 个关键代码文件。

## 2. 项目背景

项目名称：NL2SQL_experiment

项目目标：评估多种大语言模型在多种 Text-to-SQL 策略下的表现，覆盖 Spider、BIRD、CoSQL、Spider 2.0 等标准数据集。

目前与本次咨询直接相关的是：

- 数据集：Spider
- 难度：Extra Hard 子集
- 策略：agent_heuristic
- 重点模型：
  - gemini-3-flash-preview
  - gemini-3.1-flash-lite-preview

项目整体说明可参考：[readme.md](readme.md)

## 3. 我们要咨询的核心问题

我们想请专家帮助判断以下问题：

1. 当前 agent_heuristic 提供给模型的工具集合是否合理
2. 当前工具是否功能不足，尤其是在 SQL 验证、值探查、错误纠正方面
3. 我们是否应该新增工具，如果要新增，最值得增加的是什么
4. 我们是否已经给了过多或过强的工具，反而增加了模型决策负担
5. 当前策略中，问题的根因更偏向：
   - prompt / tool design
   - tool 返回格式
   - agent loop 控制流
   - 或模型本身的行为偏好

## 4. agent_heuristic 的当前设计

### 4.1 设计目标

agent_heuristic 是一个轻量级工具调用式 NL2SQL agent。

核心流程是：

1. 把数据库 schema 和自然语言问题发给模型
2. 模型返回一个 JSON 动作
3. 系统执行动作对应的工具
4. 将工具结果反馈给模型
5. 模型继续调用工具，直到返回 final_answer

当前实现文件：

- [src/strategies/agent.py](src/strategies/agent.py)
- [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)
- [src/strategies/base.py](src/strategies/base.py)

### 4.2 当前提供给模型的工具

当前真正提供给模型使用的信息工具只有 2 个：

1. execute_sql(query)
2. inspect_values(table, column, value)

另有一个终止动作：

3. final_answer(sql)

其中 final_answer 更像协议动作，不是信息获取工具。

### 4.3 当前 prompt 对工具的约束

当前 prompt 明确要求：

- 每轮只返回一个 JSON 对象
- 不输出解释、markdown、chain-of-thought
- final_answer 前必须执行同一条候选 SQL，除非该 SQL 已成功执行过
- 对不确定的字符串字面量使用 inspect_values
- 不要只做 schema 级探测，要验证最终 SQL 本身

对应代码位置：

- [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)

### 4.4 当前 agent loop 的关键行为

当前 agent loop 的几个关键点：

1. 支持单条模型响应中包含多个 JSON 动作，并按顺序消费
2. 如果模型直接给出 final_answer，但这条 SQL 之前没有成功执行过，系统会自动执行一次该 SQL，再把结果反馈给模型
3. 记录 steps 作为中间过程，便于日志分析
4. 对工具输出进行截断，防止 prompt 过长

对应代码位置：

- [src/strategies/agent.py](src/strategies/agent.py)

## 5. 当前工具的具体实现

### 5.1 execute_sql

当前行为：

- 接收任意 SQL 字符串
- 在 SQLite 数据库上执行
- 如果报错，返回 Error: ... 文本
- 如果结果为空，返回 Query executed successfully. Result: (empty)
- 如果有结果，返回列名和前若干行样例

特点：

- 功能很强，几乎任何 SQL 验证都可以用它完成
- 但返回值是非结构化字符串
- 模型需要自己从文本中判断是：
  - 语法错误
  - 运行时错误
  - 空结果
  - 结果被截断
  - 结果是否足以支撑 final_answer

对应代码：

- [src/strategies/base.py](src/strategies/base.py)

### 5.2 inspect_values

当前行为：

- 接收 table、column、value
- 用 LIKE 模糊匹配检查某值在某列中是否存在
- 如果存在，返回匹配数和最多 3 个样例值
- 如果不存在，返回 No rows found ...

特点：

- 适合做字符串字面量存在性检查
- 不适合做更通用的列值探查
- 无法很好支持这些场景：
  - 列里有哪些典型值
  - 应该用 cat 还是 cats / Cat / dog / code 值
  - 某列是否适合做过滤条件

对应代码：

- [src/strategies/base.py](src/strategies/base.py)

## 6. 我们观察到的异常现象

### 6.1 直接动机

我们最初观察到：

- 在 agent_heuristic 策略下，gemini-3-flash-preview 的表现异常偏低
- 这个结果与我们对该模型能力定位的预期不符
- 尤其是与 gemini-3.1-flash-lite-preview 的相对表现相比，显得不自然

这让我们怀疑：

- 问题不一定是模型本身能力不足
- 也可能是 agent 协议、工具设计、返回格式、控制流等实现问题，对 flash 风格不够友好

### 6.2 定量现象摘要

我们对两份 Spider agent_heuristic 日志做了比较：

- flash 日志：log/experiments/spider_agent_heuristic_gemini-3-flash-preview_20260324.jsonl
- lite 日志：log/experiments/spider_agent_heuristic_gemini-3.1-flash-lite-preview_20260323.jsonl

统计范围：仅统计成功产出 predicted_sql 的记录。

结果如下：

#### gemini-3-flash-preview

- 成功记录数：165
- 含 execute_sql 的记录数：116
- 含 inspect_values 的记录数：15
- 第一动作就是 final_answer 的记录数：40
- 从未执行任何 execute_sql 就 final_answer 的记录数：49
- 属于“浅探测后立刻提交”的记录数：56

首步模式分布：

- final_answer_first：40
- distinct_probe：31
- limit_5_probe：29
- execute_final_sql_directly：28
- other_exec：26

#### gemini-3.1-flash-lite-preview

- 成功记录数：166
- 含 execute_sql 的记录数：166
- 含 inspect_values 的记录数：9
- 第一动作就是 final_answer 的记录数：0
- 从未执行任何 execute_sql 就 final_answer 的记录数：0
- 属于“浅探测后立刻提交”的记录数：8

首步模式分布：

- execute_final_sql_directly：142
- other_exec：20
- distinct_probe：4

### 6.3 初步解释

这些现象说明：

1. 问题不在于工具数量太多
2. 真正的问题更像是：
   - execute_sql 过于宽泛，既被当验证工具，也被当低价值探针
   - inspect_values 过窄，导致模型很少用它
   - flash 更容易走“先做浅探测或直接提交”的路径
   - lite 更容易走“直接执行候选 SQL 并验证”的路径

也就是说，当前协议设计可能在系统性放大不同模型的风格差异。

## 7. 我们已经定位并修复过的问题

### 7.1 resume 逻辑问题

之前 JSONL resume 逻辑会把失败样本也当成已完成，从而导致失败样本不被重跑。

我们已修复：

- 只有真正成功且产出有效 SQL 的记录才会被视作 completed

对应文件：

- [src/runner/log_writer.py](src/runner/log_writer.py)
- [src/runner/experiment_runner.py](src/runner/experiment_runner.py)

这个问题不是当前要咨询的核心，但它会影响历史实验的完整性判断。

### 7.2 final_answer 未验证即接受

之前如果模型直接给 final_answer，系统会直接接受。

我们已修复：

- 如果 final_answer 的 SQL 没有被成功执行过，系统会自动先执行一次该 SQL
- 再把结果反馈给模型，由模型确认或修正

### 7.3 单响应多动作被静默丢失

之前如果模型一条响应中包含多个 JSON 动作，系统只会解析并执行第一条，其余动作会被静默忽略。

我们已修复：

- 现在会解析多条动作
- 并按顺序逐条消费

对应文件：

- [src/strategies/agent.py](src/strategies/agent.py)
- [test/test_strategies.py](test/test_strategies.py)

## 8. 代表性案例

### 8.1 案例 A：多动作响应被旧逻辑截断

样本：spider_dev_175

问题：

- flash 在第一条响应里同时给出了：
  - 一个 execute_sql
  - 一个 refinement execute_sql
  - 一个 final_answer
- 旧逻辑只执行第一条动作
- 后续 refinement 和 final_answer 被丢掉

该样本的第一条模型响应如下：

```text
LLM: {"tool":"execute_sql","arguments":{"query":"SELECT Maker, COUNT(*) FROM model_list GROUP BY Maker HAVING COUNT(*) >= 2"}} refinement item: {"tool":"execute_sql","arguments":{"query":"SELECT Country, COUNT(*) FROM car_makers GROUP BY Country HAVING COUNT(*) > 3"}} refinement item: {"tool":"final_answer","arguments":{"sql":"SELECT T1.Id, T1.Maker FROM car_makers AS T1 JOIN model_list AS T2 ON T1.Id  =  T2.Maker GROUP BY T2.Maker HAVING COUNT(*)  >=  2 INTERSECT SELECT T1.Id, T1.Maker FROM car_makers AS T1 JOIN car_makers AS T2 ON T1.Country  =  T2.Country GROUP BY T1.Id HAVING COUNT(*)  >  3"}}
```

这说明：

- 模型并不是完全不会规划
- 但旧协议无法正确消费这种紧凑型多动作响应

### 8.2 案例 B：未执行任何 SQL 就直接提交最终答案

代表样本：

- spider_dev_62
- spider_dev_85
- spider_dev_86

这些样本中，模型直接输出 final_answer，没有先执行候选 SQL。

这类行为让我们担心：

- 现有 prompt 和工具设计并没有强制模型形成“先验证再提交”的稳定习惯
- 同时 execute_sql / inspect_values 的职责划分也不够清晰

## 9. 我们当前对工具设计的内部判断

这是我们当前的阶段性判断，供专家评估和反驳：

### 9.1 我们认为当前不是“工具过多”

当前只有 execute_sql 和 inspect_values 两个真正的信息工具，严格来说是偏少而不是偏多。

### 9.2 我们认为核心问题是“工具设计质量一般”

具体是：

1. execute_sql 太强但返回过弱
2. inspect_values 太窄，覆盖面不足
3. 模型被迫把 execute_sql 同时当作：
   - 验证工具
   - 值探查工具
   - schema 探针

### 9.3 我们当前最认可的优化方向

我们内部目前倾向于以下优化顺序：

1. 优化 execute_sql 的返回格式，尽量结构化
2. 将 inspect_values 升级为更通用的列值探查工具
3. 如仍有必要，再新增一个高价值工具，而不是一次性增加很多工具

我们当前不太倾向于立即增加很多工具，例如：

- list_tables
- describe_table
- explain_query_plan
- execute_scalar
- execute_exists
- 大量 schema reasoning 专用工具

原因是这些工具可能会进一步增加模型的选择负担，而不一定先解决核心问题。

## 10. 我们最希望专家回答的问题

如果专家时间有限，我们最希望对方回答以下问题：

1. 对于轻量级 Text-to-SQL agent，当前 2 个工具是否已经足够
2. execute_sql 应该继续保持“通用 SQL 执行器”，还是拆成更细的工具
3. execute_sql 是否应该改成结构化返回
4. inspect_values 是否应该升级为更泛化的列值探查工具
5. 如果只新增 1 个工具，最值得增加的是什么
6. 当前 agent loop 是否仍然过度依赖 prompt 纪律，而非依赖 tool interface 的可用性
7. 对于像 Gemini Flash 这类更激进、更压缩的响应风格，什么样的工具设计更稳健

## 11. 建议发给专家的代码文件

### 11.1 最小必发包

如果只发最少代码，建议发送：

1. [src/strategies/agent.py](src/strategies/agent.py)
2. [src/strategies/base.py](src/strategies/base.py)
3. [src/strategies/prompt_builder.py](src/strategies/prompt_builder.py)

这 3 个文件足以让专家理解：

- 工具集合
- prompt 协议
- agent loop
- 工具返回格式

### 11.2 建议补充发送

如果专家愿意多看一些内容，建议再附带：

4. [test/test_strategies.py](test/test_strategies.py)
5. 一个代表性日志样本摘录

其中日志建议不要直接发整个大文件，而是发：

- spider_dev_175 的对话片段
- 2 到 3 个“直接 final_answer、未验证”的样本
- 一段 lite 的对照样本

### 11.3 如果专家希望看完整实验上下文

可以再提供：

6. [readme.md](readme.md)
7. log/experiments/spider_agent_heuristic_gemini-3-flash-preview_20260324.jsonl
8. log/experiments/spider_agent_heuristic_gemini-3.1-flash-lite-preview_20260323.jsonl

注意：完整 JSONL 文件较大，不一定适合作为首次咨询材料。

## 12. 给专家的简短一句话摘要

如果需要用一句话介绍问题，可以这样说：

> 我们实现了一个轻量级 Text-to-SQL agent，当前只提供 execute_sql 和 inspect_values 两个工具；我们观察到 Gemini Flash 在该协议下出现异常低分，怀疑问题不在模型本身，而在于 execute_sql 返回过弱、inspect_values 过窄，以及当前 agent 协议对激进型模型风格不够友好，希望您帮助判断当前工具设计是否合理、应如何优化。

## 13. 备注

这份文档反映的是当前阶段性判断。

我们已经修复了一些明显的协议问题，例如：

- resume 逻辑只跳过真正成功样本
- final_answer 前自动验证候选 SQL
- 单响应多动作顺序消费

但我们尚未完成在修复后的协议上重新跑完整 Spider extra hard 对照实验，因此当前关于“工具设计是否足够好”的判断，仍希望由更有经验的专家进一步评估。