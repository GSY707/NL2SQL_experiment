# LLM 与 Agent 框架可行性验证报告

**日期**: 2026-02-01  
**阶段**: 2.2 技术可行性验证

## 1. 摘要
本阶段主要验证了本项目核心依赖的 LLM API 服务及其工具调用能力，并确认了 Agent 框架（Vanna AI）的扩展性。我们成功通过代理接口和直连接口接入了三种主流模型，并完成了统一的客户端封装。

## 2. LLM API 接入测试

为了应对非标准的 API Endpoint 和多变的认证方式，我们构建了 `UnifiedLLMClient` (位于 `src/common/llm_client.py`)，支持以下三种接入模式：

### 2.1 模型测试结果矩阵

| 模型名称 | 接入方式 | 基础对话 | Tool Use (Function Calling) | Thinking Mode (CoT) | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-4o-mini** | Vectorengine 代理 | ✅ 成功 | ✅ **强** (支持并行调用) | ❌ 不支持 (原生无) | 最稳定的主力模型 |
| **Gemini-2.5-Lite** | Vertex AI SDK | ✅ 成功 | ✅ 支持 | ⚠️ 隐式支持 (Prompt层) | 需特殊 Key，适合长窗口/多模态 |
| **DeepSeek-V3** | Direct API (OpenAI兼容) | ✅ 成功 | ✅ 支持 (原生) | ✅ 支持 (R1变体) | 需使用直连 Key，代理接口暂不支持 Tool |
| **DeepSeek-V3.2** | Vectorengine 代理 | ✅ 成功 | ❌ 失败 (500 Error) | - | 仅可用作文本生成 |

### 2.2 接口规范差异
- **Vectorengine (GPT-4o-mini)**: 使用自定义 JSON 结构 (`model`, `input`, `output`)，需特殊适配。
- **Vertex AI (Gemini)**: 使用 Google `genai` SDK，认证方式为 API Key (非 ADC)，配置 `vertexai=True`。
- **DeepSeek Direct**: 符合 OpenAI 标准接口规范 (`/v1/chat/completions`)。

## 3. Agent 框架调研 (Vanna AI)

### 3.1 自定义 LLM 支持
- **结论**: ✅ 支持。
- **实现**: Vanna 允许通过继承 `VannaBase` 类并重写 `submit_prompt` 等方法来接入任意 LLM。
- **适配器**: 我们实现了 `GenericVannaLLM` 类，将 Vanna 的请求转发给 `UnifiedLLMClient`，从而复用了所有已接入的模型。

### 3.2 局限性与解决方案
- **问题**: Vanna 默认强依赖 OpenAI 格式的 Function Calling 来进行 SQL 验证与修正。
- **解决**: 
    - 对于 **GPT-4o-mini**，已验证其在代理接口上的 Tool Use 能力，可直接支持 Vanna 高级功能。
    - 对于 **其他模型**，若 Tool Use 不稳定，Vanna 可回退到 Prompt 工程模式（Text-to-SQL），本项目已在 Client 层预留了兼容性接口。

## 4. 结论与已产出工件

### 4.1 结论
技术路径已打通， **Vanna + UnifiedLLMClient + GPT-4o-mini/Gemini** 是可行的 NL2SQL 解决方案。

### 4.2 核心工件
1.  **统一客户端代码**: `src/common/llm_client.py` (已纳入正式代码库)
2.  **密钥配置**: `keys.yaml` (已安全配置)

### 4.3 待办事项 (移交下一阶段)
- [ ] Log Schema 设计 (用于记录 Prompt/SQL/Result)
- [ ] 向量数据库选型 (ChromaDB 优先)
