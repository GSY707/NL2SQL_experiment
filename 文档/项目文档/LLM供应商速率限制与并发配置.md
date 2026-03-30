# LLM 供应商速率限制与并发配置

> 最后更新：2026-03-23  
> 测试脚本：`test/test_rate_limits.py`

## 1. 测试方法

使用 `test/test_rate_limits.py` 对每个 provider 发送递增并发请求（1→3→5→8→10→15），
使用极简 prompt（`Reply with only the word 'OK'.`），记录成功数、429 限流数和平均延迟。

```bash
python -m test.test_rate_limits                    # 默认梯度
python -m test.test_rate_limits --levels 1,5,10,20 # 自定义梯度
```

## 2. 测试结果（2026-03-16）

| Provider     | Model（测试用）        | 并发=5 | 并发=8 | 并发=10 | 并发=15 | 平均延迟 |
|-------------|----------------------|--------|--------|---------|---------|---------|
| DeepSeek    | deepseek-chat        | ✅ 全通过 | ✅ 全通过 | ✅ 全通过 | ✅ 全通过 | ~1.5s   |
| LongCat     | LongCat-Flash-Lite   | ✅ 全通过 | ✅ 全通过 | ✅ 全通过 | ✅ 全通过 | ~0.5s   |
| Gemini      | gemini-2.0-flash-lite| ✅ 全通过 | ❌ 2/8 限流 | —      | —      | ~13s    |
| VectorEngine| gpt-4o-mini          | ✅ 全通过 | ✅ 全通过 | ✅ 全通过 | ✅ 全通过 | ~3.5s   |

**关键发现：**
- **Gemini（Vertex AI）是瓶颈**：并发 8 时出现 `429 RESOURCE_EXHAUSTED`，安全上限约 5
- DeepSeek / LongCat / VectorEngine 在 15 并发内均无限流
- LongCat 延迟最低（~0.5s），Gemini 延迟最高（~13s）

## 3. 并发配置方案

配置位于 `src/scripts/run_batch_test.py` 中的 `PROVIDER_CONCURRENCY` 字典：

```python
PROVIDER_CONCURRENCY = {
    "deepseek":     10,
    "longcat":      10,
    "vectorengine": 10,
   "gemini":        1,   # 默认按“每个 Gemini 模型 1 个实验线程”执行
}
```

### Gemini 并发语义（2026-03-31 更新）

Gemini 现在默认使用 `--gemini-model-workers 1`，其含义是：

- **旧语义**：整个 Gemini provider 共用一个并发桶
- **新语义**：按模型分组限流，每个模型各自拥有一个并发桶，例如：
   - `gemini::gemini-2.0-flash-lite`
   - `gemini::gemini-2.5-flash-lite`
   - `gemini::gemini-3.1-flash-lite-preview`

并且默认情况下，每个桶的容量是 **1**，也就是：

- `gemini-2.0-flash-lite` 最多同时跑 1 个实验
- `gemini-2.5-flash-lite` 最多同时跑 1 个实验
- `gemini-3.1-flash-lite-preview` 最多同时跑 1 个实验

对应实现位于：

- `src/scripts/run_batch_test.py` 的 `get_concurrency_group()`
- `src/scripts/run_batch_test.py` 的 `build_group_limits()`
- `src/scripts/run_batch_test.py` 的 `run_experiments()`

这意味着多模型混跑时，不会再因为某一个 Gemini 模型被打满而阻塞其他 Gemini 模型。
同时，调度器现在会只提交“当前真正可运行”的实验，不再让大量等待中的任务先占住 `ThreadPoolExecutor` 的 worker。

### 为什么 Gemini 默认设为每模型 1？

虽然单模型在轻量压测里可能承受更高并发，但实际 NL2SQL 全量任务里更容易出现两个问题：

1. **后期集中打爆单模型**：当批次后半段只剩某一个 Gemini 模型时，旧调度会把多个 worker 都堆到同一个模型上，容易触发持续 429。
2. **等待任务占住全局 worker**：旧实现会先把 future 全部提交进线程池，再在 worker 内等待信号量，导致真正可运行的其他模型拿不到线程。
3. **真实 prompt 比压测重很多**：NL2SQL prompt 远比最小压测更长，TPM 更容易成为瓶颈。

如果确认某个 Gemini 模型的额度稳定，仍可手动传入更高的 `--gemini-model-workers`。

### Batch 模式

`--batch` 参数仍会对非 Gemini provider 并发乘以 1.5 倍（上限 15）。Gemini 默认建议保持每模型 1：

| Provider     | Normal | Batch |
|-------------|--------|-------|
| DeepSeek    | 10     | 15    |
| LongCat     | 10     | 15    |
| VectorEngine| 10     | 15    |
| Gemini      | 1/model| 1/model |

## 4. Vertex / Gemini 鉴权与重试改造（2026-03-23）

### 4.1 鉴权路径

Gemini 已从早期的 SDK + API Key 路径切换为 **Vertex AI global endpoint + OAuth access token**：

- 请求地址：
   - `https://aiplatform.googleapis.com/v1/projects/{project_id}/locations/global/publishers/google/models/{model}:generateContent`
- 当前实现优先读取 `config.yaml` 中的 Vertex 配置：

```yaml
vertex:
   project_id: "skzy-assistant"
   service_account_email: "vertex-express@skzy-assistant.iam.gserviceaccount.com"
```

程序会按以下顺序获取 Gemini 凭证：

1. 如果配置了 `service_account_email`，优先执行 `gcloud auth print-access-token --impersonate-service-account=...`
2. 如果 impersonation 失败，则回退到当前活动的 gcloud 用户账号
3. 统一向 Vertex AI global endpoint 发起请求

当前项目没有依赖 ADC，也不要求服务账号 JSON key 文件。

### 4.2 限流与重试策略

Gemini 的 `429 RESOURCE_EXHAUSTED` 现已按 **provider + model** 粒度处理，而不是整家 provider 一起熔断：

- 冷却 key 形如 `('gemini', model_name)`
- 一个模型被限流时，其他 Gemini 模型仍可继续运行

重试策略已改为 **截断指数退避**：

- 初始退避：1 秒
- 指数增长上限：16 秒
- 总重试窗口上限：60 秒
- 如果响应头包含 `Retry-After`，优先使用该值

对应实现位于 `src/common/llm_client.py`：

- `_handle_api_error()`
- `_compute_retry_delay()`
- `_call_gemini_vertex()`

### 4.3 当前运维结论

- 目前本地 Windows 环境已验证可通过 **gcloud 用户账号 + 服务账号 impersonation** 获取 token
- 如果服务账号权限暂时失效，程序仍可自动回退到当前 gcloud 用户，避免批量实验中断
- 现阶段 Gemini 的主要运行瓶颈仍是 Vertex 侧 `429 RESOURCE_EXHAUSTED`，不是鉴权问题

## 5. 多进程并行注意事项

项目的并发控制是**进程级**信号量，无法跨进程共享。如果同时启动多个
`run_batch_test.py` 实例：

- DeepSeek / LongCat / VectorEngine 仍遵循“同一 provider 的实际并发 = 进程数 × 该 provider 的 concurrency 设置”
- 对于 Gemini，同一模型的实际并发约为 “进程数 × gemini_model_workers”；不同 Gemini 模型之间不再共享同一个桶
- 例如两个进程同时运行 `gemini-2.0-flash-lite`，该模型的总并发约为 6
- 建议：**同时最多 2 个进程**；若需 3+ 进程，将 Gemini 并发降至 2

## 6. 调优建议

| 场景 | Gemini 设置 | 其他 Provider 设置 |
|------|------------|-------------------|
| 单进程运行 | 1/model | 10 |
| 双进程并行 | 1/model | 8-10 |
| 三进程并行 | 1/model | 6-8 |
| 不含 Gemini 模型的测试 | — | 15 |

## 7. 重新测试

API 供应商的限流策略可能随时变化（升级配额、调整策略等），建议：

- 每次变更 API key 或供应商升级后重新测试
- 出现频繁 429 错误时降低对应 provider 的并发值
- 运行方法：`python -m test.test_rate_limits`
