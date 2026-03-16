# LLM 供应商速率限制与并发配置

> 最后更新：2026-03-16  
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
    "gemini":        3,   # Vertex AI 限流严格，留出安全余量
}
```

### 为什么 Gemini 设为 3 而不是 5？

虽然测试结果显示并发 5 可通过，但实际使用中需考虑：

1. **多测试同时运行**：如果两个 batch 测试进程同时执行（如 `baseline_direct` 和 `agent`），
   每个进程的 Gemini 并发加在一起不能超过 API 上限。设为 3 意味着两个进程同时跑时
   总并发为 6，仍在安全线（~8）以下。
2. **Prompt 长度差异**：速率限制测试使用极简 prompt，实际 NL2SQL prompt 更长，
   服务端处理时间更长，并发窗口内累积的请求更多。
3. **Vertex AI 的限流策略**：除 RPM（requests per minute）外还有 TPM（tokens per minute）
   限制，长 prompt 会更快触发 TPM 限流。

### Batch 模式

`--batch` 参数会对各 provider 并发乘以 1.5 倍（上限 15）：

| Provider     | Normal | Batch |
|-------------|--------|-------|
| DeepSeek    | 10     | 15    |
| LongCat     | 10     | 15    |
| VectorEngine| 10     | 15    |
| Gemini      | 3      | 4     |

## 4. 多进程并行注意事项

项目的 `PROVIDER_CONCURRENCY` 是**进程级**信号量，无法跨进程共享。如果同时启动多个
`run_batch_test.py` 实例：

- **同一 provider 的实际并发 = 进程数 × 该 provider 的 concurrency 设置**
- 对于 Gemini，两个进程 × 3 = 6 并发，接近但未超过安全阈值 8
- 建议：**同时最多 2 个进程**；若需 3+ 进程，将 Gemini 并发降至 2

## 5. 调优建议

| 场景 | Gemini 设置 | 其他 Provider 设置 |
|------|------------|-------------------|
| 单进程运行 | 3 | 10 |
| 双进程并行 | 3 | 10 |
| 三进程并行 | 2 | 8 |
| 不含 Gemini 模型的测试 | — | 15 |

## 6. 重新测试

API 供应商的限流策略可能随时变化（升级配额、调整策略等），建议：

- 每次变更 API key 或供应商升级后重新测试
- 出现频繁 429 错误时降低对应 provider 的并发值
- 运行方法：`python -m test.test_rate_limits`
