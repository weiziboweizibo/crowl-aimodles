# 单卡输出加速实测（Qwen3.8-27B FP8 · MTP / 连续批处理）

> 日期：2026-10-25　|　平台：GPU1 单卡 RTX PRO 6000 Max-Q（96 GB，300W）
> 问题：**单卡还能不能让输出更快？** 答案：**能，但要分清"单条更快"和"总量更快"**。
> 当前部署已切换到 **MTP 投机解码 + `--max-num-seqs 8`**（模型名 `qwen3.8-27b-fp8` 不变，端口 8000）。

## 1. 先看物理上限：单流 decode 已经贴着带宽墙

FP8 权重 28.4 GB，单流每生成 1 个 token 必须把权重读一遍：
`28.4 GB ÷ 1472 GB/s(HBM) ≈ 19.3 ms ⇒ 理论上限 ≈ 52 tok/s`。

实测（无 MTP）：

| 场景 | decode | 说明 |
|---|---:|---|
| 8K 上下文，生成 256 token | **47.5 tok/s** | 达到带宽上限的 **91%** |
| 64K 上下文，生成 256 token | **42.9 tok/s** | 多出 64K 注意力计算 ≈ 5 ms/token |

⇒ **不改变"每 token 读多少字节"的前提下，单流没有多少空间**。

## 2. 杠杆一：MTP 投机解码（单条更快，短上下文有效）

Qwen3.8 自带 MTP（`mtp_num_hidden_layers=1`），vLLM 用 `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` 可直接启用（架构自动解析为 `Qwen3_5MTP`）。

| 场景 | 无 MTP | **MTP（num_spec=2）** | 提升 | MTP 接受率 |
|---|---:|---:|---:|---:|
| 8K 上下文，256 token（重复文本） | 47.5 tok/s | **96.4 tok/s** | **2.03×** | 100%（文本高度重复，属上界） |
| 真实 chat 问答（181 token 输出，thinking off） | ≈47.5 tok/s（同规模基线） | **84.8 tok/s** | **≈1.79×** | **59.8%**（真实文本） |
| 64K 上下文，256 token | 42.9 tok/s | **42.7 tok/s** | ≈0 | 100% |

**为什么 64K 不涨**：64K 时 decode 时间 ≈ 权重读取 19 ms + 注意力 ~5 ms；MTP 只省"权重读取"，但验证 3 个 token 的注意力开销更高（64K 下注意力占比 ~21%），两头抵消。**结论：MTP 适合短/中上下文对话，长文档场景无益。**

## 3. 杠杆二：连续批处理（总量更快，单卡最大杠杆）

`--max-num-seqs 8`，8 个并发请求、各 8K 上下文、各 128 token：

| 指标 | 值 |
|---|---|
| 总墙钟 | 3.07 s |
| 总生成 token | 1,024 |
| **聚合 decode** | **333 tok/s**（单流约 47 → **7.1×**） |
| 单请求平均 TTFT | 1.26 s |
| 单请求完成时间 | 3.01–3.07 s（每条约 42 tok/s，延迟几乎不变） |

⇒ 如果"输出更快"指的是**系统总吞吐**（多用户/批量生成/蒸馏打标），提高并发是最大收益，且不需要改模型。KV 容量 802k tokens 足够支撑 8–16 路短上下文并发；若 `--max-num-seqs` 提到 16/32，聚合吞吐还能再涨（短上下文场景）。

## 4. 其他可做/不可做的项

| 手段 | 预期 | 结论 |
|---|---|---|
| **INT4 权重量化**（W4A16/AWQ/GPTQ，权重 28→~14 GB） | 单流理论上限 ~95–100 tok/s（约 FP8 的 2×） | 可行但需下载社区量化 + 质量验证；有精度风险 |
| 提高 `--max-num-seqs`（8→16/32）+ 短上下文 | 聚合吞吐继续线性上升 | 推荐用于批量/打标场景 |
| 关闭 thinking / `reasoning_effort=low`、限制 max_tokens | 感知延迟显著下降（少生成推理 token） | 对话场景最划算的"体感加速" |
| KV cache 用 fp8（`--kv-cache-dtype fp8`） | 只省显存（KV 减半），单流 decode 几乎不变 | 长上下文容量场景可用 |
| 提高功耗墙 300→325W | decode 是带宽受限，收益很小 | 不建议 |
| torch.compile / CUDA graph / FP8 / 前缀缓存 / 分块预填充 | 已开启 | 无额外空间 |

## 5. 当前部署与取舍

- 运行参数：`--speculative-config '{"method":"mtp","num_speculative_tokens":2}' --max-num-seqs 8 --max-model-len 262144 --gpu-memory-utilization 0.90`
- 权重 28.94 GiB（MTP 层 +0.5 GiB），KV **802,623 tokens（3.06×）**；比无 MTP 的 880,988 tokens 少 **8.9%**（MTP 层 + KV padding 占用）
- **建议**：
  - 聊天/短上下文/多并发 → 保持 MTP + seqs 8；
  - 主要跑 256K 长文档、且需要最大 KV 容量 → 关 MTP（去掉 `--speculative-config`）换回 881k tokens / 仍可 2×256K 并发。

## 6. 复现

```bash
# 当前 MTP 配置启动
cd .
export CUDA_VISIBLE_DEVICES=1
nohup vllm serve /models/Qwen3.8-27B-FP8 \
  --served-model-name qwen3.8-27b-fp8 --max-model-len 262144 \
  --gpu-memory-utilization 0.90 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --limit-mm-per-prompt '{"image":1,"video":0}' --port 8000 \
  > ./serve_fp8_mtp.log 2>&1 &

# 单流/批量测试
MODEL_NAME=qwen3.8-27b-fp8 python bench.py completion short_8k.txt 256
MODEL_NAME=qwen3.8-27b-fp8 python bench.py completion long_64k.txt 256
# 拒绝率统计：curl -s localhost:8000/metrics | grep spec_decode
```

日志：`./serve_fp8_mtp.log`（含 `Resolved architecture: Qwen3_5MTP`、KV 802,623、3.06×）。
