# Qwen3.8-27B **官方 FP8** 单卡部署与对比测试（vs BF16）

> 日期：2026-10-25　|　模型：`Qwen/Qwen3.8-27B-FP8`（官方仓库，HF 镜像 hf-mirror 下载）
> 路径：`/models/Qwen3.8-27B-FP8`（66 个 layer-wise safetensors，磁盘 **30.87 GB**）
> 量化配置：`quant_method=fp8, fmt=e4m3, activation_scheme=dynamic`，**视觉塔保持 BF16**（modules_to_not_convert 明确排除 visual.blocks.*）
> 结论：**FP8 全面优于 BF16**——权重显存 51.0→**28.4 GiB**，加载 34.3→**10.4 s**，KV 容量 518k→**881k tokens**（256K 并发 1.98×→**3.36×**），decode 21–27→**33–47 tok/s**，多模态延迟 9.9→**5.7 s**；256K 单请求 prefill 约 **4.0k tok/s**（TTFT 65 s）；**2×256K 并发实测可行**；258K needle 与多模态理解均正确。

## 1. 部署

| 项 | 值 |
|---|---|
| 服务 | vLLM 0.32.0，`http://127.0.0.1:8000/v1`，模型名 **`qwen3.8-27b-fp8`** |
| 显卡 | GPU1 单卡（96 GB），运行显存 **88.9 GB**（`--gpu-memory-utilization 0.90`） |
| 基础环境 | 复用 `.venv`（torch 2.13.0+cu130、FlashAttention v2） |
| 关键参数 | `--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 2 --limit-mm-per-prompt '{"image":1,"video":0}' --port 8000` |
| 量化识别 | 日志 `quantization=fp8`，inductor `custom_ops=['+quant_fp8', ...]`，`fuse_norm_quant/fuse_act_quant=True` |
| 权重加载 | **28.42 GiB / 10.4 s**（BF16 为 51.01 GiB / 34.3 s） |
| KV cache | **54.85 GiB → 880,988 tokens**；262,144 上下文并发 **3.36×**（BF16：32.3 GiB / 518,137 / 1.98×） |
| 启动到可用 | ≈4 分钟（含 compile / CUDA graph） |

启动脚本：`./start_serve_fp8.sh`（与 BF16 版并存，切换时先 `stop_serve.sh`）。

> 下载注意：`huggingface.co` 不可直连，服务器已设 `HF_ENDPOINT=https://hf-mirror.com`；66 个分片 81 个文件约 29 GB，5 分钟完成。完整性校验：index 66 分片 = 实际 66，缺失 0，1606 个张量。

## 2. 吞吐对比（单请求、串行、max_tokens=64、temperature=0）

| 上下文 | BF16 TTFT | BF16 prefill | BF16 decode | **FP8 TTFT** | **FP8 prefill** | **FP8 decode** |
|---|---:|---:|---:|---:|---:|---:|
| 64K（65,524 tok） | 18.13 s | 3,614 tok/s | 25.48 tok/s | **12.89 s** | **5,084 tok/s** | **43.42 tok/s** |
| 128K（131,048 tok） | 26.15 s | 5,011 tok/s | 23.75 tok/s | **20.82 s** | **6,294 tok/s** | **38.96 tok/s** |
| 256K（262,096 tok） | 76.17 / 119.82 s（两次） | 3,441 / 2,187 tok/s | 21.34 tok/s | **65.38 s** | **4,009 tok/s** | **33.41 tok/s** |
| 258K needle 请求 | 117.37 s | 2,198 tok/s | 27.52 tok/s | **96.47 s** | **2,675 tok/s** | **47.35 tok/s** |

- **decode 提升最确定：33–47 vs 21–27 tok/s（≈1.6–1.8×）**，与权重读取量从 55.6 GB 降到 ~28 GB、带宽利用率提升一致。
- prefill 提升约 **1.15–1.45×**（64K 最明显），256K 两次 BF16 本身有 76→120 s 的功耗墙波动，取区间比较更合理。
- 所有关键节点（64K/128K/256K/258K needle）均验证：**258K needle 正确回答 `CROW-MARKER-2026`**。

## 3. 多模态（FP8，视觉塔 BF16）

| 图片 | 用量 | BF16 延迟 | **FP8 延迟** | 结果 |
|---|---|---:|---:|---|
| 技术总览页截图（338 KB） | 1,581 prompt + 256 输出 | 9.88 s | **5.71 s** | 正确识别标题、3,934 文件/186 MB、六模块与 KPI |
| 图表页截图（253 KB） | 1,583 prompt + 256 输出 | 9.97 s | **5.66 s** | 正确识别 4 组对比（MiTA/MoE/TLM/算子级），复述结论 |
| 短文本 chat | 19 prompt + 40 输出 | 1.51 s | 5.7 s 档同量级 | 正常 |

> FP8 的视觉塔未量化（官方 modules_to_not_convert），图像理解质量与 BF16 一致；延迟降低主要来自语言主干。

## 4. 并发能力（FP8 的核心增量）

- KV 容量 881k tokens ⇒ 理论上 3 个 256K 请求可同时驻留；本次以 `--max-num-seqs 2` 实测 **2×256K 冷启动并发**：
  - 两个不同的 256K 中文提示词（无 prefix cache 命中），wall **191.3 s**，512,000 prompt tokens；
  - 先调度请求 TTFT **96.7 s**，后调度请求 TTFT **190.9 s**；
  - 聚合 prefill **2,676 tok/s**（单请求 256K 为 4,009 tok/s）。
- 对照：**2×200K 冷启动** wall 128.7 s（400,000 tok，聚合 3,108 tok/s），单请求 200K 冷启动 TTFT 63.9 s（3,129 tok/s）。
- 结论：**prefill 是算力受限的，并发不会提高聚合吞吐**（只是把两个请求的延迟叠在一起）；FP8 真正的并发价值是 **容量**（256K 级请求可以同时驻留 2–3 个，适合长文档批量/多会话），以及 decode 阶段的交错重叠。

## 5. 与 BF16 的取舍

| 维度 | 胜者 | 说明 |
|---|---|---|
| 显存/加载 | **FP8** | 28.4 vs 51.0 GiB；10.4 vs 34.3 s；磁盘 30.9 vs 52 GB |
| 长上下文容量 | **FP8** | 881k vs 518k KV tokens；2×256K 并发可行（BF16 只能 1 个 256K） |
| decode 速度 | **FP8** | 33–47 vs 21–27 tok/s |
| prefill 速度 | **FP8（小幅）** | 64K 1.41×、128K 1.26×、256K ≈1.16×（受功耗墙影响） |
| 多模态延迟 | **FP8** | 5.7 vs 9.9 s（视觉塔仍 BF16，质量一致） |
| 精度风险 | BF16 | FP8 可能有轻微质量损失；本次任务（needle/截图理解）未发现差异，未做基准集 A/B |

## 6. 限制与后续

1. 同一张卡不能同时跑 BF16 与 FP8；当前 GPU1 运行 FP8，GPU0 被其他任务占用。
2. `max-num-seqs=2`；若想 3×256K 并发可调到 3（KV 理论允许 3.36×），但需重新压测。
3. 未启用 MTP 投机解码；decode 仍有提升空间。
4. 未做精度基准对比（MMLU/长文本等）——如需上线决策建议补一次小样本 A/B。
5. FP8 权重下载自官方 `Qwen/Qwen3.8-27B-FP8`，非社区量化，可放心使用。

## 7. 运维

```bash
bash ./stop_serve.sh          # 停任意 vllm 服务
bash ./start_serve_fp8.sh     # 启动 FP8（GPU1:8000）
curl -s http://127.0.0.1:8000/v1/models       # 健康检查

cd .
MODEL_NAME=qwen3.8-27b-fp8 python bench.py completion long_256k.txt 64
MODEL_NAME=qwen3.8-27b-fp8 python mm_test.py ./overview.png "描述这张图"
```

日志：`./serve_fp8.log`；下载日志 `/models/dl_qwen38_fp8.log`。
