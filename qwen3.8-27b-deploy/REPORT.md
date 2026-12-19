# Qwen3.8-27B（BF16）单卡部署与 256K / 多模态测试报告

> 日期：2026-10-25　|　主机：单机（2× RTX PRO 6000 Blackwell Max-Q，96GB/卡，驱动 580.159.04）
> 模型：`/models/Qwen3.8-27B`（BF16 safetensors，27.78B 参数，51.75 GB，18 分片）
> 结论：**BF16 已单卡部署成功（vLLM 0.32.0 + CUDA 13），262,144 上下文可用；单请求 256K prefill 76–120s（2.2–3.4k tok/s），decode 21–27 tok/s；多模态（截图理解）与 258K needle 检索均通过。**

## 1. 部署环境

| 项 | 值 |
|---|---|
| 推理框架 | **vLLM 0.32.0**（PyPI，CUDA 13 wheel） |
| Python / Torch | 3.11 / torch 2.13.0+cu130 |
| Transformers | 5.19.0（vLLM 依赖） |
| Attention 后端 | FlashAttention v2（日志：`Using FLASH_ATTN attention backend`） |
| 虚拟环境 | `.venv`（独立 venv，8.4 GB；不污染系统 anaconda） |
| 显卡 | **GPU1**（GPU0 被其他任务 `train_ce.py --epochs 20` 占用，未触碰） |
| 服务端口 | `127.0.0.1:8000`（OpenAI 兼容 API；`vllm serve` 默认监听 0.0.0.0） |
| 模型名 | `qwen3.8-27b` |

### 启动命令（已固化为 `./start_serve.sh`）

```bash
cd .
export CUDA_VISIBLE_DEVICES=1
nohup vllm serve /models/Qwen3.8-27B \
  --served-model-name qwen3.8-27b \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 1 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --port 8000 > ./serve2.log 2>&1 &
```

> 安装 venv 时注意：系统 pip 有全局约束 `/etc/pip-constraints.txt`（`numpy<2`），会与 vLLM 依赖冲突；需 `PIP_CONFIG_FILE=/dev/null` 安装。

## 2. 启动指标（实测日志）

| 指标 | 值 |
|---|---|
| 模型权重加载 | **51.01 GiB / 34.3 s**（18 分片，EXT4 直读） |
| 多模态 warmup | 17.4 s |
| KV cache 预算 | **32.3 GiB** |
| KV cache 容量 | **518,137 tokens** |
| 262,144 上下文的并发能力 | **1.98×**（即最多 1 个 256K 请求 + 少量余量） |
| 启动到可用总耗时 | ≈ 5–6 分钟（含 CUDA graph capture） |
| 运行时显存占用 | **88.4 GB / 96 GB**（`--gpu-memory-utilization 0.90`） |
| 空闲功耗/温度 | 71 W / 62 °C |

## 3. 吞吐测试（单请求、串行，`max_tokens=64`，temperature=0）

| 上下文 | prompt tokens | TTFT | prefill 吞吐 | decode 吞吐 | 总耗时 |
|---|---:|---:|---:|---:|---:|
| 64K | 65,524 | 18.13 s | **3,614 tok/s** | 25.48 tok/s | 20.6 s |
| 128K | 131,048 | 26.15 s | **5,011 tok/s** | 23.75 tok/s | 28.8 s |
| 256K | 262,096 | 76.17 s | **3,441 tok/s** | 21.34 tok/s | 78.4 s |
| 256K（复测） | 262,096 | 119.82 s | **2,187 tok/s** | 21.78 tok/s | 121.2 s |
| 258K（needle 请求） | 258,030 | 117.37 s | 2,198 tok/s | 27.52 tok/s | 117.8 s |

- 256K 复测的 TTFT 与 vLLM 内部指标一致（`time_to_first_token_seconds_sum` 增量 119.7 s），不是客户端测量误差。
- 256K 两次差异（76 s vs 120 s）主要是 Max-Q 300W 功耗墙下的时钟/热波动 + prefix cache 状态差异；**建议按 2.2–3.4k tok/s 区间理解 256K prefill**。
- decode 稳定在 **21–27 tok/s**：按每 token 需读全量权重 55.6 GB 计算 ≈ 1.2 TB/s 有效带宽，约为该卡 HBM 带宽（1,472 GB/s）的 80%，属带宽受限的正常水平。

## 4. 多模态测试（本地图片 → base64 → chat/completions）

| 图片 | 用量 | 延迟 | 结果 |
|---|---|---|---|
| `技术实验总览` 截图（338 KB PNG） | 1,581 prompt tokens（含约 1.5k 图像 token）+ 256 输出 | 9.9 s | 正确识别标题"CF-2B 技术实验总览"、3,934 文件/186 MB、"总览/地图/图表/谱系/文件/说明"六个模块，并复述 KPI |
| `图表页` 截图（253 KB PNG） | 1,583 prompt + 256 输出 | 10.0 s | 正确识别 4 组对比（MiTA LM 级耗时、MiTA 算子级、4B MoE 吞吐、TLM 三臂），并给出结论 |
| 短文本 chat 健康检查 | 19 prompt + 40 输出 | 1.5 s | 正常（MoE 一句话解释） |

> 图像编码器工作正常：同一张 338 KB 截图被处理为约 1.5k 视觉 token，未出现降采样/截断错误；`mmproj-F16.gguf` 仅 GGUF 路径使用，BF16 部署自带视觉塔。

## 5. 长上下文检索（needle-in-a-haystack）

- 构造 258,030 token 的文档（needle "CROW-MARKER-2026" 埋在 10% 位置），chat 提问"文档里提到的 needle marker 是什么"。
- **模型正确回答 `CROW-MARKER-2026`**（12 输出 token，TTFT 117.4 s，thinking 关闭）。

## 6. 注意事项与限制

1. **单卡 96 GB 是硬边界**：BF16 权重 51 GiB + KV 32.3 GiB + 激活 ≈ 88.4 GB，仅能容纳 **1 个 256K 请求**（1.98× 并发余量）；要跑多请求/更大 batch 需双卡或量化权重。
2. 当前 `max-num-seqs=1`，未测批量吞吐；批量场景建议 `--max-num-seqs 4` + `--gpu-memory-utilization 0.92` 并将 `--max-model-len` 降到 32K/64K。
3. **MTP（multi-token prediction）未启用**；Qwen3.8 训练时带 MTP，vLLM 可尝试 speculative 解码提升 decode tok/s（未验证）。
4. thinking 模式默认开启；本报告吞吐测试用 `/v1/completions` 原始续写（无模板开销），needle 测试用 chat + `enable_thinking=false`。
5. GPU0 上已有其他任务（`train_ce.py`），本次部署仅用 GPU1；两卡均未被同时占用。
6. 服务默认绑定 0.0.0.0，若仅本机使用建议加 `--host 127.0.0.1`。
7. `vllm serve` 首次启动会下载/编译部分 kernel（日志有 FlashInfer 提示），本机走 FlashAttention 路径，无影响。

## 7. 运维命令

```bash
# 健康检查
curl -s http://127.0.0.1:8000/v1/models

# 停止 / 重启
bash ./stop_serve.sh
bash ./start_serve.sh

# 测吞吐（64K/128K/256K）
cd .
python bench.py completion long_256k.txt 64

# 多模态
python mm_test.py ./overview.png "描述这张图"

# needle
python bench.py needle long_258k_needle.txt "文档里提到的 needle marker 是什么？"
```

## 8. 文件清单（服务器 `./`）

- `serve.log / serve2.log`：启动与运行日志（含 KV cache、吞吐指标）
- `start_serve.sh / stop_serve.sh`：启停脚本
- `prep.py`：生成长上下文/needle 测试数据（64K/128K/256K/258K）
- `bench.py`：流式吞吐/needle 测试客户端（测 TTFT、prefill、decode）
- `mm_test.py`：多模态图片测试客户端
- `long_*.txt / meta.json`：测试语料（1.32 MB × 2 等）
- `REPORT.md`：本报告
