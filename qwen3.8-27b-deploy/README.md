# Qwen3.8-27B single-GPU deployment kit

> 一个“把外部 Qwen3.8-27B 权重单卡跑起来”的部署工具包：vLLM 启动脚本、长上下文/多模态基准、单文件网页对话与安全说明。
> **不是自研模型**，也不包含 Qwen 权重。模型权重与 vLLM 需从官方渠道获取，并遵守其各自许可。

## 内容

| 路径 | 作用 |
|---|---|
| `start_serve.sh` / `start_serve_fp8.sh` / `stop_serve.sh` | BF16 或官方 FP8（MTP）单卡 vLLM 启停脚本，路径由环境变量控制 |
| `webchat/` | 对话网页 + `/v1/*` 反向代理；默认只监听 `127.0.0.1` |
| `bench.py` | 单流/连续批处理等性能基准 |
| `mm_test.py` | 图片输入冒烟测试 |
| `prep.py` | 生成长上下文（64K/128K/256K）与 needle 测试文本，默认模型目录 `/models/Qwen3.8-27B` |
| `REPORT.md` / `REPORT_FP8.md` / `REPORT_ACCEL.md` | 2026-10-25 的原始部署、FP8 与加速实测记录（已脱敏） |
| `webchat/shots/` | 对话、图片、表格与多图测试截图 |

## 快速开始

```bash
# 1) 准备 Python 环境；vLLM 需按自己的 CUDA/PyTorch 版本安装
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2) 把权重放到 /models/Qwen3.8-27B（或设置 MODEL_DIR）
export MODEL_DIR=/models/Qwen3.8-27B
export VLLM_BIN=vllm                 # venv 中 vllm 可执行文件
export CUDA_VISIBLE_DEVICES=0        # 原实验用 GPU1；按机器调整

# 3) 启动 vLLM，再启动网页代理
./start_serve.sh
./webchat/start_webchat.sh
# 打开 http://127.0.0.1:9002/
```

常用环境变量：`MODEL_DIR`、`VLLM_BIN`、`VLLM_HOST`（默认 127.0.0.1）、`VLLM_PORT`（默认 8000）、`LOG_DIR`、`WEBCHAT_HOST`（默认 127.0.0.1）、`WEBCHAT_PORT`（默认 9002）、`VLLM_URL`、`PYTHON_BIN`。vLLM 也默认只绑定回环地址；要跨机访问请显式设置并用防火墙/鉴权保护。

## 关键口径与边界

- 原实验环境：2× RTX PRO 6000 Blackwell Max-Q 96GB/卡、驱动 580.159.04、CUDA 13、vLLM 0.32.0；实际只占用一张卡。详见 `REPORT*.md`。
- BF16 实测：256K 只能驻留 1 个请求；FP8 把 KV 容量从 518,137 提到 880,988 token，支持 2×256K，且 MTP 在短上下文有效、64K 无收益。**数字以报告中的原始测试条件为准**，不同 vLLM/硬件复现可能有差异。
- 原内部部署为无鉴权 LAN 服务；公开版默认只绑定 `127.0.0.1`，不提供账号、限流或 TLS。要对外开放请自行增加反向代理、认证与来源限制。
- 原发布只包含部署脚本、报告与网页；**不含 Qwen 权重**。外部模型不能当作自研成果；使用前请核对官方许可与模型版本。
- 报告中的 `/models/...`、`.venv` 为本发布替换后的可移植路径；原始路径/主机地址已脱敏。

## 依赖与许可

Python：见 `requirements.txt`。vLLM、Qwen3.8-27B 权重、PyTorch 等各自遵循上游许可（见根目录 `THIRD_PARTY_NOTICES.md`）。本清单中的原创脚本/文档按根目录 `LICENSE` 的 **GNU GPLv3（GPL-3.0-only）** 授权。
