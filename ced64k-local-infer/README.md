# CED64K local inference demo

CED（Encoder–Decoder 64K）1.179B 模型的最小本地推理/网页演示：一个自包含的模型定义、命令行/网页服务与续写测试记录。

> **这是 base 模型，不是指令微调模型**。网页只是“对话外壳”，模型不保证遵循指令，输出可能像文档续写。
> **权重与 tokenizer 不随本仓库分发**；本目录只包含推理代码、启动脚本与截图。
> 本目录来自一个早期本地原型：上下文上限 1024 token、无 KV cache、逐 token 全量重算；它不是 64K 长上下文的高效推理实现。

## 文件

```text
ced64k-local-infer/
├── ced_train.py        # CEDConfig / CEDModel / encode-decode 前向（torch, numpy）
├── chat_server.py      # 单卡本地网页服务：/api/chat、/api/health
├── start_chat.ps1      # Windows 启动（可用 CED_PYTHON 指定 Python）
├── stop_chat.ps1
├── ui.png              # 页面截图
├── requirements.txt
└── models/ced64k/      # 需自行放入（.gitignore 忽略大文件）
    ├── ckpt_long64k_600m_step2000.pt
    └── tokenizer_192k.json
```

## 快速开始

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

mkdir -p models/ced64k
# 放入 ckpt_long64k_600m_step2000.pt 与 tokenizer_192k.json
python chat_server.py            # 打开 http://127.0.0.1:7860
```

Windows：`$env:CED_PYTHON="C:\path\to\python.exe"; .\start_chat.ps1`。

环境变量：`CED_MODEL`、`CED_TOKENIZER` 可覆盖默认模型/tokenizer 路径；默认监听 `127.0.0.1:7860`（本原型不支持改 host/port，默认只供本机使用）。

接口：

```http
POST /api/chat
{"messages":[{"role":"user","content":"你好"}]}
```

## 已知限制（来自原型的 README）

- 单卡 RTX 4060 Laptop 8GB；模型 1.179B，bf16；本地上下文上限 1024 token。
- 无 KV cache，每 token 全量重算，约 10–15 tok/s；64K 上下文本地跑不动，需更大显存/量化/KV cache。
- CED64K 是 base 模型；要真正聊天需要 SFT/LoRA 或接入 instruct 模型。
- 这一版只作为编码器—解码器结构与本地推理的可复现入口；面向生产的 64K/长上下文推理优化未纳入。

## 依赖与许可

`torch>=2.2`、`tokenizers>=0.15`、`numpy>=1.24`。本包原创代码与文档按根目录 `LICENSE` 的 **GNU GPLv3（GPL-3.0-only）** 授权；权重如另行获取，请以其原始发布条款为准。
