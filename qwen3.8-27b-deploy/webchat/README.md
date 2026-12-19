# Qwen3.8-27B webchat

一个不依赖前端构建工具的单文件聊天页面 + 极简 Python 反向代理：

- `chat.html`：单文件 UI，支持流式输出、思考内容展示、最多 4 张图片、GFM 表格/代码块、本地会话记录；
- `chat_server.py`：只使用 Python 标准库 + `requests`，静态页与 `/v1/*` 反向代理到本机 vLLM，避免浏览器跨域。

> **模型权重不包含在本仓库。** 本目录只是前端与代理；请先按上级 `README.md` 启动 vLLM。
> 页面与代理**没有鉴权**；默认只监听 `127.0.0.1`。如需跨主机访问，请放在带 TLS、登录和来源限制的反向代理之后。

## 启动

```bash
pip install -r ../requirements.txt
./start_webchat.sh
# 打开 http://127.0.0.1:9002/
```

等价的手动命令：

```bash
python chat_server.py --host 127.0.0.1 --port 9002 --upstream http://127.0.0.1:8000
```

可选环境变量：`PYTHON_BIN`、`WEBCHAT_HOST`、`WEBCHAT_PORT`、`VLLM_URL`、`LOG_DIR`。

## 已知边界

- 页面只在本机回环地址上监听；没有用户系统、配额、审计或内容审查。
- 会话只保存在浏览器 `localStorage`；没有服务端持久化。
- 图片功能需要所连接 vLLM 服务的多模态支持及 `--limit-mm-per-prompt` 配额。
- 原内部环境为 FP8 + MTP、256K 上下文的 Qwen3.8-27B、单卡 RTX PRO 6000 96GB；其他硬件需调整模型目录与显存参数。

界面截图见 `shots/`（来自脱敏后的测试环境）。
