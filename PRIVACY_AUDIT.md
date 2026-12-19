# 隐私与敏感信息检查记录（2026-12-19）

检查对象：`开源部分/` 下全部公开文件（含 README、源代码、文本报告、JSON 词表、HTML、PNG 截图与清单）。

> 说明：README 开头保留了 GitHub 原仓库 `weiziboweizibo/crowl-aimodles` 的原有 README 全文（用户要求原样放在开头）。其中作者的年级/作息自述属于既有公开内容，本次不删改；本仓库的隐私清理针对新增的技术包、截图、路径、主机信息与凭据。

## 附带的书稿 PDF（2026-12-19 17:52 重建）

`Crowl技术储备全书_2026-12_v1.5_开源版.pdf`（237 页）在加入公开包后又做了一轮逐页扫描与重建：

- **路径**：正文/表格/代码中的 111 处内部绝对路径（数据根、外挂盘根、服务账户主目录与本机用户目录）改为 `DATA/`、`HDD/`、`DISK/`、`HOME/`、`USER_HOME/` 等占位符；公开版在阅读指南中说明占位符含义，未在正文保留原根路径。
- **地址与测试口令**：`127.0.0.1` → `localhost`，`0.0.0.0` → “所有网卡”；Qwen 长上下文测试使用的合成测试口令改为中性的 `CROW-MARKER-2026` / “needle marker”。
- **13.5 节主机安全事件**：保留治理教训、处置和“未完全闭环”的结论，但省略具体主机/账号/端口/攻击时间线/取证文件/系统命令细节；附录 A、E、F 与 `S13-6` 的对应描述同步改为概括表述。
- **图内文字**：重新生成包含绝对路径的图 3-1（`DATA/cf_mix32b`）、图 13-1（`DATA 已用`）与原档图 7-2（`DATA/...`、`HDD/...`）并重新做蓝色调；图 7-2 原内部路径已不在图中。其余图逐图核对无个人路径/凭据。
- **PDF 层检查**：237 页，除封面外无低文本页；PDF 无附件、无嵌入文件；基本信息只有 Word 的 Producer/Creator 与日期，XMP `dc_creator` 为空且无作者/用户名；嵌入图片的元数据无非必要作者信息。
- **复扫结果**：正文中内部路径、非回环 IPv4、旧测试口令、认证配置细节、攻击工具名与系统命令名等旧串均 0 命中；仍保留 `DATA/`、`HDD/`、`HOME/`、`USER_HOME/`、`localhost`、`CROW-MARKER-2026` 以及 `pet_ai`、`WZB v1–v6` 等项目/谱系名（公开的项目标识，不是账号）。

书稿的原始 DOCX、源稿 `_build` 与未脱敏 PDF 不进入公开包；以上是脱敏版 PDF 的构建结果，未改变书中的数据、图表计数与结论。

## 新增的 WZB v1–v6 历史档案（2026-12-19）

按用户要求，`技术储备/11_历史实验_WZB_v1-v6/` 的 643 个文件在做隐私清理后，作为 `wzb-v1-v6-history/` 纳入公开仓库；新增档案说明、上游通知与 MiniMind-O 的 Apache-2.0 许可副本后共 646 个文件。

- **已清除/替换**：原始文本（633 个 `.py/.md/.sh/.txt/.log/.json`）中反复出现的私有/内网主机地址、设备主机名、个人用户名（含 Windows/Linux 主目录里的用户名）、密码字面量、登录形式、主目录、内部数据/外挂盘/挂载/存储根与诊断脚本里的默认账号；统一替换为 `REDACTED_*` 或 `*_ROOT` 占位符。
- **文件名**：唯一一个把私有 IP 写进文件名的脚本改名为 `check_legacy_server.py`。
- **特殊文件**：10 张 JPG/PNG 逐张查看（9 张训练/结构图 + 1 张 io 流程图），未见个人信息/凭据/路径；元数据只有 JFIF 或空信息。没有压缩包、权重、语料或私有密钥文件。
- **文档**：新增 `wzb-v1-v6-history/README.md`、`UPSTREAM_NOTICES.md`，在 `_MANIFEST.md` 加脱敏与归档口径说明；`结果与日志/LICENSE` 为上游 MiniMind-O 原有的 Apache-2.0 文本。
- **复扫**：只读扫描全部文本，私有 IPv4（含转义/分段写法）、个人用户名、密码字面量、`/data`、`/mnt`、`/root`、`/home/<user>`、`C:/Users/<real>` 与旧主机名均 0 命中；仅保留回环 `127.0.0.1`、通配 `0.0.0.0` 与公共 DNS 服务地址（`8.8.8.8`、`223.5.5.5`、`114.114.114.114`）。上游公开署名 `jingyaogong` 与项目链接保留，**不是**本实验记录里的私有账号。
- **语法**：575 个 `.py` 中，脱敏前后均有且仅有同样的 8 个历史快照语法失败（`diagnose_size_drop.py` 等一次性下载/补丁脚本）；没有引入新的语法失败。语法通过不等于可运行。
- **保留**：`WZB v1–v6`、`Crowl`、`pet_ai` 等公开项目/谱系名；脚本中的 `REDACTED_*` 与 `*_ROOT` 是占位符，不能连接真实服务。

## 已做检查

1. **路径**：逐文件搜索 Windows 用户目录、盘符绝对路径、Linux 主目录与内部数据根等；公开版源码改为相对路径/环境变量，报告中的私有路径已替换。
2. **主机/网络**：扫描 IPv4 样式（含 10/8、172.16/12、192.168/16 私网与公网段）、`localhost`/URL、SSH 登录格式（`root@`、`user@host`）；导出前移除原主机地址。
3. **身份信息**：搜索用户名/账号、邮箱样式、电话号码样式、本机盘符路径；公开包中无真实用户名、邮箱或电话号码。
4. **凭据**：搜索 `password/passwd/passcode/secret/api_key/apikey/sk-`、`Authorization`、`Bearer`、私钥 `BEGIN ... PRIVATE KEY`、`.env`/`id_rsa` 等；未发现真实凭据。原 Qwen 测试里的合成 passcode 字样是测试 needle，已改为中性的 `CROW-MARKER-2026` / `needle marker`。
5. **特殊文件**：
   - PNG：逐张查看全部 6 张界面截图（CED 1 张、Qwen webchat 5 张），未见用户头像/名字、路径、主机地址、真实凭据；并用 Pillow 清除全部 ancillary metadata 后重新编码，检查 `Image.info` 与 EXIF 均为空。
   - JSON 词表：`crowl-0.38b-infer/tokenizer_192k.json` 做全文字符串扫描；无 IP、用户名、本机路径、邮箱或私钥。词表里的 `"password"`、`"secret"` 是 BPE 的普通英文词典项，不是凭据，删除会破坏与模型的兼容性，故保留。
   - HTML/JS：检查内嵌脚本/数据；无私有主机、个人路径、凭据或真实用户内容。
   - 没有分发权重、语料、checkpoint、压缩包或二进制模型；`MANIFEST.sha256` 为逐文件哈希。
6. **可公开的项目标识**：保留 `Crowl`、`Crowl-WM`、`Crowl-0.38B`、`CED64K` 与 `pet_ai` 等作为项目/研究名；这是署名与溯源需要，不是个人账号。

## 刻意保留的非隐私内容

- `127.0.0.1` / `localhost` / `0.0.0.0`：本地回环或安全警告所需，不是某一台机器的私有 IP；公开脚本默认绑定回环。
- `CROW-MARKER-2026`：Qwen 长上下文 needle 测试的合成标记，不是密码。
- 通用安全词（如 `Authorization` 请求头透传、`password` 词表项）与技术词。
- 第三方库名/模型名（PyTorch、Three.js、vLLM、Qwen3.8-27B 等）与公开的许可证说明。

## 复查方法

在仓库根目录运行（需要 Python；临时把 `__pycache__` 写入系统临时目录）：

```python
from pathlib import Path
import re
rx = re.compile(r"(?:\\d{1,3}\\.){3}\\d{1,3}|user_name|/home/|/root/|/mnt/|user@|passcode|api[_-]?key|sk-[A-Za-z0-9]{10,}", re.I)
for p in Path('.').rglob('*'):
    if p.is_file() and p.suffix.lower() in {'.md', '.py', '.sh', '.ps1', '.bat', '.js', '.html', '.json', '.txt'}:
        for i, line in enumerate(p.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if rx.search(line):
                print(p, i, line[:160])
```

预期只有本文档中的示例模式（若把示例写进代码）；其余命中请人工复核。图像可重新用 Pillow 查看 `im.info`/`getexif()`，应为空。

> 本记录是一次公开前的定向清理，不等于对所有依赖、第三方模型或未来新增文件的持续安全审计。以后添加文件/截图前请重复上述检查。
