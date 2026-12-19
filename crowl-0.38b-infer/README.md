# Crowl-0.38B（CF / CrowL-Fusion）主干模型 · 推理包

一个 **0.38B 参数**的循环 Transformer 语言模型，在 cosmopedia 合成教科书语料
（英文 cosmopedia_v2 + 中文 chinese_cosmopedia）上预训练了 **1.57B tokens**。

> **公开版说明**
> - 本目录含推理代码、GUI、词表与说明；**不包含模型权重 `ckpt_cf_infer.pt`（约 1.45GB）**。把权重放到本目录后即可运行（见下）。
> - 这是 **0.38B 的基座续写模型**，不是 1.8248B 的 Crowl-2B，也不是对话模型。命名沿革：原内部称 CF / CrowL-Fusion，公开版按书稿的展示名写作 Crowl-0.38B；代码中仍保留 `CF` 标识。
> - 训练数据、checkpoint 的原始记录与权重许可见根目录 `NOTICE.md`；本包原创代码与文档按根目录 `LICENSE` 的 **GNU GPLv3（GPL-3.0-only）** 授权；第三方依赖见 `THIRD_PARTY_NOTICES.md`。

> ⚠️ 这是**基座模型（base LM）**，能力是**文本续写**，不是对话模型，
> 也没有 chat template。直接问它问题不会得到问答式回答，只会续写。

---

## 1. 环境要求

| 项 | 要求 |
|---|---|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.2（需支持 `scaled_dot_product_attention`） |
| tokenizers | ≥ 0.15（HuggingFace tokenizers，仅做编解码） |
| 显存 | ≥ 2.5GB（模型权重 1.45GB + KV 缓存）；CPU 也可跑，只是慢 |
| 内存 | ≥ 4GB（实测进程峰值约 3GB） |
| 磁盘 | 约 1.5GB（ckpt 主体） |

```bash
pip install -r requirements.txt
```

不需要 `bitsandbytes`、`numpy`、`transformers` —— 只有 `torch` + `tokenizers` 两个依赖。

---

## 2. 目录内容

```
infer_package/
├── 一键启动GUI.bat        # Windows 双击启动（推荐）
├── start_gui.sh          # Linux / macOS 启动
├── gui_server.py         # 本地 GUI 服务（标准库 http.server，零额外依赖）
├── gui/index.html        # GUI 页面
├── cf_model.py           # 模型定义（自包含，仅依赖 torch）
├── generate.py           # 命令行推理入口（续写 / 算 ppl）
├── requirements.txt
├── ckpt_cf_infer.pt      # 权重（1.45GB，已剥离优化器状态）
└── tokenizer_192k.json   # 词表（196386，ByteLevel BPE，9MB）
```

---

## 3. 一键启动图形界面（推荐）

不用敲命令，直接双击：

| 系统 | 怎么启动 |
|---|---|
| Windows | 双击 `一键启动GUI.bat` |
| Linux / macOS | 终端执行 `./start_gui.sh`（首次需 `chmod +x start_gui.sh`） |

启动脚本会自动检查 Python、检查并在缺失时安装 torch + tokenizers、加载模型、打开浏览器。
模型加载约 5 秒，就绪后控制台会打印 `服务已就绪：http://127.0.0.1:7861/`。

界面有两个标签页：

- **文本续写**：填提示词，设置最大新 token / 温度 / topk / 随机种子，点「开始生成」，
  文字会实时逐字出现；「停止」可中途叫停，「清空」清掉结果区。
  右下状态栏实时显示 已生成 token 数 / 用时 / 速度（tok/s）/ 字符数。
- **PPL 评测**：粘贴文本或上传 `.txt` 文件，设置分段长度 seq，点「开始评测」，
  返回 Loss / PPL / token 数 / 实际分段长度 / 耗时。
  文本不够长时会自动缩短分段长度；少于 65 个 token 会直接提示「文本过短」。

快捷键 `Ctrl + Enter`（macOS 为 `Cmd + Enter`）等同于当前标签页的主按钮。

命令行参数（一般用不到）：

```bash
python gui_server.py --port 8080     # 换端口（默认 7861，被占用时自动往后找）
python gui_server.py --device cpu    # 强制 CPU 推理
python gui_server.py --no-browser    # 不自动打开浏览器
```

日志在 `logs/gui.log`（超过 5MB 自动滚动，保留 3 份备份）：
启动、模型加载、每次续写、每次评测、每个请求、每次报错都有记录。
控制台输出是「尽力而为」的：如果 stdout 被接到一个没人读取的管道上，
控制台会少打印一些行，但**不影响服务运行**，完整记录始终在 `logs/gui.log` 里。

---

## 4. 命令行用法

```bash
# 文本续写（默认 temp=0.9 topk=50，流式输出）
python generate.py --prompt "In this chapter" --max-new 120

# 中文续写
python generate.py --prompt "人工" --max-new 100

# 多个提示
python generate.py --prompt "The history of" "光" --max-new 80

# 在任意文本上算 loss / ppl
python generate.py --ppl-file mytext.txt

# 强制 CPU
python generate.py --prompt "Once upon" --device cpu
```

常用参数：`--temp`（温度）、`--topk`、`--seed`（固定随机种子）、`--max-new`（续写长度）。

---

## 5. 模型规格

从 ckpt 内 `cfg` 自动重建，无需手工配置：

| 项 | 值 |
|---|---|
| 词表 | 196386 |
| 参数量 | 380.2M（emb 100.55M + 输入 10.23M + 中枢 257.78M + 输出 10.23M + 投影 1.44M） |
| 隐藏宽度 | 输入/输出网络 4n=512，中枢网络 11n=1408 |
| 等效深度 | 46 层 |
| 最大上下文 | 32768 |
| 注意力 | 混合：prelude/coda 及中枢 loop 索引 {0,4} 走 full；其余走 window=4096 滑窗 |
| 位置编码 | RoPE（theta=10000） |
| 词嵌入 | 与 lm_head 共享（tied） |
| 精度 | bf16（CUDA 自动开启 autocast） |
| ckpt 元信息 | step=11600，tokens_done=1,572,864,000 |

结构：

```
tokens → Embedding(512)
  → 输入网络  [pre 1] → (loop 1层 × 4轮) → [coda 1]
  → 上投影 512 → 1408
  → 中枢网络  [pre 1] → (loop 8层 × 4轮) → [coda 1]
  → 下投影 1408 → 512
  → 输出网络  [pre 1] → (loop 1层 × 4轮) → [coda 1]
  → RMSNorm → lm_head(tied)
```

---

## 6. 参考指标

在训练语料上的实测（seq=1024）：

| 数据 | loss | ppl |
|---|---|---|
| 中文 cosmopedia（域内） | 1.85 | 6.4 |
| 英文 cosmopedia（域内） | 2.53 | 12.5 |
| 中文技术文档（域外） | 3.91 | 50.1 |
| Python 源码（域外） | 2.44 | 11.5 |

随机初始化基线为 ln(196386)=12.19，可作为「完全没学会」的参照。

---

## 8. 显存与内存占用

推理全程使用 **KV 缓存**：提示词只做一次 prefill，之后每生成一个 token 只算 1 个位置，
且每步的张量形状完全固定。这带来两个好处——生成速度不随长度衰减，显存池也不再膨胀。

实测（RTX 4060 Laptop 8GB，CUDA + bf16，提示词 3 token / 生成 600 token）：

| 指标 | 数值 |
|---|---|
| 模型权重 | 1.45GB |
| 加载后显存池 `reserved` | 1.55GB |
| 生成期间峰值 `reserved` | 2.6GB |
| 峰值进程内存 | ~2.9GB |
| 生成速度 | ~17 tok/s（第 1 到第 600 个 token 全程恒定） |
| 生成结束后 | 显存池释放回 1.55GB |

**为什么要专门讲这个**：不做缓存时，每生成 1 个 token 都要把整段上下文重算一遍，
每一步的张量形状都不同（T 每步 +1）。PyTorch 的 CUDA 缓存分配器按「形状」缓存空闲块，
用不上的尺寸一律囤着不还，于是显存池一路膨胀——实测生成 600 token 就从 2.5GB 涨到
17GB `reserved`，而真正存活的张量始终只有 1.7GB。Windows 的 WDDM 又会把显存超配的
部分落到内存条上，所以任务管理器里能看到 **30GB+ 的内存占用**（0.38B 的模型显然不该吃这么多）。
现在每次生成结束都会调用 `torch.cuda.empty_cache()` 把空闲块还给驱动。

顺带一提，滑窗遮罩在「序列长度 ≤ 窗口 4096」时与因果遮罩完全等价，
所以短 prefill 和逐 token 解码都直接传 `is_causal=True`（不传掩码），
全程走 flash 内核，不会物化 `[T, T]` 的分数矩阵。

注意：KV 缓存容量 = 提示词长度 + 生成长度。两者之和超过上下文上限（32768）时，
会自动截断提示词、只保留最近的一段。

---

## 9. 使用提示

- **不要期望对话能力**：它只会延续输入文风（教科书/科普文体）。想做成对话模型需要额外做 SFT。
- **英文弱于中文**：英文 loss 2.53 vs 中文 1.85，因为训练时英文占比仅 0.3377 且英文数据量更少。
- **模型欠训练**：380M 参数只见过 1.57B tokens（约 4.1 tokens/参数），
  远低于 Chinchilla 建议的 ~20，继续训练 loss 还有明显下降空间。
- **语料是合成数据**（Mixtral 蒸馏生成的 cosmopedia）。若用本模型生成数据再迭代训练，
  需警惕「模型坍缩」风险。

---

## 10. 自检

```bash
python generate.py --prompt "In this chapter" --max-new 40
```

正常应输出通顺的英文教科书式文本，并在开头打印
`[model] params=380.2M equiv_depth=46 ...`。
