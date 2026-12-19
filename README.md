# crowl-aimodles
这个项目主要是我进行的一些实验，"Crowl"这个名字是将"crow"和"owl"拼起来的，有一些实验结果，有的实验没做完，因为我时间比较零碎（还在上高二，7:40到校、21:25放学，所以时间不是很充裕，这只是个业余爱好），由于时间有限，实验是我设计的，但是很多代码是AI写的。很多实验都是一时兴起，不怎么规范，主要是做着玩，有的是借鉴和学习别人的项目的

---

# Crowl / pet_ai — 技术储备开源精选

> **English abstract**: A curated, self-contained subset of the pet_ai technical archive: a 3D latent world-model prototype, a 0.38B recursive-LM inference package with a local GUI, a local CED64K inference demo, a Qwen3.8-27B single-GPU deployment kit, and a sanitised historical WZB v1–v6 experiment archive. Model weights, training data, private logs and unfinished experiments are **not** included. Original code and documentation in this repository are licensed under **GNU GPLv3 (GPL-3.0-only)**; third-party components keep their own licenses. See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).

这个开源了一部分，剩余部分需要处理一下再发，模型权重我等在HF上建立仓库了再发，这些可能需要等挺久，因为现在时间有点少，刚考完月考还要考期末了

## 包含的 4 个项目与历史档案

| 目录 | 是什么 | 状态 / 你需要自备 | 详细说明 |
|---|---|---|---|
| [`crowl-wm/`](crowl-wm/README.md) | **Crowl-WM**：RSSM + 自定义 Three.js 3D 环境 + 动作条件 + 3D 体素潜空间的世界模型原型；含 v5 残差解码、训练/采集/模拟/验收代码 | 研究原型；干预保持通过，颜色漂移与后期稳定性未解；**权重 2.2GB 与数据未发布** | [README](crowl-wm/README.md) / [报告](crowl-wm/docs/research-report.md) |
| [`crowl-0.38b-infer/`](crowl-0.38b-infer/README.md) | **Crowl-0.38B（原 CF / CrowL-Fusion）** 基座 LM 的推理包：自包含模型定义、KV-cache 续写、PPL 评测、极简本地 GUI、196k 词表 | 可运行，需自备 `ckpt_cf_infer.pt`（约 1.45GB）；**不是对话模型**，也不是 1.8248B Crowl-2B | [README](crowl-0.38b-infer/README.md) |
| [`ced64k-local-infer/`](ced64k-local-infer/README.md) | **CED 1.179B** 编解码模型的最小本地推理/网页演示：`ced_train.py` + 本地 HTTP 服务 | 早期原型；1024-token 上下文、无 KV cache、约 10–15 tok/s；**权重与 tokenizer 未发布** | [README](ced64k-local-infer/README.md) |
| [`qwen3.8-27b-deploy/`](qwen3.8-27b-deploy/README.md) | **Qwen3.8-27B 单卡部署工具包**：BF16/官方 FP8 vLLM 启停脚本、性能/多模态基准、长上下文测试数据脚本、单文件对话网页 | **外部模型，不是自研**；权重与 vLLM 需自行获取；网页默认仅本机回环、无鉴权 | [README](qwen3.8-27b-deploy/README.md) / [网页](qwen3.8-27b-deploy/webchat/README.md) |

为什么是这四个：它们分别覆盖 **自研架构研究（世界模型）→ 自研基座推理（0.38B）→ 编解码本地推理（CED）→ 外部模型部署工程（Qwen）**，且都有相对完整的入口代码、README 与可核对的边界。完整取舍与未纳入清单见 [`SELECTION.md`](SELECTION.md)。

**附带文档**：[`Crowl技术储备全书_2026-12_v1.5_开源版.pdf`](Crowl技术储备全书_2026-12_v1.5_开源版.pdf)（237 页，v1.5 的开源脱敏版）。它保留研究方法、数据和结论，但把内部绝对路径改为占位符（`DATA/`、`HDD/`、`HOME/`、`USER_HOME/`）、回环地址写作 `localhost`、测试口令改为中性标记，并把 13.5 节的安全事件只保留治理教训；详见 [`PRIVACY_AUDIT.md`](PRIVACY_AUDIT.md)。**书稿源文件、图表构建目录、私有审校记录仍不公开。**

**历史档案**：[`wzb-v1-v6-history/`](wzb-v1-v6-history/README.md)（原始 643 个文件，约 6.39 MB；公开版含新增说明/上游许可共 646 个文件）。这是 WZB v1–v6 的早期研究快照：BriLLM/CTM 融合、v5.x 分段/无限上下文、CrowL-Nano v6.x 的设计、训练/模型代码、结果图、训练日志与历史运维脚本。公开副本已将私有 IP、主机名、账号、口令和内部路径替换为占位符，并保留上游 MiniMind-O 的 Apache-2.0 署名与许可；**不含模型权重、数据集或可连接原集群的凭据**。详见 [档案 README](wzb-v1-v6-history/README.md) 与 [PRIVACY_AUDIT](PRIVACY_AUDIT.md)。

## 快速验证（不需要下载大权重）

```bash
cd crowl-wm
python -m venv .venv && . .venv/bin/activate
pip install -r code/requirements.txt
python code/world_model/train.py --smoke
```

world-model 的完整采集/训练/模拟命令见 [crowl-wm/README.md](crowl-wm/README.md)。另外三个项目需要按各自 README 放入权重或安装 vLLM 后运行。

打包时的实际验证：2026-12-19 在当前开发环境运行 `python code/world_model/train.py --smoke`，2 步前向/反向通过、梯度有限（开发环境自带 PyTorch/CUDA；这不等于已复现训练结果）。所有公开 Python 文件已通过 `py_compile` 语法检查。

## 这个开源包里**没有**什么

- **不包含模型权重**：Crowl-WM checkpoints（约 2.2GB）、Crowl-0.38B 推理权重（约 1.45GB）、CED64K checkpoint（约 4.4GB）、Qwen3.8-27B 权重（几十 GB）均未随库发布。权重/第三方模型的权利和许可以各自来源为准。
- **不包含训练语料与数据分片**：32B / 54B / 6 级语料、CED 新 16B、旧 16B 等只存在于原实验环境，体积、来源许可与可分发性都不适合放进这里。
- **不包含 CED64K SFT 的失败实验账本与未完成分支**：那部分仍在迭代（39 个 SFT 实验没有 PASS，评分/复读问题未解），不适合作为“成熟开源项目”发布；详见 [`SELECTION.md`](SELECTION.md)。
- **不包含未脱敏的内部服务器日志、私有归档、原始工作记忆**：公开版只保留可公开发布的代码与脱敏技术报告；随 `wzb-v1-v6-history/` 收录的历史训练日志和脚本已做脱敏。
- **不包含书稿源文件与构建目录**：只随包提供上面的**脱敏版 PDF**；原始 DOCX、`_build` 构建机、审校记录与未脱敏版本不公开。

## 安全与正确使用

- `qwen3.8-27b-deploy/webchat` **没有账号系统**，公开版默认只监听 `127.0.0.1`。不要直接暴露到公网；放到 LAN/公网前请加 TLS、鉴权与来源限制。原内部实验曾使用无鉴权 LAN 服务，该部署方式不应照抄。
- 不要提交 API key、模型权重、私有 IP 或内部日志到公开仓库；发布前请检查私网 IP、主机登录、用户主目录与密钥模式。
- 这是研究代码，不是生产级产品：推理/训练/部署的性能、数值稳定性和任务能力请以各自 README 的“已知边界”为准。

## 许可、引用与来源

- **本仓库的原创代码与文档/报告**：**GNU General Public License v3.0 only（GPL-3.0-only）**，见 [`LICENSE`](LICENSE) 与 [`NOTICE.md`](NOTICE.md)。Copyright (C) 2026 weiziboweizibo。
- **第三方与上游**：PyTorch、HuggingFace tokenizers、NumPy、Three.js、vLLM、Qwen3.8-27B 等各自遵循上游许可，详见 [`NOTICE.md`](NOTICE.md) 与各项目 README。
- **隐私清理**：脱敏范围、检查项、PNG 元数据与词表检查见 [`PRIVACY_AUDIT.md`](PRIVACY_AUDIT.md)。
- **来源**：内部「技术储备」档案；每个包对应关系见 [`NOTICE.md`](NOTICE.md)。公开版已移除主机地址、个人路径和调试日志；原文中的数字与限制未改写。
- 发布日期：2026-12-19。文件哈希见 [`MANIFEST.sha256`](MANIFEST.sha256)（生成时不含自身）。

> 如果你想引用这套研究，请以本仓库的 README 与 `docs/research-report.md` 为准；内部书稿与公开仓库在版本和范围上不是同一个对象。书稿的公开引用以随包的开源脱敏 PDF 为准。
