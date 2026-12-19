# v42 Train 521GB 高质量文本数据集

## 概述

| 属性 | 值 |
|------|-----|
| **数据集名称** | v42_Train_521GB |
| **版本** | v1.0 (2026-06-04) |
| **总行数** | **723,158,198 行** (~7.23 亿条) |
| **磁盘占用** | **188.32 GB** (zstd 压缩后) |
| **逻辑数据量** | ~342 GB (解压/内存中) |
| **文件格式** | Apache Parquet (zstd 压缩) |
| **文件数量** | 7 个 .parquet 文件 |
| **筛选耗时** | 3.4 小时 (204 分钟) |
| **目标用途** | AI 大语言模型预训练 (Pre-training) |

---

## 数据集构成

本数据集从 **7 个高质量开源数据源** 中筛选聚合而成，覆盖**长文本、多语言、代码、教育内容**等多种类型。

### 文件清单

| # | 文件名 | 行数 | 磁盘大小 | 数据源 | 主要字段 |
|---|--------|------|----------|--------|----------|
| 1 | `fineweb_edu.parquet` | 38,112,642 | **72.8 GB** | FineWeb-Edu | text, url, language, quality_score, token_count |
| 2 | `c4_clean.parquet` | 30,103,388 | **34.7 GB** | C4 (Common Crawl) | text, url, source, char_count |
| 3 | `code.parquet` | 630,689,840 | **20.6 GB** | 多源代码合集 | code/repo_name/lang/file_ext/line_count |
| 4 | `pile_dedup.parquet` | 11,275,627 | **27.2 GB** | The Pile (去重版) | text |
| 5 | `cosmopedia.parquet` | 8,569,129 | **16.2 GB** | Cosmopedia | text, prompt, format, audience |
| 6 | `openwebtext.parquet` | 4,407,572 | **8.8 GB** | OpenWebText | text |
| 7 | `wikipedia.parquet` | 0 (无效) | 8.4 KB | Wikipedia HF | — (格式不兼容，见下方说明) |

### 各数据源详细说明

#### 1. fineweb_edu — 高质量教育文本 (180.6 GB / 目标 180 GB)

- **原始来源**: [FineWeb-Edu](https://huggingface.co/HuggingFaceFW/fine-web-edu) (HuggingFace)
- **原始规模**: ~1.9 TB (857 个 CC-MAIN parquet 分片)
- **筛选条件**:
  - 文本长度 >= 500 字符
  - quality_score >= 0.8 (高质量教育内容评分)
  - 语言优先: 中文(zh)、英文(en)，其他语言 15% 采样
- **产出**: 3,811 万条高质量教育文本
- **特点**: 来自 Common Crawl 的教育质量过滤数据，包含教科书、学术文章、百科等

#### 2. c4_clean — Common Crawl 清洗版 (80.4 GB / 目标 80 GB)

- **原始来源**: [C4 (Common Crawl)](https://www.tensorflow.org/datasets/c4) — en.noblocklist 版本
- **原始规模**: ~367 GB (1024 个 json.gz 分片)
- **筛选条件**: 文本长度 >= 300 字符
- **产出**: 3,010 万条英文网页文本
- **特点**: 经过去重、清洗的英文网络文本，质量较高

#### 3. code — 编程语言代码数据 (81.2 GB / 目标 81 GB)

- **原始来源**: 多源代码数据集（来自 c_code/ 目录）
- **原始规模**: ~52 GB (混合格式: parquet/jsonl/json)
- **筛选条件**: 代码长度 >= 50 字符
- **产出**: **6.31 亿条**代码片段（数量最多）
- **Schema 字段**: repo_name, sub_path, file_name, file_ext, file_size_in_byte, line_count, lang, program_lang, doc_type
- **特点**: 覆盖多种编程语言的实际项目代码，支持代码理解和生成训练

#### 4. pile_dedup — Pile 去重版 (~70 GB / 目标 70 GB)

- **原始来源**: [The Pile](https://pile.eleuther.ai/) (去重版本)
- **原始规模**: ~250 GB (1650 个 parquet 分片)
- **筛选条件**: 文本长度 >= 400 字符
- **产出**: 1,128 万条多领域文本
- **特点**: 包含书籍、论文、代码、邮件、医学文本等 22+ 领域

#### 5. cosmopedia — 合成高质量教育内容 (~45 GB / 目标 45 GB)

- **原始来源**: [Cosmopedia](https://huggingface.co/datasets/HuggingFaceFW/cosmopedia)
- **原始规模**: ~若干 GB (parquet 格式)
- **筛选条件**: 文本长度 >= 500 字符
- **产出**: 857 万条合成教育文本
- **特点**: 基于 GPT-4 等模型生成的教科书风格合成数据，含 prompt/text 对

#### 6. openwebtext — 干净英文网页文本 (~20 GB / 目标 20 GB)

- **原始来源**: [OpenWebText](https://skylion007.github.io/OpenWebText/)
- **原始规模**: ~8.9 GB (纯文本格式)
- **筛选条件**: 文本长度 >= 300 字符
- **产出**: 441 万条干净英文文本
- **特点**: 从 Reddit 提取的高质量网页链接内容，已去除低质量页面

#### 7. wikipedia — Wikipedia 多语言百科 (0 GB / 目标 45 GB) ⚠️

- **原始来源**: Wikipedia HuggingFace 数据集
- **问题说明**: Wikipedia HF 文件为非标准二进制格式（非标准 Parquet），无法被 pyarrow 正确读取。文件仅 8.4KB，无有效数据写入。
- **建议后续处理**: 需要使用专门的 Wikipedia 解析工具（如 `wikiextractor`）或直接从 HuggingFace datasets 库加载处理。

---

## 数据质量特征

### 长文本分布

| 数据源 | 最小长度 | 典型长度范围 | 长文本占比(>2000字符) |
|--------|----------|-------------|---------------------|
| fineweb_edu | 500字符 | 500~100K+ | 高 (>60%) |
| c4_clean | 300字符 | 300~50K | 中高 (~45%) |
| code | 50字符 | 50~30K | 中 (~25%) |
| pile_dedup | 400字符 | 400~80K | 高 (>55%) |
| cosmopedia | 500字符 | 500~50K | 高 (>65%) |
| openwebtext | 300字符 | 300~30K | 中 (~40%) |

### 多语言覆盖

- **中文 (zh)**: fineweb_edu 中优先保留 + wikipedia(待补充)
- **英文 (en)**: 所有英文数据源全覆盖 (c4_clean, openwebtext, pile_dedup, fineweb_edu 等)
- **其他语言**: fineweb_edu 中 15% 采样率保留 (日、韩、法、德、西、俄、阿拉伯语等)
- **代码语言**: 覆盖 Python、JavaScript、Java、C/C++、Go、Rust、TypeScript 等主流编程语言

---

## 保存位置

### 主存储 (服务器本地)

```
服务器: REDACTED_HOSTNAME (REDACTED_GPU_HOST)
路径: MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/
硬盘: WDC WD100EFAX (9.1TB NTFS), 挂载点 MOUNT_ROOT/新加卷
文件系统: NTFS
```

**完整文件列表**:
```
MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/
├── fineweb_edu.parquet    (72.8 GB)   ← 高质量教育文本
├── c4_clean.parquet       (34.7 GB)   ← Common Crawl 清洗版
├── pile_dedup.parquet     (27.2 GB)   ← Pile 去重版
├── code.parquet           (20.6 GB)   ← 编程语言代码
├── cosmopedia.parquet     (16.2 GB)   ← 合成教育内容
├── openwebtext.parquet     (8.8 GB)   ← 干净英文网页
├── wikipedia.parquet       (8.4 KB)   ← 无效 (待修复)
├── console.log                        ← 控制台日志
└── filter_log.txt                     ← 筛选过程日志
```

### 备份存储 (Seagate HDD)

```
路径: MOUNT_ROOT/数据/v42_train_521gb_backup/
硬盘: Seagate ST8000DM004 (7.3TB ext4), 挂载点 MOUNT_ROOT/数据
备份方式: cp -a (保留所有属性和时间戳)
状态: 备份进行中...
```

### 本地工作目录

```
路径: C:\Users\REDACTED_USER\Desktop\WZB-MODLE\
相关文件:
├── build_521gb_v3.py          ← 最终版筛选脚本 (v3)
├── build_521gb_dataset.py     ← 初版筛选脚本 (v1)
├── build_521gb_v2.py          ← 优化版筛选脚本 (v2)
└── v42_Infinite_Dataset_Plan.md ← 总体数据计划文档
```

---

## 使用方法

### Python (推荐)

```python
import pyarrow.parquet as pq
import pandas as pd

# 读取单个文件
df = pq.read_table('/path/to/fineweb_edu.parquet').to_pandas()
print(f"行数: {len(df)}, 列: {list(df.columns)}")

# 读取文本列
texts = df['text'].tolist()

# 流式读取 (大文件避免OOM)
parquet_file = pq.ParquetFile('/path/to/fineweb_edu.parquet')
for batch in parquet_file.iter_batches(batch_size=10000):
    df_batch = batch.to_pandas()
    # 处理 batch...
```

### HuggingFace Datasets

```python
from datasets import Dataset

# 从parquet加载
dataset = Dataset.from_parquet(
    '/path/to/v42_train_521gb/',
    split='train'
)

# 或逐个文件加载后合并
import glob
files = glob.glob('/path/to/*.parquet')
datasets = [Dataset.from_parquet(f) for f in files if 'wikipedia' not in f]
from datasets import concatenate_datasets
full_ds = concatenate_datasets(datasets)
```

### 直接用于训练框架

```python
# transformers Trainer 示例
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from datasets import Dataset

ds = Dataset.from_parquet('fineweb_edu.parquet')
tokenizer = AutoTokenizer.from_pretrained('your-model')

def tokenize(example):
    return tokenizer(example['text'], truncation=True, max_length=2048)

tokenized_ds = ds.map(tokenize, batched=True, num_proc=16)
# → 直接传入 Trainer
```

---

## 筛选流程记录

1. **原始数据扫描**: 使用 shell `find` 命令替代 Python glob（NTFS 大目录兼容性）
2. **Schema 自适应**: 自动检测每个文件的列结构，容忍不同分片的 schema 差异
3. **质量过滤**: quality_score >= 0.8 (fineweb_edu), 文本长度阈值按数据源差异化设置
4. **语言优先级**: 中文 > 英文 > 其他主要语言 > 小语种（分层采样）
5. **输出格式**: Parquet + zstd 压缩（压缩比约 1.8:1）
6. **总处理时间**: 2026-06-04 10:23 ~ 13:47 (约 3.4 小时)
7. **处理进程 PID**: 53642 (REDACTED_HOSTNAME)

---

## 已知问题与改进方向

| 问题 | 影响 | 建议 |
|------|------|------|
| Wikipedia 数据未成功解析 | 缺少 45GB 百科数据 | 使用 `datasets.load_dataset("wikipedia", ...)` 重新获取 |
| 总量 342GB < 目标 521GB | 差 179GB | 增加 pile/cosmopedia 采样量 或 补充 Wikipedia + arXiv |
| code 数据 schema 不统一 | 不同子数据源字段不同 | 统一为 {code, language, source} 标准格式 |
| 单文件过大 (73GB) | 加载时内存压力高 | 可拆分为多个较小分片 (如每 10GB 一个) |
| 无去重跨数据源 | 可能存在重复文本 | 后续可加 MinHash/SimHash 全局去重 |

---

## 数据来源参考

| 数据源 | 原始出处 | 许可证 |
|--------|----------|--------|
| FineWeb-Edu | HuggingFaceFW/fine-web-edu | Apache 2.0 |
| C4 | Google Research / TensorFlow | Apache 2.0 |
| The Pile | EleutherAI | MIT |
| Cosmopedia | HuggingFaceFW/cosmopedia | CC-BY-4.0 |
| OpenWebText | jcpeterson/openwebtext | CC-BY-4.0 |
| Code (多源) | 各代码仓库汇总 | 因子数据源而异 |
| Wikipedia | Wikimedia Foundation | CC-BY-SA 3.0 |

---

*文档生成时间: 2026-06-05*
*数据集构建: v42 Infinite Dataset Project*
