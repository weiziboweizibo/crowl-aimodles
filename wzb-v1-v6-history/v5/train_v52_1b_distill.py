#!/usr/bin/env python3
"""
BriLLM CTM PI Text-Only v5.2 1B — 蒸馏训练脚本 (教师-学生架构)

数据源: Qwen3-8B 教师模型生成的蒸馏数据 (CPU生成, 持续写入)
路径: MOUNT_ROOT/新加卷/distill_data/
格式: *.parquet 文件, 列: "prompt", "response", "full_text", "category" 等
训练列: "full_text" (prompt + response 拼接)

特性:
- 持续数据流读取: 自动检测新增的parquet文件(由generator进程持续生成)
- 定期重新扫描目录 (--distill_recheck_interval, 默认60秒)
- 数据耗尽后自动循环重读(包含新生成的文件)
- Adafactor优化器 (因子化, ~1B参数仅需~1GB显存 vs AdamW的~8GB)
- TF32 + cuDNN benchmark
- 全向量化MoE dispatch + 融合RMSNorm
- 流式Parquet读取 (避免OOM, 支持TB级数据)
- 多进程tokenize + 预取

模型规模: ~1.02B 参数 (863M SiFu-MoE学生模型)
教师模型: Qwen3-8B (CPU推理, 48线程)
预期显存: ~8-12GB (bf16, BS=1, grad_accum=8)
预期速度: 2-4 it/s (RTX 4080)
"""

import os, sys, time, argparse, warnings, gc, random, math, signal
from datetime import datetime
from itertools import cycle, islice

warnings.filterwarnings('ignore')

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['OMP_NUM_THREADS'] = '64'
os.environ['MKL_NUM_THREADS'] = '64'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

import torch
import torch.nn as nn
import glob
from torch.utils.data import IterableDataset, Dataset, DataLoader, get_worker_info
from tqdm import tqdm

torch.set_num_threads(64)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================
# 蒸馏数据流式 Parquet 数据集 — 支持持续增长的文件集
# ============================================================
class DistillStreamingDataset(IterableDataset):
    """
    从蒸馏数据 Parquet 文件流式读取文本，支持持续数据增长。

    特性:
    - 使用 pyarrow.iter_batches() 流式读取，内存占用恒定
    - 使用 "full_text" 列作为训练文本 (prompt + response 拼接)
    - 多 worker 支持：每个 worker 分配不同的文件 shard
    - 动态截断/填充到 max_len
    - 跳过过短文本和空行
    - **持续数据读取**: 定期重新扫描目录检测新文件
    - **自动循环**: 数据耗尽后从头开始(包含新文件)

    文件格式:
      columns: "prompt", "response", "full_text", "category", ...
      训练使用 "full_text" 列
    """

    # 蒸馏数据的文本列名
    DISTILL_TEXT_COLUMN = 'full_text'

    def __init__(self, data_dir, tokenizer, max_len=512,
                 min_text_length=32, shuffle_buffer=10000,
                 seed=42, epoch=0, split='train', val_ratio=0.025,
                 max_samples_per_epoch=None, recheck_interval=60):
        """
        Args:
            data_dir: 蒸馏数据 parquet 文件目录
            tokenizer: HuggingFace tokenizer 实例
            max_len: 最大序列长度 (token 数)
            min_text_length: 最小文本长度 (字符数)，更短的跳过
            shuffle_buffer: 打乱缓冲区大小 (条目数)
            seed: 随机种子
            epoch: 当前 epoch 编号 (用于改变 shuffle)
            split: 'train' 或 'val'
            val_ratio: 验证集比例 (默认 2.5%)
            max_samples_per_epoch: 每个epoch最大采样数，None=不限制
            recheck_interval: 重新扫描新文件的间隔(秒)，0=不重扫
        """
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.min_text_length = min_text_length
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.epoch = epoch
        self.split = split
        self.val_ratio = val_ratio
        self.max_samples_per_epoch = max_samples_per_epoch
        self.recheck_interval = recheck_interval

        # 发现所有有效的 parquet 文件
        self.parquet_files = self._discover_files()
        if self.parquet_files:
            print(f"  [DistillDataset-{split.upper()}] Found {len(self.parquet_files)} valid parquet files:")
            total_rows_estimate = 0
            for f in self.parquet_files:
                sz_mb = os.path.getsize(f) / (1024 * 1024)
                print(f"             {os.path.basename(f)} ({sz_mb:.1f} MB)")
            total_gb = sum(os.path.getsize(f) for f in self.parquet_files) / (1024**3)
            print(f"             Total: {total_gb:.2f} GB")
            print(f"             Split: {split} ({(1-val_ratio)*100:.1f}% / {val_ratio*100:.1f}%)")
        else:
            print(f"  [DistillDataset-{split.upper()}] No parquet files yet. Waiting for generator... (recheck every {self.recheck_interval}s)")
        if max_samples_per_epoch is not None:
            print(f"             Max samples/epoch: {max_samples_per_epoch:,}")
        else:
            print(f"             Max samples/epoch: unlimited")
        if recheck_interval > 0:
            print(f"             Recheck interval: {recheck_interval}s (continuous data mode)")

        # Tokenizer 参数缓存
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else self.pad_token_id

        # 记录上次扫描时间，用于持续数据模式
        self._last_scan_time = time.time()
        self._known_files = set(self.parquet_files)

    def _discover_files(self):
        """发现目录下所有有效 .parquet 文件"""
        files = []
        if not os.path.isdir(self.data_dir):
            print(f"  [DistillDataset] Data directory not found: {self.data_dir} (will retry)")
            return []
        for f in sorted(os.listdir(self.data_dir)):
            if f.endswith('.parquet'):
                full_path = os.path.join(self.data_dir, f)
                if os.path.isfile(full_path) and os.path.getsize(full_path) > 1024:
                    files.append(full_path)
        return files

    def _recheck_new_files(self):
        """重新扫描目录，检测新增文件。返回是否有新文件。"""
        if self.recheck_interval <= 0:
            return False

        now = time.time()
        if now - self._last_scan_time < self.recheck_interval:
            return False

        self._last_scan_time = now
        current_files = set(self._discover_files())
        new_files = current_files - self._known_files

        if new_files:
            self._known_files = current_files
            new_names = [os.path.basename(f) for f in sorted(new_files)]
            print(f"\n  [DistillDataset] *** NEW DATA DETECTED! *** {len(new_files)} new file(s): {new_names}")
            return True

        self._known_files = current_files
        return False

    def _refresh_file_list(self):
        """刷新文件列表（合并已知文件和新发现的文件）"""
        try:
            all_files = self._discover_files()
            new_count = len(all_files) - len(self.parquet_files)
            if new_count > 0:
                print(f"  [DistillDataset] Refreshed: {len(all_files)} files (+{new_count} new)")
            self.parquet_files = all_files
            self._known_files = set(all_files)
        except Exception as e:
            print(f"  [WARN] Failed to refresh file list: {e}")

    def _text_generator(self, file_path):
        """从单个蒸馏 parquet 文件生成文本 (yield str), 使用 full_text 列"""
        import pyarrow.parquet as pq
        column = self.DISTILL_TEXT_COLUMN
        warn_count = [0]  # 用列表做可变计数器（闭包中需要）

        try:
            pf = pq.ParquetFile(file_path)
            schema_names = pf.schema_arrow.names

            if column not in schema_names:
                # 尝试自动检测文本列
                text_candidates = [c for c in schema_names
                                   if c in ('full_text', 'text', 'response', 'content', 'document', 'body', 'prompt')]
                if text_candidates:
                    column = text_candidates[0]
                    if warn_count[0] < 3:
                        print(f"  [WARN] Column '{self.DISTILL_TEXT_COLUMN}' not found "
                              f"in {os.path.basename(file_path)}, using '{column}'")
                        warn_count[0] += 1
                else:
                    if warn_count[0] < 3:
                        print(f"  [WARN] No text column found in {os.path.basename(file_path)}, skipping")
                        warn_count[0] += 1
                    return

            # 尝试读取，如果 columns 参数有问题则回退到读全部列
            try:
                batch_iter = pf.iter_batches(batch_size=4096, columns=[column])
            except Exception:
                batch_iter = pf.iter_batches(batch_size=4096)

            for batch in batch_iter:
                df_batch = batch.to_pandas()
                if column not in df_batch.columns:
                    continue
                for text in df_batch[column]:
                    if text is None:
                        continue
                    text_str = str(text).strip()
                    if len(text_str) >= self.min_text_length:
                        yield text_str

        except Exception as e:
            if warn_count[0] < 3:
                print(f"  [WARN] Error reading {os.path.basename(file_path)}: {e}")
                warn_count[0] += 1

    @staticmethod
    def _tokenize_texts(texts, tokenizer, max_len, pad_token_id, eos_token_id):
        """批量 tokenization (静态方法，可多进程调用)"""
        encoded = tokenizer(
            texts,
            max_length=max_len,
            truncation=True,
            padding=False,
            return_tensors=None,
            add_special_tokens=False,
        )

        input_ids_list = []
        labels_list = []

        for ids in encoded['input_ids']:
            ids = ids[:max_len - 1]
            ids = ids + [eos_token_id]
            padding_length = max_len - len(ids)
            if padding_length > 0:
                ids = ids + [pad_token_id] * padding_length

            input_ids_list.append(ids)
            labels_list.append(ids.copy())

        return {
            'input_ids': torch.tensor(input_ids_list, dtype=torch.long),
            'labels': torch.tensor(labels_list, dtype=torch.long),
        }

    def __iter__(self):
        """迭代生成 tokenized batch 的单个样本 (dict with input_ids, labels)
        
        支持持续数据模式：
        - 遍历所有文件后，刷新文件列表并重新开始循环
        - 每 recheck_interval 秒检查一次新文件
        """
        worker_info = get_worker_info()
        global_seed = self.seed + self.epoch * 1000

        if worker_info is not None:
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
            assigned_files = [f for i, f in enumerate(self.parquet_files) if i % num_workers == worker_id]
            worker_seed = global_seed + worker_id * 7919
        else:
            assigned_files = self.parquet_files
            worker_seed = global_seed

        rng = random.Random(worker_seed)

        # Hash-based split: hash(text) % N < N*(1-ratio) for train, >= for val
        split_modulus = 40  # 2.5% = 1/40
        val_threshold = int(split_modulus * self.val_ratio)  # 1 for 2.5%
        is_train = (self.split == 'train')

        yielded = 0
        max_s = self.max_samples_per_epoch

        # === 外层循环：支持数据耗尽后重新开始(含新文件) ===
        while True:
            # 每轮循环前刷新文件列表
            self._refresh_file_list()

            # 重新分配当前worker的文件
            if worker_info is not None:
                num_w = worker_info.num_workers
                wid = worker_info.id
                assigned_files = [f for i, f in enumerate(self.parquet_files) if i % num_w == wid]
            else:
                assigned_files = self.parquet_files

            if not assigned_files:
                # 无文件可用，等待后重试
                print(f"  [DistillDataset] No files available, waiting {self.recheck_interval}s...")
                time.sleep(max(self.recheck_interval, 5))
                continue

            file_cycle = cycle(assigned_files)
            buffer = []

            # 打乱文件顺序
            file_list = list(assigned_files)
            rng.shuffle(file_list)
            file_cycle = cycle(file_list)

            for file_path in file_cycle:
                # 检查是否达到采样上限
                if max_s is not None and yielded >= max_s:
                    return

                # 定期检查新文件
                if self._recheck_new_files():
                    # 有新文件，打破当前循环以刷新文件列表
                    print(f"  [DistillDataset] New files detected, will include them on next cycle")
                    break

                for text in self._text_generator(file_path):
                    if max_s is not None and yielded >= max_s:
                        return

                    # Deterministic hash-based split
                    h = hash(text) % split_modulus
                    if is_train:
                        if h < val_threshold:
                            continue
                    else:
                        if h >= val_threshold:
                            continue

                    buffer.append(text)

                    if len(buffer) >= self.shuffle_buffer:
                        rng.shuffle(buffer)
                        for item in buffer:
                            yield item
                            yielded += 1
                            if max_s is not None and yielded >= max_s:
                                return
                        buffer = []

            # 输出剩余buffer
            if buffer:
                rng.shuffle(buffer)
                for item in buffer:
                    if max_s is not None and yielded >= max_s:
                        return
                    yield item
                    yielded += 1
                buffer = []

            # 如果已达到采样上限，退出
            if max_s is not None and yielded >= max_s:
                return

            # 数据遍历完成一轮，打印信息并准备下一轮
            print(f"  [DistillDataset] Completed one full pass ({yielded} samples). Re-scanning for new data...")
            time.sleep(2)  # 短暂等待让生成器有时间写新文件


# ============================================================
# Collate 函数：在 DataLoader 中批量 tokenization
# ============================================================
class TokenizedCollator:
    """
    在 collate 阶段进行批量 tokenization。

    比 Dataset 内逐条 tokenize 更高效：
    - 批量 encoding 利用 tokenizer 的并行能力
    - 减少 Python GIL 开销
    """

    def __init__(self, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else self.pad_token_id

    def __call__(self, batch_texts):
        """batch_texts: list of str"""
        if not batch_texts:
            return {'input_ids': torch.empty(0, self.max_len, dtype=torch.long),
                    'labels': torch.empty(0, self.max_len, dtype=torch.long)}

        encoded = self.tokenizer(
            batch_texts,
            max_length=self.max_len,
            truncation=True,
            padding=True,
            return_tensors='pt',
            add_special_tokens=False,
        )

        input_ids = encoded['input_ids']
        # Append EOS token to each sequence
        eos_col = torch.full((input_ids.size(0), 1), self.eos_token_id,
                             dtype=torch.long, device=input_ids.device)
        # Shift left and append EOS
        input_ids = torch.cat([input_ids[:, 1:], eos_col], dim=1)
        # Ensure exact length
        if input_ids.size(1) > self.max_len:
            input_ids = input_ids[:, :self.max_len]
        elif input_ids.size(1) < self.max_len:
            pad = torch.full((input_ids.size(0), self.max_len - input_ids.size(1)),
                              self.pad_token_id, dtype=torch.long, device=input_ids.device)
            input_ids = torch.cat([input_ids, pad], dim=1)

        # Labels: input_ids shifted by 1 (standard LM training)
        labels = input_ids.clone()

        return {'input_ids': input_ids, 'labels': labels}


def build_distill_dataloader(data_dir, tokenizer, bs, max_len, num_workers=4,
                             min_text_length=32, shuffle_buffer=10000, seed=42,
                             epoch=0, split='train', val_ratio=0.025,
                             max_samples_per_epoch=None, recheck_interval=60):
    """构建蒸馏数据流式 DataLoader"""

    dataset = DistillStreamingDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_len=max_len,
        min_text_length=min_text_length,
        shuffle_buffer=shuffle_buffer,
        seed=seed,
        epoch=epoch,
        split=split,
        val_ratio=val_ratio,
        max_samples_per_epoch=max_samples_per_epoch,
        recheck_interval=recheck_interval,
    )

    collator = TokenizedCollator(tokenizer, max_len=max_len)

    loader = DataLoader(
        dataset,
        batch_size=bs,
        num_workers=num_workers if split == 'train' else min(num_workers, 2),
        pin_memory=True,
        prefetch_factor=4 if (num_workers > 0 and split == 'train') else None,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=collator,
    )
    return loader


def evaluate_ppl(model, val_loader, device, precision='bf16', max_eval_steps=None):
    """
    在验证集上评估 Perplexity.

    PPL = exp(average cross-entropy loss)
    越低越好。
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    with torch.no_grad():
        for step_idx, batch in enumerate(val_loader):
            if max_eval_steps is not None and step_idx >= max_eval_steps:
                break
            if batch is None:
                continue

            input_ids = batch['input_ids'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)

            # Count non-pad tokens for accurate PPL
            mask = labels != 0
            n_tokens = mask.sum().item()

            if precision == 'bf16':
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    outputs = model(input_ids=input_ids, labels=labels)
            else:
                outputs = model(input_ids=input_ids, labels=labels)

            loss = outputs.get('loss')
            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                continue

            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
            n_batches += 1

    model.train()

    if total_tokens == 0 or n_batches == 0:
        return float('inf'), 0

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return ppl, n_batches


# ============================================================
# Fake Data Dataset (保留用于快速测试)
# ============================================================
class TextOnlyDataset(Dataset):
    def __init__(self, vocab_size, max_len, num_samples=10000):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        input_ids = torch.randint(1, self.vocab_size, (self.max_len,))
        labels = input_ids.clone()
        return {'input_ids': input_ids, 'labels': labels}


def collate_fn(batch):
    input_ids = torch.stack([item['input_ids'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    return {'input_ids': input_ids, 'labels': labels}


# ============================================================
# 主训练逻辑
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='BriLLM CTM Text-Only 1B Distill Training (Teacher-Student)')
    parser.add_argument('--data_path', type=str,
                        default='MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/',
                        help='Parquet data directory (legacy, use --distill_data_dir for distillation)')
    parser.add_argument('--distill_data_dir', type=str,
                        default='MOUNT_ROOT/新加卷/distill_data',
                        help='Distillation data directory (parquet files with full_text column)')
    parser.add_argument('--distill_recheck_interval', type=int, default=60,
                        help='Interval (seconds) to recheck for new distill parquet files (0=disable)')
    parser.add_argument('--bs', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--max_len', type=int, default=512)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--use_fake_data', action='store_true', help='Use fake random data (for testing)')
    parser.add_argument('--use_compile', action='store_true', help='torch.compile for kernel fusion')
    parser.add_argument('--use_checkpointing', action='store_true', help='gradient checkpointing to save VRAM')
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--precision', type=str, default='bf16', choices=['fp32', 'bf16'])
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--max_grad_norm', type=float, default=0.3)
    parser.add_argument('--tokenizer_path', type=str, default='./model',
                        help='Path to tokenizer directory')
    parser.add_argument('--min_text_length', type=int, default=32,
                        help='Minimum text length in characters')
    parser.add_argument('--num_data_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--val_eval_steps', type=int, default=50,
                        help='Max validation steps per epoch for PPL eval (0=unlimited)')
    parser.add_argument('--ppl_eval_every', type=int, default=200,
                        help='Evaluate PPL every N global_steps during training (0=disable, only at epoch end)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint file to resume training from')
    parser.add_argument('--max_samples_per_epoch', type=int, default=50000,
                        help='Max samples per epoch (None=unlimited, for subsampling large datasets)')
    args = parser.parse_args()

    # 确定数据源：优先使用 distill_data_dir
    if os.path.isdir(args.distill_data_dir):
        active_data_dir = args.distill_data_dir
        is_distill_mode = True
    elif os.path.isdir(args.data_path):
        active_data_dir = args.data_path
        is_distill_mode = False
    else:
        print(f"[ERROR] No valid data directory found!")
        print(f"  --distill_data_dir: {args.distill_data_dir} (not found)")
        print(f"  --data_path: {args.data_path} (not found)")
        sys.exit(1)

    print("=" * 80)
    print(f" BriLLM CTM PI Text-Only v5.2 — 1B DISTILL TRAINING")
    print(f"   Architecture: BriLLM(SiFu) + PINNs(CMEW) + CTM(Dual-Stream)")
    print(f"   Position: RoPE (inf) | State: Gated Cumsum | Context: Infinite")
    print(f"   Teacher: Qwen3-8B (CPU generation, continuous data flow)")
    print(f"   Student: ~863M SiFu-MoE (GPU training, Adafactor)")
    print(f"   Precision: {args.precision.upper()} | Compile: {args.use_compile} | Checkpoint: {args.use_checkpointing}")
    print(f"   Batch Size: {args.bs} x {args.gradient_accumulation_steps} accum = {args.bs * args.gradient_accumulation_steps} effective")
    print(f"   Max Length: {args.max_len} | LR: {args.lr}")
    if args.use_fake_data:
        print(f"   DATA: *** FAKE RANDOM DATA ***")
    else:
        if is_distill_mode:
            print(f"   DATA (DISTILL): {args.distill_data_dir}")
            print(f"   Recheck interval: {args.distill_recheck_interval}s | Column: full_text")
        else:
            print(f"   DATA (LEGACY): {args.data_path}")
        print(f"   Tokenizer: {args.tokenizer_path}")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[Device] {device}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB")

    # ==================== 加载 Tokenizer ====================
    print("\n[Tokenizer] Loading...")
    t0 = time.time()

    if args.use_fake_data:
        class FakeTokenizer:
            def __len__(self): return args.vocab
            def __call__(self, *a, **kw): pass
            @property
            def pad_token_id(self): return 0
            @property
            def eos_token_id(self): return 1
        tokenizer = FakeTokenizer()
        print("  > Using FAKE tokenizer (random data mode)")
    else:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            print(f"  > Loaded: {type(tokenizer).__name__}, vocab={len(tokenizer)}")
        except Exception as e:
            print(f"[ERROR] Failed to load tokenizer: {e}")
            sys.exit(1)

    print(f"  Time: {time.time()-t0:.1f}s")

    # ==================== 构建训练集 DataLoader ====================
    print("\n[Train Dataset] Building streaming dataloader...")
    t0 = time.time()

    if args.use_fake_data:
        train_dataset = TextOnlyDataset(vocab_size=args.vocab, max_len=args.max_len, num_samples=args.bs * 200)
        loader = DataLoader(train_dataset, batch_size=args.bs, shuffle=True,
                           collate_fn=collate_fn, pin_memory=True, num_workers=2)
        print("  > Using FAKE random dataset (for testing)")
    elif is_distill_mode:
        loader = build_distill_dataloader(
            data_dir=args.distill_data_dir,
            tokenizer=tokenizer,
            bs=args.bs,
            max_len=args.max_len,
            num_workers=args.num_data_workers,
            min_text_length=args.min_text_length,
            shuffle_buffer=10000,
            seed=42,
            epoch=0,
            split='train',
            max_samples_per_epoch=args.max_samples_per_epoch,
            recheck_interval=args.distill_recheck_interval,
        )
        print("  > Using DISTILL Parquet streaming data (TRAIN, continuous mode)")
    else:
        # Legacy path: 使用原始 StreamingParquetDataset
        from trainer.train_v52_1b_textonly import StreamingParquetDataset, TokenizedCollator as _TC, build_dataloader as _bdl
        loader = _bdl(
            data_dir=args.data_path,
            tokenizer=tokenizer,
            bs=args.bs,
            max_len=args.max_len,
            num_workers=args.num_data_workers,
            min_text_length=args.min_text_length,
            shuffle_buffer=10000,
            seed=42,
            epoch=0,
            split='train',
            max_samples_per_epoch=args.max_samples_per_epoch,
        )
        print("  > Using LEGACY Parquet streaming data (TRAIN)")

    dt_load = time.time() - t0
    print(f"  OK DataLoader ready in {dt_load:.1f}s | Workers: {args.num_data_workers}")

    # ==================== 构建验证集 DataLoader ====================
    val_loader = None
    if not args.use_fake_data:
        print("\n[Val Dataset] Building validation set (2.5%)...")
        t0_val = time.time()
        if is_distill_mode:
            val_loader = build_distill_dataloader(
                data_dir=args.distill_data_dir,
                tokenizer=tokenizer,
                bs=args.bs,
                max_len=args.max_len,
                num_workers=min(args.num_data_workers, 2),
                min_text_length=args.min_text_length,
                shuffle_buffer=10000,
                seed=42,
                epoch=0,
                split='val',
                val_ratio=0.025,
                max_samples_per_epoch=(args.max_samples_per_epoch // 40) if args.max_samples_per_epoch else None,
                recheck_interval=0,  # 验证集不需要持续检测
            )
        else:
            from trainer.train_v52_1b_textonly import build_dataloader as _bdl
            val_loader = _bdl(
                data_dir=args.data_path,
                tokenizer=tokenizer,
                bs=args.bs,
                max_len=args.max_len,
                num_workers=min(args.num_data_workers, 2),
                min_text_length=args.min_text_length,
                shuffle_buffer=10000,
                seed=42,
                epoch=0,
                split='val',
                val_ratio=0.025,
                max_samples_per_epoch=(args.max_samples_per_epoch // 40) if args.max_samples_per_epoch else None,
            )
        print(f"  OK Val DataLoader ready in {time.time()-t0_val:.1f}s")

    # ==================== 构建模型 ====================
    print("\n[Model] Building 1B Text-Only model (Distill Student)...")
    t0 = time.time()

    from model.model_v52_1b_textonly import (
        MiniMindCTMBriLLM_TextOnly_1B, BriCTMTextOnly1BConfig
    )

    # 使用实际 tokenizer vocab size
    actual_vocab = len(tokenizer) if not args.use_fake_data else args.vocab

    config = BriCTMTextOnly1BConfig(
        vocab_size=actual_vocab,
        hidden_size=640,            # 平衡参数量与显存(Adafactor+len=512)
        sifu_hidden_size=144,
        num_layers=22,
        intermediate_size=2304,
        num_experts=7,
        num_experts_per_tok=2,
        rope_base=10000.0,
        use_moe=True,
        use_shared_expert=True,
        shared_expert_n_layers=2,
        capacity_factor=1.25,
        enable_overflow_reroute=True,
        aux_loss_weight=0.1,
        enable_dual_stream=True,
        enable_cmew=True,
        cmew_rank=4,
        gated_cumsum_init_forget_bias=1.0,
        global_agg_window=256,
        global_agg_alpha=0.12,
        init_std=0.02,
    )

    model = MiniMindCTMBriLLM_TextOnly_1B(config).to(device)

    # === Resume from checkpoint (part 1: init) ===
    resume_ckpt = None
    resume_path = args.resume  # will be resolved after save_dir is defined

    # 梯度检查点 — 禁用(MoE架构与checkpoint不兼容，反向传播需重算所有专家输出导致OOM)
    if args.use_checkpointing:
        print("  [Checkpoint] DISABLED — MoE architecture incompatible with gradient checkpointing")

    # torch.compile
    if args.use_compile:
        print("  [Compile] torch.compile reduce-overhead...")
        import torch._inductor.config as iconfig
        iconfig.triton.cudagraph_skip_dynamic_graphs = True
        iconfig.compile_threads = min(16, os.cpu_count() or 8)
        t_c = time.time()
        model = torch.compile(model, mode="reduce-overhead", dynamic=True, fullgraph=False)
        print(f"  OK Compiled in {time.time()-t_c:.1f}s")

    params_info = model.count_params()
    arch_info = model.get_arch_info()
    print(f"  Params: {params_info['total']/1e6:.1f}M | Trainable: {params_info['trainable']/1e6:.1f}M")
    print(f"  Time: {time.time()-t0:.1f}s")

    # Optimizer — Adafactor (因子化优化器, ~1B参数仅需~1GB显存 vs AdamW的~8GB)
    try:
        from transformers import Adafactor as _Adafactor
        optimizer = _Adafactor(
            model.parameters(),
            lr=args.lr,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=0.01,
            relative_step=False,
            scale_parameter=True,
            warmup_init=False,
        )
    except ImportError:
        print("[WARN] transformers not found, falling back to AdamW")
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01,
            fused=True
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(100, 5000 // args.gradient_accumulation_steps), eta_min=args.lr * 0.1
    )

    # === Restore scheduler state (skip optimizer state to avoid OOM) ===
    if resume_ckpt is not None:
        _rs = resume_ckpt.get("global_step", 0)
        for _i in range(_rs):
            scheduler.step()
        print(f"[RESUME] Scheduler advanced to step {_rs} (lr={scheduler.get_last_lr()[0]:.2e})")
        print("[RESUME] Optimizer state SKIPPED (reinitialized to save VRAM)")

    if torch.cuda.is_available():
        gpu_mem_after = torch.cuda.memory_allocated() / 1e9
        total_gpu = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n[VRAM] After init: {gpu_mem_after:.1f}G / {total_gpu:.1f}G ({gpu_mem_after/total_gpu*100:.1f}%)")

    print(f"\n[Optimizer] Adafactor LR={args.lr} (factorized, ~1GB VRAM vs AdamW 8GB)")
    print(f"[Scheduler] Cosine Warm-Restarts | Clip={args.max_grad_norm}")

    # ==================== 训练循环 ====================
    def _log(msg):
        print(msg, flush=True)
        if "loss_log_file" in dir(): print(msg, file=loss_log_file, flush=True)
        if "_full_log_file" in dir() and _full_log_file is not None:
            try:
                print(msg, file=_full_log_file, flush=True)
            except Exception:
                pass
    _log("\n" + "=" * 80)
    _log(" STARTING DISTILL TRAINING")
    print(f"{'='*80}")
    _log("  (按 Ctrl+C 可优雅停止并保存当前 checkpoint)")

    # --- 优雅退出：Ctrl+C 时保存 checkpoint ---
    _shutdown_requested = False
    save_dir = './checkpoints_v52_1b_distill'
    os.makedirs(save_dir, exist_ok=True)

    # === Resume from checkpoint (part 2: auto-detect & load) ===
    if resume_path is None:
        import glob as _glob
        _interrupt_ckpts = sorted(
            _glob.glob(os.path.join(save_dir, 'interrupt_*.pt')),
            key=os.path.getmtime, reverse=True
        )
        resume_path = _interrupt_ckpts[0] if _interrupt_ckpts else None
        if resume_path:
            print(f"\n[RESUME] Auto-detected interrupt: {resume_path}")

    if resume_path and os.path.exists(resume_path):
        print(f"[RESUME] Loading checkpoint: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt['model_state_dict'])
        print(f"[RESUME] Weights loaded. step={resume_ckpt.get('global_step','?')} epoch={resume_ckpt.get('epoch','?')+1}")
    elif resume_path:
        print(f"[WARN] Resume path not found: {resume_path}, starting fresh")

    _last_save_time = time.time()
    _save_interval = 60  # 每30分钟(1800秒)保存一次

    def _save_checkpoint(tag, current_loss=None):
        """通用 checkpoint 保存"""
        nonlocal global_step, epoch, samples_seen
        ckpt_path = os.path.join(save_dir, f'{tag}_ep{epoch+1}_step{global_step}.pt')
        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config,
            'arch_info': arch_info,
            'loss': current_loss if current_loss is not None else (avg_loss if 'avg_loss' in dir() else 0),
            'samples_seen': samples_seen,
        }, ckpt_path)
        loss_info = f"loss={current_loss:.4f}" if current_loss is not None else ""
        print(f"\n[SAVE] Checkpoint saved => {ckpt_path} {loss_info}")
        _cleanup_checkpoints()
        loss_log_file.write(f"[SAVE] {tag} => {ckpt_path} {loss_info}\n")
        return ckpt_path

    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):
        """Auto cleanup: keep newest N + best loss N checkpoints"""
        ckpt_files = []
        for fp in glob.glob(os.path.join(save_dir, "*.pt")):
            try:
                sz = os.path.getsize(fp)
                if sz < 1048576: continue
                name = os.path.basename(fp)
                loss_val = float("inf")
                try:
                    cd = torch.load(fp, map_location="cpu", weights_only=False)
                    lv = cd.get("loss", float("inf"))
                    if isinstance(lv, (int, float)): loss_val = float(lv)
                except Exception: pass
                mtime = os.path.getmtime(fp)
                ckpt_files.append({"path":fp,"name":name,"loss":loss_val,"mtime":mtime})
            except OSError: continue
        total = len(ckpt_files)
        if total <= max_keep_newest + max_keep_best: return 0
        by_time = sorted(ckpt_files, key=lambda x:x["mtime"], reverse=True)
        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])
        valid = [x for x in ckpt_files if x["loss"] != float("inf")]
        by_loss = sorted(valid, key=lambda x: x["loss"])
        keep_best = set(x["path"] for x in by_loss[:max_keep_best])
        keep = keep_newest | keep_best
        deleted = 0
        for item in ckpt_files:
            if item["path"] not in keep:
                try:
                    os.remove(item["path"]); deleted += 1
                    msg = "[CLEANUP] Deleted %s (%.4f) [%d]" % (item["name"], item["loss"], len(keep))
                    print(msg, flush=True)
                    print(msg, file=loss_log_file, flush=True)
                except OSError: pass
        return deleted

    def _save_interrupt_checkpoint():
        """保存中断时的 checkpoint"""
        _save_checkpoint('interrupt')

    def _signal_handler(sig, frame):
        nonlocal _shutdown_requested
        if _shutdown_requested:
            print("\n[INTERRUPT] Force exiting...")
            sys.exit(1)
        _shutdown_requested = True
        print(f"\n[INTERRUPT] 收到停止信号，正在保存 checkpoint (再按一次强制退出)...")

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # 独立 loss 日志文件 (绕过 tqdm/tee 缓冲问题)
    loss_log_path = './training_loss_distill.log'
    _full_log_path = './training_v52_1b_distill.log'
    try:
        _full_log_file = open(_full_log_path, 'a', buffering=1)
    except Exception:
        _full_log_file = None
    loss_log_file = open(loss_log_path, 'a', buffering=1)  # line-buffered

    # 从checkpoint恢复或初始化
    if resume_ckpt is not None:
        global_step = resume_ckpt.get('global_step', 0)
        samples_seen = resume_ckpt.get('samples_seen', 0)
        print(f"[RESUME] Restored: global_step={global_step}, samples_seen={samples_seen}")
    else:
        global_step = 0
        samples_seen = 0

    best_loss = float('inf')
    nan_count = 0
    grad_accum_counter = 0

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        _warmup = torch.empty(256, dtype=torch.int8, device=device)
        del _warmup
        torch.cuda.empty_cache()

    epoch_times = []

    step_best_loss = float('inf')

    for epoch in range(args.epochs):
        if _shutdown_requested:
            print("\n[INTERRUPT] 收到停止信号，保存 checkpoint 后退出...")
            _save_interrupt_checkpoint()
            break

        print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        epoch_loss = 0.0
        epoch_text_loss = 0.0
        epoch_batches = 0
        epoch_time = time.time()
        model.train()

        # 更新数据集 epoch (用于重新打乱)
        if not args.use_fake_data:
            if is_distill_mode:
                loader = build_distill_dataloader(
                    data_dir=args.distill_data_dir, tokenizer=tokenizer,
                    bs=args.bs, max_len=args.max_len,
                    num_workers=args.num_data_workers,
                    min_text_length=args.min_text_length,
                    shuffle_buffer=10000, seed=42, epoch=epoch,
                    split='train',
                    max_samples_per_epoch=args.max_samples_per_epoch,
                    recheck_interval=args.distill_recheck_interval,
                )
            else:
                from trainer.train_v52_1b_textonly import build_dataloader as _bdl
                loader = _bdl(
                    data_dir=args.data_path, tokenizer=tokenizer,
                    bs=args.bs, max_len=args.max_len,
                    num_workers=args.num_data_workers,
                    min_text_length=args.min_text_length,
                    shuffle_buffer=10000, seed=42, epoch=epoch,
                    split='train',
                    max_samples_per_epoch=args.max_samples_per_epoch,
                )

        pbar = tqdm(loader, desc=f'Ep{epoch+1}', dynamic_ncols=True, leave=False)

        for step_idx, batch in enumerate(pbar):
            if batch is None:
                continue

            try:
                input_ids = batch['input_ids'].to(device, non_blocking=True)
                labels = batch['labels'].to(device, non_blocking=True)

                if args.use_compile:
                    torch.compiler.cudagraph_mark_step_begin()

                if args.precision == 'bf16':
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        outputs = model(input_ids=input_ids, labels=labels)
                else:
                    outputs = model(input_ids=input_ids, labels=labels)

                loss = outputs.get('loss')

                # 前几步 debug (写入独立日志文件)
                if loss is not None and step_idx < 5 and global_step < 5:
                    tl = outputs.get('text_loss')
                    al = outputs.get('aux_loss')
                    tl_val = f'{tl.item():.4f}' if tl is not None else 'None'
                    al_val = f'{al.item():.4f}' if al is not None else 'None'
                    msg = f"[D] Step {global_step}: loss={loss.item():.4f} text={tl_val} aux={al_val}"
                    print(msg, flush=True)
                    loss_log_file.write(msg + '\n')

                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count <= 5 or nan_count % 200 == 0:
                        msg = f"[WARN] NaN/None loss x{nan_count} at step {step_idx}"
                        print(msg, flush=True)
                        loss_log_file.write(msg + '\n')
                    continue

                normalized_loss = loss / args.gradient_accumulation_steps

                try:
                    normalized_loss.backward()
                except RuntimeError as be:
                    if "out of memory" in str(be):
                        print(f"[OOM] BACKWARD at step {step_idx}: {be}")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                        continue
                    raise be

                grad_accum_counter += 1

                if grad_accum_counter >= args.gradient_accumulation_steps:
                    if args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    grad_accum_counter = 0
                    global_step += 1

                loss_val = loss.item()
                epoch_loss += loss_val
                epoch_batches += 1
                samples_seen += input_ids.size(0)

                text_loss = outputs.get('text_loss', torch.tensor(0))
                tl_val = text_loss.item() if text_loss is not None else 0.0
                epoch_text_loss += tl_val

                current_lr = optimizer.param_groups[0]["lr"]
                pbar.set_postfix({
                    'loss': f'{loss_val:.4f}',
                    'text': f'{tl_val:.3f}',
                    'lr': f'{current_lr:.2e}'
                })


                if loss_val < step_best_loss:
                    step_best_loss = loss_val
                    _save_checkpoint('best_step', current_loss=step_best_loss)

                if global_step > 0 and global_step % args.log_every == 0:
                    elapsed = time.time() - epoch_time
                    speed = (step_idx+1) / elapsed if elapsed > 0 else 0
                    mem_str = ''
                    if torch.cuda.is_available():
                        gpu_mem = torch.cuda.memory_allocated() / 1e9
                        gpu_reserved = torch.cuda.memory_reserved() / 1e9
                        mem_str = f'{gpu_mem:.1f}G/{gpu_reserved:.1f}G'

                    msg = (f"[{datetime.now().strftime('%H:%M:%S')}] Ep{epoch+1}({step_idx+1}) "
                          f"loss:{loss_val:.4f} text:{tl_val:.3f} "
                          f"lr:{current_lr:.2e} "
                          f"mem:{mem_str} speed:{speed:.1f}b/s step:{global_step} "
                          f"samples:{samples_seen:,}")
                    print(msg, flush=True)
                    loss_log_file.write(msg + '\n')

                # 周期性PPL评估：每 ppl_eval_every 步（中途评估用较少步数加速）
                if args.ppl_eval_every > 0 and global_step > 0 and global_step % args.ppl_eval_every == 0 and val_loader is not None:
                    print(f'  [Mid-Eval] Step {global_step} PPL evaluation...', flush=True)
                    t_me = time.time()
                    mid_eval_steps = min(args.val_eval_steps, 20) if args.val_eval_steps > 0 else 20
                    mid_ppl, mid_batches = evaluate_ppl(
                        model, val_loader, device,
                        precision=args.precision,
                        max_eval_steps=mid_eval_steps,
                    )
                    me_time = time.time() - t_me
                    mid_ppl_str = f'{mid_ppl:.2f}' if mid_ppl < 1e10 else f'{mid_ppl:.2e}'
                    msg = (f'  [Mid-Eval] Step {global_step} PPL={mid_ppl_str} | Batches={mid_batches} | Time={me_time:.1f}s')
                    print(msg, flush=True)
                    loss_log_file.write(msg + '\n')

                # 定时保存：每30分钟
                if time.time() - _last_save_time >= _save_interval:
                    _save_checkpoint('periodic', current_loss=loss_val)
                    _last_save_time = time.time()

                # 检查是否收到停止信号
                if _shutdown_requested:
                    print("\n[INTERRUPT] 保存 checkpoint 后退出...")
                    _save_interrupt_checkpoint()
                    break

            except Exception as e:
                msg = f"[ERR] Step {step_idx}: {e}"
                print(msg, flush=True)
                loss_log_file.write(msg + '\n')
                import traceback
                traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue

        # 如果中途退出，跳过 epoch 结束统计
        if _shutdown_requested:
            break

        avg_loss = epoch_loss / max(epoch_batches, 1)
        avg_text = epoch_text_loss / max(epoch_batches, 1)
        ep_time = time.time() - epoch_time
        epoch_times.append(ep_time)

        msg = (f"\n[Epoch {epoch+1}] Loss: {avg_loss:.4f} (text={avg_text:.3f}) "
               f"Time: {ep_time:.1f}s Batches: {epoch_batches:,} Samples: {samples_seen:,} NaNs: {nan_count}")
        print(msg, flush=True)
        loss_log_file.write(msg + '\n')

        # ==================== 验证集 PPL 评估 ====================
        if val_loader is not None:
            print(f"  [Eval] Running PPL evaluation on validation set...")
            t_eval = time.time()
            max_eval = args.val_eval_steps if args.val_eval_steps > 0 else None
            ppl, eval_batches = evaluate_ppl(
                model, val_loader, device,
                precision=args.precision,
                max_eval_steps=max_eval,
            )
            eval_time = time.time() - t_eval
            ppl_str = f"{ppl:.2f}" if ppl < 1e10 else f"{ppl:.2e}"
            msg = (f"  [Eval] PPL={ppl_str} | Batches={eval_batches} | "
                   f"Time={eval_time:.1f}s")
            print(msg, flush=True)
            loss_log_file.write(msg + '\n')
        else:
            ppl = float('inf')

        if avg_loss < best_loss:
            best_loss = avg_loss
            ppl_str = f"{ppl:.2f}" if ppl != float('inf') else "N/A"
            _save_checkpoint('best', current_loss=best_loss)
            print(f"   (PPL={ppl_str})")

    print("\n" + "=" * 80)
    print(" DISTILL TRAINING COMPLETE!")
    print(f"   Best Loss: {best_loss:.4f}")
    print(f"   Total Steps: {global_step:,}")
    print(f"   Total Samples: {samples_seen:,}")
    if epoch_times:
        avg_ep = sum(epoch_times) / len(epoch_times)
        print(f"   Avg Epoch Time: {avg_ep:.1f}s ({avg_ep/60:.1f}min)")
    print("=" * 80)
    loss_log_file.close()
    print(f"   Loss log saved to: {loss_log_path}")


if __name__ == '__main__':
    main()
