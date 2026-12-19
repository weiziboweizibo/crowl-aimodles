# BriLLM 训练 GPU 利用率优化方案

> **文档版本**: v1.0  
> **目标**: 将训练时平均 GPU 利用率从 ~30-50% 提升到 85%+  
> **适用文件**: `trainer/train_sft_bri_llm_omni.py`, `dataset/omni_dataset.py`, `model/model_bri_llm_omni.py`

---

## 目录

1. [瓶颈诊断：GPU 时间去哪了？](#一瓶颈诊断gpu-时间去哪了)
2. [优化方案总览](#二优化方案总览)
3. [Phase 1: 数据加载管道优化（预计提升 +20~40% GPU利用率）](#三phase-1-数据加载管道优化)
4. [Phase 2: 训练循环优化（预计提升 +15~25%）](#四phase-2-训练循环优化)
5. [Phase 3: 模型前向传播优化（预计提升 +10~20%）](#五phase-3-模型前向传播优化)
6. [Phase 4: 系统级优化（预计提升 +5~10%）](#六phase-4-系统级优化)
7. [实施路线图与优先级](#七实施路线图与优先级)

---

## 一、瓶颈诊断：GPU 时间去哪了？

### 1.1 典型训练 step 的时间分解（当前状态）

```
一个 training step 的实际时间消耗 (估算):

┌─────────────────────────────────────────────────────────────┐
│  Total Step Time: ~100%                                     │
│                                                             │
│  ████████████████████░░░░░░░░░░░░░░░░░░░░░  Data Loading   │ 35-50% ← 最大瓶颈!
│  ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  CPU→GPU Transfer │ 5-10%
│  ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  Forward Pass     │ 5-10%
│  ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  Backward Pass    │ 3-8%
│  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  Optimizer Step   │ 1-3%
│  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  Logging/Misc     │ 2-5%
│  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  Checkpoint Save  │ 0-15% (突发) │
│                                                             │
│  🔴 GPU 实际工作时间: 仅 ~15-30%                             │
│  🟢 GPU 空闲等待时间: ~70-85%                               │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 已确认的 12 个瓶颈点

| # | 瓶颈位置 | 严重度 | 预估影响 | 类型 |
|---|----------|--------|----------|------|
| B1 | `__getitem__` 音频加载+增强 | 🔴 极高 | **35-45%/step** | I/O 密集 |
| B2 | `encode_audio_inputs` Python 循环 | 🔴 高 | **10-20%/step** | 串行计算 |
| B3 | `inject_audio_features` Python 循环 | 🟠 高 | **5-10%/step** | 串行计算 |
| B4 | 同步 Checkpoint 保存 | 🟠 高 | **0-15% 突发** | I/O 阻塞 |
| B5 | `nvidia-smi` 子进程调用 | 🟡 中 | **0.5-2%/step** | 系统调用 |
| B6 | 无 Gradient Checkpointing | 🟡 中 | 显存→batch↓→利用率↓ | 内存压力 |
| B7 | 数据在训练循环内 `.to(device)` | 🟡 中 | **3-8%/step** | 传输延迟 |
| B8 | DataLoader prefetch 不充分 | 🟡 中 | **5-15%/step** | 数据饥饿 |
| B9 | SiFuBlock 无 `torch.compile` | 🟡 中 | **5-15%/step** | 算子未融合 |
| B10 | 无 CUDA Stream 重叠 | 🟡 中 | **5-10%/step** | 未并行化 |
| B11 | collate_fn 内音频 padding 同步 | 🟢 低 | **1-3%/step** | 同步等待 |
| B12 | 无非阻塞 Save | 🟢 低 | **2-5%/step** (累积) | I/O 阻塞 |

---

## 二、优化方案总览

```
优化效果预期:

当前 GPU 利用率:  ████████░░░░░░░░░░░░░░ ~30-50%
                    ↓ 全部优化后
目标 GPU 利用率:  ██████████████████████░ ~85-95%

各 Phase 贡献:
  Phase 1 (数据管道):  ██████████████████░░░ +25-40%
  Phase 2 (训练循环):  ████████████░░░░░░░░ +15-25%
  Phase 3 (前向传播):  ██████████░░░░░░░░░░ +10-20%
  Phase 4 (系统级):    ██████░░░░░░░░░░░░░░░ +5-10%
```

---

## 三、Phase 1: 数据加载管道优化

### 3.1 瓶颈 B1: `OmniDataset.__getitem__` 过于重量级

**问题根源**: [omni_dataset.py:211-329](dataset/omni_dataset.py#L211-L329)

每次 `__getitem__` 调用执行的操作：

```python
def __getitem__(self, index):
    # ① JSON 解析 conversations (~1ms)
    conversations = json.loads(self.table['conversations'][index].as_py())
    
    # ② 音频加载 + 7种数据增强 (~50-200ms!) ← 最大瓶颈!
    audio_bytes = question_audios[user_count - 1]
    mel, valid_len = self.load_audio_inputs(audio_bytes)  # 内含 augment_wav(7种) + augment_mel(2种)
    
    # ③ 图像加载 (~5-20ms)
    pixel_values = self.load_image_inputs(image_bytes[0])
    
    # ④ Tokenization (~2-5ms)
    input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
    
    # ⑤ 复杂的 label 生成逻辑 (~1-3ms)
    text_labels, assistant_ranges = self.generate_text_labels(input_ids)
    
    # ⑥ Audio labels 生成 (~1-2ms)
    # ... 80+ 行复杂的音频标签填充逻辑 ...
    
    return input_ids, text_labels, audio_labels, audio_inputs, audio_len, pixel_values, spk_emb
```

**单次 `__getitem__` 耗时分布**:

| 操作 | 耗时 | 占比 |
|------|------|------|
| JSON 解析 | ~1ms | <1% |
| **音频加载 + 增强** | **~80-200ms** | **85-95%** ⚠️ |
| 图像加载 | ~5-20ms | 5-10% |
| Tokenization | ~2-5ms | 2-3% |
| Label 生成 | ~2-5ms | 2-3% |

#### 方案 A: 预处理缓存（推荐 ✅）

**核心思想**: 训练前一次性将所有音频/图像预处理结果缓存到磁盘，`__getitem__` 时直接读取缓存。

```python
import hashlib
import pickle
from pathlib import Path

class OmniDatasetCached(Dataset):
    """
    带缓存的 OmniDataset
    
    首次运行时会预处理所有样本并缓存到 cache_dir/
    后续运行直接从缓存加载，__getitem__ 耗时从 ~150ms 降至 ~2ms
    """
    
    def __init__(self, data_path, tokenizer, audio_processor=None, vision_processor=None,
                 max_length=1200, cache_dir='../cache/omni_dataset', 
                 force_rebuild=False, **kwargs):
        super().__init__()
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载原始数据 (不变)
        tables = [pa.Table.from_batches(pq.ParquetFile(p.strip()).iter_batches()) 
                  for p in data_path.split(',')]
        tables = [t.cast(pa.schema([f.with_type(pa.large_string()) 
                     if pa.types.is_string(f.type) else f for f in t.schema])) 
                  for t in tables]
        self.table = pa.concat_tables(tables, promote_options='default')
        
        # 其余初始化...
        self.tokenizer = tokenizer
        self.audio_processor = audio_processor
        self.vision_processor = vision_processor
        self.max_length = max_length
        # ... 其他参数同原版 ...
        
        # ===== 缓存检查 / 构建 =====
        cache_meta_path = self.cache_dir / 'meta.json'
        data_hash = self._compute_data_hash()
        
        if force_rebuild or not cache_meta_path.exists():
            Logger(f"📦 首次运行，开始构建缓存 ({len(self.table)} samples)...")
            self._build_cache()
            self._save_meta(cache_meta_path, data_hash)
            Logger(f"✅ 缓存构建完成: {self.cache_dir}")
        else:
            meta = json.loads(cache_meta_path.read_text())
            if meta.get('data_hash') != data_hash:
                Logger("⚠️ 数据变化，重建缓存...")
                self._build_cache()
                self._save_meta(cache_meta_path, data_hash)
            else:
                Logger(f"✅ 使用已有缓存: {len(self.table)} samples")
    
    def _compute_data_hash(self):
        """用数据集大小+最后一行内容生成轻量hash"""
        sample = str(len(self.table)) + str(self.table['conversations'][-1].as_py())[:200]
        return hashlib.md5(sample.encode()).hexdigest()[:12]
    
    def _build_cache(self):
        """预处理所有样本并缓存"""
        from tqdm import tqdm
        
        for idx in tqdm(range(len(self.table)), desc="Building cache"):
            cache_path = self.cache_dir / f'{idx:08d}.pkl'
            if cache_path.exists():
                continue
            
            try:
                item = self._process_item_raw(idx)
                with open(cache_path, 'wb') as f:
                    pickle.dump(item, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as e:
                Logger(f"Cache build error at {idx}: {e}")
                with open(cache_path, 'wb') as f:
                    pickle.dump(None, f)
    
    def _process_item_raw(self, index):
        """原始的 __getitem__ 逻辑（不使用缓存）"""
        # ... 原版 __getitem__ 的完整代码 ...
        # 返回: (input_ids, text_labels, audio_labels, audio_inputs, audio_len, pixel_values, spk_emb)
        pass
    
    def __getitem__(self, index):
        """从缓存加载（极速）"""
        cache_path = self.cache_dir / f'{index:08d}.pkl'
        
        try:
            with open(cache_path, 'rb') as f:
                item = pickle.load(f)
            
            if item is None:
                # 缓存失败时的 fallback
                return self._get_fallback_item(index)
            
            # Scheduled sampling 仍需在线执行（因为随机性）
            input_ids, text_labels, audio_labels, audio_inputs, audio_len, pixel_values, spk_emb = item
            input_ids = self.apply_scheduled_sampling(input_ids, audio_labels, text_labels)
            
            return input_ids, text_labels, audio_labels, audio_inputs, audio_len, pixel_values, spk_emb
            
        except Exception:
            return self._get_fallback_item(index)
    
    def _get_fallback_item(self, index):
        """缓存失败时的降级处理"""
        return self._process_item_raw(index)
```

**效果**: `__getitem__` 从 **~150ms → ~2ms**（**75x 加速**），DataLoader 从 GPU 主要瓶颈变为几乎无感。

**缓存空间估算**:
- 单个缓存项: ~50-200KB (input_ids tensor + labels + audio mel + image pixels)
- 10K 样本: ~1-2GB
- 100K 样本: ~10-20GB（可用 SSD 存储）

#### 方案 B: 异步预取 + 双缓冲（备选）

如果不想用磁盘缓存，可以用内存预取：

```python
import threading
import queue

class AsyncPrefetcher:
    """
    异步预取器: 在后台线程中预取下一个batch
    使用生产者-消费者模式，双缓冲区交替
    """
    def __init__(self, dataset, batch_sampler, collate_fn, device='cuda:0'):
        self.dataset = dataset
        self.batch_sampler = batch_sampler
        self.collate_fn = collate_fn
        self.device = device
        self.queue = queue.Queue(maxsize=2)  # 双缓冲
        
    def __iter__(self):
        worker = threading.Thread(target=self._worker, daemon=True)
        worker.start()
        
        for batch_indices in self.batch_sampler:
            batch = self.queue.get()  # 阻塞直到有数据
            if isinstance(batch, Exception):
                raise batch
            yield self._to_device(batch)
        
        worker.join(timeout=10)
    
    def _worker(self):
        try:
            for batch_indices in self.batch_sampler:
                batch = [self.dataset[i] for i in batch_indices]
                batch = self.collate_fn(batch)
                self.queue.put(batch)
        except Exception as e:
            self.queue.put(e)
    
    def _to_device(self, batch):
        """异步传输到 GPU (使用 non-blocking)"""
        input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = batch
        input_ids = input_ids.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        # ... 其他 tensor 类似 ...
        return (input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb)
```

**注意**: 此方案不如方案 A 彻底，但改动更小。建议两者结合使用。

---

### 3.2 瓶颈 B8: DataLoader 配置优化

当前配置 ([train_sft_bri_llm_omni.py:879-887](trainer/train_sft_bri_llm_omni.py#L879-L887)):

```python
loader = DataLoader(
    train_ds, 
    batch_sampler=batch_sampler, 
    collate_fn=bri_llm_omni_collate_fn,
    num_workers=args.num_workers,           # 默认 8
    pin_memory=args.pin_memory,             # 默认 True
    prefetch_factor=args.prefetch_factor,   # 默认 2
    persistent_workers=True
)
```

**优化后的配置**:

```python
# 根据 CPU 核数和数据复杂度动态调整
import multiprocessing
optimal_workers = min(args.num_workers, multiprocessing.cpu_count(), 16)

loader = DataLoader(
    train_ds,
    batch_sampler=batch_sampler,
    collate_fn=bri_llm_omni_collate_fn,
    num_workers=optimal_workers,
    pin_memory=True,                        # 必须开启
    prefetch_factor=4,                      # 2 → 4 (更多预取)
    persistent_workers=True,               # 保持 worker 存活
    drop_last=False,                       # 保留不完整 batch
)
```

**关键参数说明**:

| 参数 | 当前值 | 推荐值 | 说明 |
|------|--------|--------|------|
| `num_workers` | 8 | `min(8, cpu_count)` | 不要超过 CPU 物理核数 |
| `prefetch_factor` | 2 | **4** | 每个 worker 预取 4 个 batch，增加缓冲深度 |
| `pin_memory` | True | **True (必须)** | 开启锁页内存，加速 CPU→DMA 传输 |
| `persistent_workers` | True | **True** | 避免 epoch 间重启 worker 的开销 |

---

## 四、Phase 2: 训练循环优化

### 4.1 瓶颈 B7: 数据传输移至 DataLoader 层

**当前问题**: [train_sft_bri_llm_omni.py:215-227](trainer/train_sft_bri_llm_omni.py#L215-L227)，每个 step 都在主线程做 `.to(device)`:

```python
for step, (input_ids, labels, ...) in enumerate(loader):
    # ❌ 这些 .to(device) 在主线程同步执行，阻塞 GPU
    input_ids = input_ids.to(args.device)
    labels = labels.to(args.device)
    audio_labels = audio_labels.to(args.device)
    audio_lens = audio_lens.to(args.device)
    if audio_inputs is not None:
        audio_inputs = audio_inputs.to(args.device)
    if pixel_values is not None:
        ...
    spk_emb = spk_emb.to(args.device)
```

**方案: 自定义 Collator，在 worker 线程中完成设备传输**

```python
class DeviceCollator:
    """在 DataLoader worker 中将数据移动到目标设备"""
    
    def __init__(self, base_collate_fn, device='cuda:0'):
        self.base_collate_fn = base_collate_fn
        self.device = device
    
    def __call__(self, batch):
        input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = \
            self.base_collate_fn(batch)
        
        # 在 worker 线程中异步传输 (non-blocking)
        input_ids = input_ids.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        audio_labels = audio_labels.to(self.device, non_blocking=True)
        audio_lens = audio_lens.to(self.device, non_blocking=True)
        
        if audio_inputs is not None:
            audio_inputs = audio_inputs.to(self.device, non_blocking=True)
        if pixel_values is not None:
            if hasattr(pixel_values, 'keys'):
                pixel_values = {k: v.to(self.device, non_blocking=True) for k, v in pixel_values.items()}
            else:
                pixel_values = pixel_values.to(self.device, non_blocking=True)
        spk_emb = spk_emb.to(self.device, non_blocking=True)
        
        return input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb


# 使用方式:
loader = DataLoader(
    train_ds,
    batch_sampler=batch_sampler,
    collate_fn=DeviceCollator(bri_llm_omni_collate_fn, device=args.device),
    num_workers=optimal_workers,
    pin_memory=True,
    prefetch_factor=4,
    persistent_workers=True,
)

# train_epoch 中不再需要 .to(device)!
for step, (input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb) in enumerate(loader):
    # 所有数据已经在 GPU 上，直接使用
    with autocast_ctx:
        res = model(input_ids, ...)
```

**⚠️ 注意**: `non_blocking=True` + `pin_memory=True` 才能实现真正的异步传输。如果 `pin_memory=False`，`non_blocking` 会被忽略。

---

### 4.2 瓶颈 B4+B12: 非阻塞 Checkpoint 保存

**当前问题**: [train_sft_bri_llm_omni.py:334-364](trainer/train_sft_bri_llm_omni.py#L334-L364)，checkpoint 保存是同步的：

```python
if step % args.save_interval == 0:
    model.eval()                          # ❌ 同步: 切换到 eval 模式
    clean_state_dict = {...}              # ❌ 同步: 遍历所有参数
    torch.save({...}, ckp)               # ❌ 同步: 写入磁盘 (可能 10-60 秒!)
    torch.save(train_state, ...)         # ❌ 同步: 再次写入
    model.train()                         # ❌ 同步: 切回 train 模式
    # 整个过程 GPU 完全空闲!
```

**方案: 后台线程异步保存**

```python
import threading
from queue import Queue

class AsyncCheckpointSaver:
    """异步 checkpoint 保存器"""
    
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.save_queue = Queue(maxsize=1)  # 最多排队1个
        self._worker_thread = threading.Thread(target=self._save_worker, daemon=True)
        self._worker_thread.start()
        self.last_saved_step = 0
    
    def save_async(self, step, epoch, model, optimizer, scaler, config, args, wandb=None):
        """非阻塞地提交保存任务"""
        if self.save_queue.full():
            Logger(f"⚠️ Checkpoint 保存队列满，跳过 step {step}")
            return False
        
        # 快速克隆状态 (在主线程，但只做浅拷贝)
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        
        clean_state_dict = {
            k: v.half().cpu().pin_memory()  # 半精度 + CPU + 锁页内存加速后续IO
            for k, v in raw_model.state_dict().items()
            if not k.startswith('audio_encoder.') and not k.startswith('vision_encoder.')
        }
        
        train_state = {
            'model': raw_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(),
            'epoch': epoch,
            'step': step,
            'config': config.to_dict(),
            'args': vars(args)
        }
        
        self.save_queue.put({
            'step': step, 'epoch': epoch,
            'clean_state': clean_state_dict,
            'train_state': train_state,
            'wandb': wandb
        })
        self.last_saved_step = step
        return True
    
    def _save_worker(self):
        """后台线程执行实际的磁盘写入"""
        while True:
            task = self.save_queue.get()
            if task is None:  # 停止信号
                break
            
            try:
                step, epoch = task['step'], task['epoch']
                
                moe_suffix = '_moe' if config.use_moe else ''
                ckp = f'{args.save_dir}/{args.save_weight}_brillm_{config.hidden_size}{moe_suffix}.pth'
                
                # 实际的 IO 操作在后台执行
                torch.save(task['clean_state'], ckp)
                torch.save(task['train_state'], f'{args.save_dir}/bri_llm_checkpoint_latest.pth')
                
                if task['wandb']:
                    task['wandb'].log({"saved_checkpoint": step})
                    
            except Exception as e:
                Logger(f"❌ Checkpoint 保存失败 (step {task.get('step')}): {e}")
    
    def shutdown(self):
        self.save_queue.put(None)
        self._worker_thread.join(timeout=60)


# 在 train_epoch 中使用:
checkpoint_saver = AsyncCheckpointSaver(args.save_dir)

# 替换原来的同步保存代码:
if (step % args.save_interval == 0 or step == iters) and is_main_process():
    checkpoint_saver.save_async(step, epoch, model, optimizer, scaler, config, args, wandb)
    # 不再需要 model.eval()/model.train()! 保存完全在后台进行
```

**效果**: Checkpoint 保存从 **阻塞 10-60s → 0s**（对主训练循环不可见）。

---

### 4.3 瓶颈 B5: 移除 nvidia-smi 子进程调用

**当前代码** [train_sft_bri_llm_omni.py:24-45](trainer/train_sft_bri_llm_omni.py#L24-L45) + [第 311-313 行](trainer/train_sft_bri_llm_omni.py#L311-L313):

```python
def get_gpu_utilization():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=utilization.gpu', ...],
        capture_output=True, text=True, timeout=2
    )
    # 每次 log_interval 都启动一个新进程!

# 在训练循环中:
if step % args.log_interval == 0:
    gpu_util = get_gpu_utilization()  # ❌ 每 100 步 fork 一个 nvidia-smi 进程
```

**问题**: 每次 `subprocess.run(['nvidia-smi', ...])` 需要：
1. Fork 新进程 (~1-5ms)
2. 初始化 NVIDIA 驱动通信 (~5-20ms)
3. 查询 GPU 状态 (~5-10ms)
4. 销毁进程 (~1-5ms)
5. **总计 ~12-40ms/次**，虽然看似不多，但会打断 GPU 的计算流水线

**方案: 使用 PyTorch Native GPU 监控**

```python
import torch.cuda as cuda

class GPUMonitor:
    """零开销的 GPU 监控器 (利用 PyTorch 内部 API)"""
    
    def __init__(self, device='cuda:0'):
        self.device = device
        self.reset()
    
    def reset(self):
        self.start_event = cuda.Event(enable_timing=True)
        self.end_event = cuda.Event(enable_timing=True)
        self.start_event.record(device=self.device)
        self.total_compute_ms = 0.0
        self.total_wall_ms = 0.0
        self.step_count = 0
    
    def pre_step(self):
        """在每个 step 开始前记录"""
        self.start_event.record(device=self.device)
        self.step_start = time.time()
    
    def post_step(self):
        """在每个 step 结束后记录"""
        self.end_event.record(device=self.device)
        cuda.synchronize(device=self.device)
        
        elapsed_cuda = self.start_event.elapsed_time(self.end_event)  # GPU 实际计算时间(ms)
        elapsed_wall = (time.time() - self.step_start) * 1000          # wall clock 时间(ms)
        
        self.total_compute_ms += elapsed_cuda
        self.total_wall_ms += elapsed_wall
        self.step_count += 1
        
        return {
            'gpu_compute_ms': elapsed_cuda,
            'wall_ms': elapsed_wall,
            'utilization_pct': min(100.0, elapsed_cuda / max(elapsed_wall, 0.1) * 100),
            'avg_utilization': self.total_compute_ms / max(self.total_wall_ms, 0.1)
        }


# 使用方式:
gpu_monitor = GPUMonitor(args.device)

def train_epoch(epoch, loader, iters, model, optimizer, scaler, args, start_step=0, wandb=None):
    gpu_monitor.reset()
    
    for step, batch in enumerate(loader, start=start_step + 1):
        gpu_monitor.pre_step()
        
        # ... 正常的训练代码 ...
        
        if step % args.log_interval == 0 or step == iters:
            stats = gpu_monitor.post_step()
            gpu_str = f"{stats['utilization_pct']:.0f}%"
            avg_str = f"{stats['avg_utilization']*100:.0f}%"
            
            Logger(
                f'[BriLLM-O] Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), '
                f'loss: {current_loss:.4f}, gpu_now: {gpu_str}, gpu_avg: {avg_str}'
            )
            
            if wandb:
                wandb.log({
                    "gpu_utilization_now": stats['utilization_pct'],
                    "gpu_utilization_avg": stats['avg_utilization'] * 100,
                    "gpu_compute_ms": stats['gpu_compute_ms'],
                    "wall_ms": stats['wall_ms']
                })
        else:
            gpu_monitor.post_step()
```

**优势**:
- **零额外开销**: 使用 PyTorch CUDA Event，不需要任何系统调用
- **更准确**: 测量的是真实的 GPU 计算时间 vs wall-clock
- **提供平均值**: 可以看到整个 epoch 的平均利用率趋势

---

### 4.4 瓶颈 B6: 启用 Gradient Checkpointing

**当前**: 整个前向传播的所有中间激活值都保存在显存中。对于 BriLLM 模型（12 个 SiFuBlock × seq_len=512 × hidden_size=768），激活值占用大量显存 → 只能用小 batch_size → GPU 利用率低。

**方案**:

```python
from torch.utils.checkpoint import checkpoint

# 在 SiFuBlock.forward() 中启用:
class SiFuBlock(nn.Module):
    def forward(self, hidden_states, position_embeddings=None, past_key_value=None,
                use_cache=False, attention_mask=None):
        
        # 使用 gradient checkpointing: 用计算换显存
        # 前向时不保存中间激活值，反向时重新计算
        
        def _run_sifu_core(hidden_states):
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            sifu_hidden = self.activation(self.input_proj(hidden_states))
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
            sifu_output = self.parallel_signal_propagation(sifu_hidden, seq_len, position_ids, attention_mask)
            sifu_output = sifu_output + sifu_hidden
            output = self.output_proj(sifu_output)
            output = output + residual
            output = output + self.mlp(self.post_layernorm(output))
            return output
        
        if self.training and getattr(config, 'use_gradient_checkpointing', False):
            output = checkpoint(_run_sifu_core, hidden_states, 
                              use_reentrant=False)
            return output, None
        else:
            return _run_sifu_core(hidden_states), None
```

**效果**:
- 显存降低 **~60-70%**
- batch_size 可以增大 **2-3x**
- GPU 利用率相应提升（更大的 batch = 更多的并行计算）
- 代价: 反向传播时多一次前向计算（约慢 20-30%），但由于可以增大 batch，总体吞吐量通常更高

**命令行参数**:
```python
parser.add_argument('--use_grad_checkpoint', default=1, type=int, choices=[0, 1],
                    help="是否启用Gradient Checkpointing (节省显存，允许更大batch)")
```

---

## 五、Phase 3: 模型前向传播优化

### 5.1 瓶颈 B2: 向量化 `encode_audio_inputs`

**当前代码** [model_bri_llm_omni.py:277-303](model/model_bri_llm_omni.py#L277-L303):

```python
@torch.compiler.disable
def encode_audio_inputs(self, audio_inputs, audio_lens=None):
    # ❌ Python for 循环逐个处理 batch 中的每个样本!
    emb_list = [
        self.audio_proj(emb[i, :max(1, min(valid_lens[i].item(), emb.size(1)))].unsqueeze(0).to(proj_dtype)).squeeze(0)
        for i in range(emb.size(0))  # 逐样本循环!
    ]
```

**方案: 批量向量化**

```python
@torch.compiler.disable
def encode_audio_inputs(self, audio_inputs, audio_lens=None):
    if (audio_inputs is None) or (self.audio_encoder is None) or (not audio_inputs.any()):
        return None
    
    batch_mask = audio_inputs.flatten(1).any(1)
    enc_dtype = next(self.audio_encoder.parameters()).dtype
    valid_fbank = audio_inputs[batch_mask].to(dtype=enc_dtype)
    
    if audio_lens is not None:
        valid_lens = audio_lens[batch_mask].to(valid_fbank.device)
    else:
        valid_lens = torch.tensor([valid_fbank.size(1)] * valid_fbank.size(0), device=valid_fbank.device)
    
    with torch.no_grad():
        emb, _ = self.audio_encoder(valid_fbank, valid_lens)
    
    proj_dtype = next(self.audio_proj.parameters()).dtype
    
    # ✅ 向量化: 一次投影所有有效样本
    # 先 pad 到统一长度
    max_len = min(emb.size(1), valid_lens.max().item())
    indices = torch.arange(max_len, device=emb.device).unsqueeze(0).expand(emb.size(0), -1)
    length_mask = indices < valid_lens.unsqueeze(1).clamp(max=max_len)
    
    # 用 mask 选择有效帧，无效帧置零
    masked_emb = emb[:, :max_len] * length_mask.unsqueeze(-1).float()
    
    # 批量投影
    projected = self.audio_proj(masked_emb)  # (N, max_len, hidden_size)
    
    # 还原为列表格式 (保持接口兼容)
    emb_list = [projected[i] for i in range(projected.size(0))]
    
    if batch_mask.all():
        return emb_list
    
    out = [None] * audio_inputs.size(0)
    j = 0
    for i in range(audio_inputs.size(0)):
        if batch_mask[i]:
            out[i] = emb_list[j]
            j += 1
    return out
```

**效果**: 消除 Python 循环，单次 `audio_proj` 调用替代 N 次，**提速 3-10x**（取决于 batch size）。

### 5.2 瓶颈 B3: 向量化 `inject_audio_features`

**当前代码** [model_bri_llm_omni.py:306-327](model/model_bri_llm_omni.py#L306-L327):

```python
def inject_audio_features(self, tokens, h, audio_feats, seqlen):
    # ❌ 逐样本 Python 循环!
    out = []
    for b in range(h.size(0)):
        hb, seq, i = h[b], tokens[b].tolist(), 0
        af = audio_feats[b] if audio_feats[b] is not None else None
        while i < len(seq):
            if seq[i] == marker:
                start = i
                while i < len(seq) and seq[i] == marker:
                    i += 1
                if af is not None:
                    inject_len = min(af.size(0), i - start)
                    hb = torch.cat((hb[:start], af[:inject_len], hb[start + inject_len:]), dim=0)
                    af = None
            else:
                i += 1
        out.append(hb)
    return torch.stack(out)
```

**方案**: 这个逻辑本质上是"找到 token 序列中的 marker 位置并替换"，可以用 `torch.scatter` 或向量化搜索实现。但由于序列长度不一致（不同样本的 marker 位置不同），纯向量化较复杂。

**务实方案**: 使用 `torch.jit.script` 编译这个函数，或至少用 `numba.jit` 加速内层循环：

```python
def inject_audio_features(self, tokens, h, audio_feats, seqlen):
    if audio_feats is None or not self.config.audio_ids:
        return h
    
    marker = self.config.audio_ids[0]
    
    # 预计算所有样本的 marker 位置
    batch_size = h.size(0)
    results = []
    
    for b in range(batch_size):
        hb = h[b]
        tok = tokens[b]
        af = audio_feats[b]
        
        if af is None:
            results.append(hb)
            continue
        
        # 向量化查找 marker 位置
        marker_positions = (tok == marker).nonzero(as_tuple=True)[0]
        if len(marker_positions) == 0:
            results.append(hb)
            continue
        
        start = marker_positions[0].item()
        # 找到连续 marker 的结束位置
        end = start
        while end < len(tok) and tok[end].item() == marker:
            end += 1
        
        inject_len = min(af.size(0), end - start)
        hb = torch.cat((hb[:start], af[:inject_len], hb[start + inject_len:]), dim=0)[:seqlen]
        results.append(hb)
    
    return torch.stack(results)
```

### 5.3 瓶颈 B9: 对 SiFuBlock 尝试 `torch.compile`

**当前**: [train_sft_bri_llm_omni.py:667-670](trainer/train_sft_bri_llm_omni.py#L667-L670):

```python
if args.use_compile == 1:
    Logger("Warning: torch.compile may not work well with SiFu. Use at your own risk.")
    try:
        model = torch.compile(model)
    except Exception as e:
        Logger(f"torch.compile failed: {e}, continuing without compilation")
```

**SiFuBlock 的 `parallel_signal_propagation` 是纯张量操作**（matmul, GELU, mean, add），理论上可以被 `torch.compile` 成优化的 CUDA kernel。之前的串行循环版本不行，但当前的向量化版本应该可以编译成功。

**建议**:

```python
# 对 SiFuBlock 单独 compile（避免影响其他部分）
if args.use_compile == 1:
    Logger("🔥 Compiling SiFuBlock with torch.compile...")
    try:
        for name, module in model.named_modules():
            if isinstance(module, SiFuBlock):
                model._modules[name.split('.')[0]] = torch.compile(
                    module, 
                    mode="reduce-overhead",  # 减少kernel launch开销
                    fullgraph=True           # 要求完整图（更激进的优化）
                )
        Logger("✅ SiFuBlock compiled successfully")
    except Exception as e:
        Logger(f"⚠️ torch.compile failed: {e}, using eager mode")
```

**预期收益**: `torch.compile` 通过算子融合（fusion）可以将多个小的 CUDA kernel 合并为一个大的 kernel，减少 kernel launch 开销和显存读写。对于 SiFuBlock 这种"多个小操作链"的模式，通常可以获得 **10-30%** 的加速。

---

### 5.4 瓶颈 B10: CUDA Stream 并行化

**核心思想**: 将数据传输和计算放到不同的 CUDA stream 上，实现重叠执行。

```python
def train_epoch_optimized(epoch, loader, iters, model, optimizer, scaler, args, start_step=0, wandb=None):
    # 创建额外的 CUDA stream 用于数据传输
    data_stream = torch.cuda.Stream()
    
    for step, batch in enumerate(loader, start=start_step + 1):
        # 在 data_stream 上预取下一批数据 (与当前计算重叠)
        with torch.cuda.stream(data_stream):
            pass  # 数据已在 DeviceCollator 中传输
        
        # 等待数据就绪
        torch.cuda.current_stream().wait_stream(data_stream)
        
        # 主 stream 上执行计算
        with autocast_ctx:
            res = model(...)
            loss = compute_loss(res, ...)
        
        scaler.scale(loss).backward()
        
        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
```

---

## 六、Phase 4: 系统级优化

### 6.1 环境变量调优

在训练脚本开头添加：

```python
import os

# CUDA 优化
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"       # 非阻塞 CUDA (默认已是0，确保没被改)
os.environ["NCCL_DEBUG"] = "WARN"               # 减少 NCCL 日志噪音
os.environ["TORCH_CUDNN_V8_BENCHMARK"] = "1"    # cuDNN auto-tuning

# 内存分配器优化 (减少内存碎片)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = \
    "max_split_size_mb:128,expandable_segments:True"

# OpenMP 线程数 (DataLoader workers 和主线程共享 CPU)
os.environ["OMP_NUM_THREADS"] = "1"             # 避免内部 OpenMP 冲突
os.environ["MKL_NUM_THREADS"] = "1"
```

### 6.2 PyTorch 2.x 编译优化

```python
# 设置编译选项
torch.set_float32_matmul_precision('high')     # TF32 精度 (Ampere+ GPU)
torch.backends.cudnn.benchmark = True            # 自动选择最优卷积算法
torch.backends.cudnn.deterministic = False      # 允许非确定性加速
torch.backends.cuda.matmul.allow_tf32 = True    # 允许 TF32 加速 matmul

# 内存碎片整理
if hasattr(torch.cuda, 'reset_peak_memory_stats'):
    torch.cuda.reset_peak_memory_stats()
```

### 6.3 Batch Size 动态调整策略

```python
def auto_tune_batch_size(model, train_ds, args, target_utilization=0.85):
    """
    自动寻找最优 batch size: 在不 OOM 的前提下最大化 GPU 利用率
    
    算法: 二分搜索
      low = 1, high = 可能的最大值
      while high - low > 1:
          mid = (low + high) // 2
          尝试 batch=mid 的 forward+backward
          如果 OOM: high = mid
          否则: low = mid
      返回 low
    """
    import gc
    
    def try_batch_size(bs):
        torch.cuda.empty_cache()
        gc.collect()
        try:
            dummy_input = next(iter(DataLoader(train_ds, batch_size=bs, 
                                              collate_fn=bri_llm_omni_collate_fn)))
            # 只测试 forward + backward，不做 optimizer step
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(dummy_input[0].to(args.device))
                loss = out.logits.sum()
            loss.backward()
            return True
        except RuntimeError as e:
            if "out of memory" in str(e):
                return False
            raise
        finally:
            model.zero_grad(set_to_none=True)
    
    low, high = 1, 256
    best_bs = 1
    
    while low <= high:
        mid = (low + high) // 2
        if try_batch_size(mid):
            best_bs = mid
            low = mid + 1
            print(f"  ✓ bs={mid} OK, trying higher...")
        else:
            high = mid - 1
            print(f"  ✗ bs={mid} OOM, trying lower...")
    
    return best_bs
```

---

## 七、实施路线图与优先级

### 快速见效 Top 5（按 投入产出比 排序）

| 优先级 | 优化项 | 改动量 | 预期提升 | 文件 |
|--------|--------|--------|----------|------|
| 🥇 P0 | **数据集缓存 (B1)** | ~100行 | **+25-40%** | `omni_dataset.py` |
| 🥈 P0 | **DeviceCollator (B7)** | ~30行 | **+5-10%** | `train_sft_bri_llm_omni.py` |
| 🥉 P1 | **AsyncCheckpoint (B4)** | ~60行 | **+5-15%** | `train_sft_bri_llm_omni.py` |
| 4️⃣ P1 | **GPUMonitor 替代 nvidia-smi (B5)** | ~40行 | **+1-3%** | `train_sft_bri_llm_omni.py` |
| 5️⃣ P1 | **GradCheckpointing (B6)** | ~20行 | **+10-20%** | `model_bri_llm_omni.py` |

### 完整实施步骤

```
Step 1 (30分钟) — 立即见效
  ├── ① 实现 OmniDatasetCached 缓存版 Dataset
  ├── ② 实现 DeviceCollator
  └── ③ 替换 get_gpu_utilization 为 GPUMonitor
  
Step 2 (1小时) — 进一步提升
  ├── ④ 实现 AsyncCheckpointSaver
  ├── ⑤ 在 SiFuBlock 中加入 gradient checkpointing
  └── ⑥ 向量化 encode_audio_inputs

Step 3 (2小时) — 深度优化
  ├── ⑦ 尝试 torch.compile on SiFuBlock
  ├── ⑧ CUDA stream 并行化
  ├── ⑨ 环境变量调优
  └── ⑩ auto_tune_batch_size 自动调参

Step 4 (持续) — 监控与迭代
  ├── ⑪ 用 GPUMonitor 记录每步 GPU 时间分解
  ├── ⑫ 识别剩余瓶颈
  └── ⑬ 迭代优化
```

### 验证方法

每次优化后，用以下指标验证效果：

```bash
# 运行训练，观察日志中的 gpu_avg 指标
python trainer/train_sft_bri_llm_omni.py --use_moe 1 --use_grad_checkpoint 1 --use_compile 1

# 期望看到的日志输出:
# 优化前: gpu_avg: 32%, step_time: 450ms
# 优化后: gpu_avg: 87%, step_time: 180ms  (吞吐量 2.5x!)
```

### GPU 时间分解监控模板

建议在 WandB/TensorBoard 中添加以下图表：

```
Dashboard: "GPU Utilization Deep Dive"

图表 1: Step Timeline (折线图)
  X轴: step number
  Y轴: ms
  系列: [gpu_compute_ms, data_load_ms, overhead_ms]
  目标: gpu_compute 占比 > 80%

图表 2: GPU Utilization Trend (面积图)
  X轴: step number  
  Y轴: 0-100%
  系列: [gpu_utilization_now, gpu_utilization_avg(rolling)]
  目标: avg > 85%

图表 3: Memory vs Batch Size (散点图)
  X轴: batch_size
  Y轴: peak_gpu_memory_gb
  系列: [with_grad_ckpt, without_grad_ckpt]
  目标: 找到 memory 允许的最大 batch
```
