#!/usr/bin/env python3
"""
Train a 16K (16384) BPE Tokenizer from scratch on the v42 dataset.

Uses tokenizers library (Rust-based) for fast BPE training.
Streams text from all parquet files - memory efficient.

Output: saves to /REDACTED_HOME/minimind-o-master/model/ (replaces old 6400 vocab tokenizer)
"""

import os
import sys
import time

DATA_DIR = 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/'
OUTPUT_DIR = '/REDACTED_HOME/minimind-o-master/model/'
VOCAB_SIZE = 16000  # 16K
MIN_TEXT_LENGTH = 32   # Skip very short texts
SAMPLES_FOR_TRAINING = 50_000_000  # ~5000万条文本用于训练tokenizer（足够覆盖多样性）

# Files to skip (no text content or invalid)
SKIP_FILES = {'code.parquet', 'wikipedia.parquet'}

# Column name mapping
COLUMN_MAP = {
    # code.parquet has no text column, skipped anyway
}

def get_text_column(filepath):
    basename = os.path.basename(filepath)
    return COLUMN_MAP.get(basename, 'text')

def iter_texts(data_dir, max_samples=None):
    """Generator: yields text strings from all parquet files"""
    import pyarrow.parquet as pq
    
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.parquet') and f not in SKIP_FILES])
    
    count = 0
    for fname in files:
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath) or os.path.getsize(fpath) < 1024:
            continue
        
        print(f"  Reading: {fname} ({os.path.getsize(fpath)/(1024**3):.1f} GB)...")
        
        try:
            pf = pq.ParquetFile(fpath)
            column = get_text_column(fpath)
            
            schema_names = pf.schema_arrow.names
            if column not in schema_names:
                candidates = [c for c in schema_names if c in ('text', 'code', 'content')]
                column = candidates[0] if candidates else None
            
            if column is None:
                print(f"    Skipping (no text column)")
                continue
            
            # Try with columns filter, fallback to no filter
            try:
                batch_iter = pf.iter_batches(batch_size=8192, columns=[column])
            except Exception:
                batch_iter = pf.iter_batches(batch_size=8192)
            
            for batch in batch_iter:
                df = batch.to_pandas()
                if column not in df.columns:
                    continue
                for text in df[column]:
                    if text is None:
                        continue
                    s = str(text).strip()
                    if len(s) >= MIN_TEXT_LENGTH:
                        yield s
                        count += 1
                        if max_samples and count >= max_samples:
                            print(f"  Reached {max_samples:,} samples, stopping.")
                            return
            
            print(f"    Collected {count:,} texts so far from this file")
            
        except Exception as e:
            print(f"    Error reading {fname}: {e}")
    
    print(f"\nTotal texts collected: {count:,}")


def train_bpe_tokenizer(text_iterator, vocab_size=16000):
    """Train BPE tokenizer using the tokenizers library"""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    
    print(f"\n{'='*60}")
    print(f" Training BPE Tokenizer")
    print(f" Vocab size: {vocab_size}")
    print(f"{'='*60}")
    
    # Initialize BPE tokenizer
    tokenizer = Tokenizer(models.BPE())
    
    # Pre-tokenizer: use ByteLevel for good multilingual support (like GPT-2/Qwen style)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    # Decoder
    tokenizer.decoder = decoders.ByteLevel()
    
    # Special tokens
    special_tokens = ["<pad>", "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<newline>"]
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    
    print("\nStarting training (this may take a while)...")
    t0 = time.time()
    
    tokenizer.train_from_iterator(text_iterator, trainer=trainer, length=SAMPLES_FOR_TRAINING)
    
    elapsed = time.time() - t0
    print(f"\nTraining completed in {elapsed:.1f}s ({elapsed/60:.1f}min)")
    
    # Enable padding
    tokenizer.enable_padding(direction='right', pad_id=0, pad_token="<pad>")
    
    # Set EOS
    eos_token_id = tokenizer.token_to_id("</s>")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
    print(f"PAD token ID: 0 (<pad>)")
    print(f"EOS token ID: {eos_token_id} (</s>)")
    print(f"UNK token ID: {tokenizer.token_to_id('<unk>')}")
    
    return tokenizer


def main():
    print("=" * 60)
    print(" 16K BPE Tokenizer Trainer for BriLLM v5.2")
    print("=" * 60)
    
    # Check data directory
    if not os.path.isdir(DATA_DIR):
        print(f"ERROR: Data directory not found: {DATA_DIR}")
        sys.exit(1)
    
    # Check output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Phase 1: Train tokenizer
    print(f"\n[Phase 1] Training BPE tokenizer on dataset...")
    print(f"  Data dir: {DATA_DIR}")
    print(f"  Target vocab: {VOCAB_SIZE}")
    print(f"  Max samples: {SAMPLES_FOR_TRAINING:,}")
    
    def text_gen():
        yield from iter_texts(DATA_DIR, max_samples=SAMPLES_FOR_TRAINING)
    
    tokenizer = train_bpe_tokenizer(text_gen(), vocab_size=VOCAB_SIZE)
    
    # Phase 2: Save
    print(f"\n[Phase 2] Saving tokenizer to {OUTPUT_DIR}...")
    
    # Save as JSON (tokenizers format)
    tokenizer.save(os.path.join(OUTPUT_DIR, "tokenizer.json"))
    
    # Also save in HuggingFace format for compatibility
    fast_tokenizer = __import__("transformers", fromlist=["PreTrainedTokenizerFast"]).PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(OUTPUT_DIR, "tokenizer.json"),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        padding_side="right",
        truncation_side="right",
    )
    fast_tokenizer.save_pretrained(OUTPUT_DIR)
    
    # Save config
    import json
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "model_max_length": 8192,
        "vocab_size": VOCAB_SIZE,
        "trained_on": "v42_train_521gb",
        "training_samples": SAMPLES_FOR_TRAINING,
    }
    with open(os.path.join(OUTPUT_DIR, "tokenizer_config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\nSaved!")
    print(f"  {os.path.join(OUTPUT_DIR, 'tokenizer.json')}")
    print(f"  {os.path.join(OUTPUT_DIR, 'tokenizer_config.json')}")
    
    # Quick test
    print(f"\n[Verification] Testing new tokenizer...")
    test_texts = [
        "Hello, world! This is a test.",
        "你好，世界！这是一个测试。",
        "def hello():\n    print('Hello World')",
        "The quick brown fox jumps over the lazy dog.",
        "机器学习是人工智能的一个子集。",
    ]
    
    for t in test_texts:
        enc = tokenizer.encode(t)
        dec = tokenizer.decode(enc)
        print(f"  Input:  {t[:50]}...")
        print(f"  Tokens: {len(enc)} -> {enc[:10]}...")
        print(f"  Roundtrip: {dec[:50]}...")
        print()
    
    print("=" * 60)
    print(" DONE! New 16K tokenizer ready.")
    print("=" * 60)


if __name__ == '__main__':
    main()
