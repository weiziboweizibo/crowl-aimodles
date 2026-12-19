#!/usr/bin/env python3
"""
Fast 16K BPE Tokenizer Trainer - Optimized version

Changes from v1:
- Reduced samples: 5M (sufficient for high-quality 16K BPE)
- Only reads largest 3 files (fineweb_edu + c4_clean + pile_dedup = ~135GB)
- Pre-extracts text to temp file first, then trains (avoids Python generator bottleneck)
- Uses multiprocessing for text extraction
"""

import os
import sys
import time
import subprocess

DATA_DIR = 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/'
OUTPUT_DIR = '/REDACTED_HOME/minimind-o-master/model/'
VOCAB_SIZE = 16000
MIN_TEXT_LENGTH = 32
MAX_SAMPLES = 5_000_000  # 500万 - enough for excellent 16K BPE

# Only read the 3 largest/most diverse files
TRAIN_FILES = ['fineweb_edu.parquet', 'c4_clean.parquet', 'pile_dedup.parquet']

def extract_texts_fast(data_dir, output_file, max_samples):
    """Extract texts to a plain text file using awk-like approach for speed"""
    print(f"[1/2] Extracting texts to temp file...")
    t0 = time.time()
    
    import pyarrow.parquet as pq
    
    count = 0
    with open(output_file, 'w', encoding='utf-8', buffering=1024*1024*64) as fout:
        for fname in TRAIN_FILES:
            if count >= max_samples:
                break
            fpath = os.path.join(data_dir, fname)
            if not os.path.isfile(fpath):
                continue
            
            sz_gb = os.path.getsize(fpath) / (1024**3)
            print(f"  Reading {fname} ({sz_gb:.1f} GB)...")
            
            try:
                pf = pq.ParquetFile(fpath)
                # Read in larger batches for speed
                for batch in pf.iter_batches(batch_size=16384, columns=['text']):
                    if count >= max_samples:
                        break
                    df = batch.to_pandas()
                    for text in df['text']:
                        if count >= max_samples:
                            break
                        if text is not None:
                            s = str(text).strip()
                            if len(s) >= MIN_TEXT_LENGTH:
                                fout.write(s + '\n')
                                count += 1
                                if count % 500000 == 0:
                                    print(f"    ... {count:,} texts extracted")
            except Exception as e:
                print(f"    Error: {e}")
    
    elapsed = time.time() - t0
    size_mb = os.path.getsize(output_file) / (1024*1024)
    print(f"  Done! {count:,} texts in {elapsed:.1f}s ({size_mb:.0f} MB)")
    return count

def train_tokenizer_fast(text_file, vocab_size, output_dir):
    """Train BPE tokenizer from pre-extracted text file"""
    print(f"\n[2/2] Training BPE tokenizer (vocab={vocab_size})...")
    t0 = time.time()
    
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    special_tokens = ["<pad>", "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<newline>"]
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    
    # Use files() method - much faster than iterator for large files
    tokenizer.train(files=[text_file], trainer=trainer)
    
    elapsed = time.time() - t0
    print(f"  Training done in {elapsed:.1f}s")
    
    # Enable padding
    tokenizer.enable_padding(direction='right', pad_id=0, pad_token="<pad>")
    
    print(f"  Final vocab size: {tokenizer.get_vocab_size()}")
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save(os.path.join(output_dir, "tokenizer.json"))
    
    # Save HF format
    from transformers import PreTrainedTokenizerFast
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(output_dir, "tokenizer.json"),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        padding_side="right",
        truncation_side="right",
    )
    fast_tok.save_pretrained(output_dir)
    
    # Update config
    import json
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "model_max_length": 8192,
        "vocab_size": vocab_size,
        "trained_on": "v42_train_521gb",
        "training_samples": MAX_SAMPLES,
    }
    with open(os.path.join(output_dir, "tokenizer_config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    return tokenizer

def verify(tokenizer):
    """Quick verification"""
    print("\n[Verify] Testing new tokenizer:")
    tests = [
        "Hello, world!",
        "你好世界",
        "def foo(x): return x+1",
        "The quick brown fox jumps over the lazy dog.",
        "机器学习是人工智能的核心技术。",
    ]
    for t in tests:
        enc = tokenizer.encode(t)
        dec = tokenizer.decode(enc)
        ok = "OK" if dec.strip() == t.strip() else "MISMATCH"
        print(f"  [{ok}] {t[:40]:<40s} -> {len(enc)} tokens")

def main():
    print("=" * 60)
    print(" Fast 16K BPE Tokenizer Trainer v2")
    print(f" Vocab: {VOCAB_SIZE} | Samples: {MAX_SAMPLES:,}")
    print("=" * 60)
    
    tmp_file = '/tmp/tokenizer_train_texts.txt'
    
    # Step 1: Extract texts
    n = extract_texts_fast(DATA_DIR, tmp_file, MAX_SAMPLES)
    
    # Step 2: Train tokenizer
    tok = train_tokenizer_fast(tmp_file, VOCAB_SIZE, OUTPUT_DIR)
    
    # Cleanup temp file
    os.remove(tmp_file)
    print(f"\n Cleaned up temp file")
    
    # Verify
    verify(tok)
    
    print("\n" + "=" * 60)
    print(" DONE! New 16K tokenizer saved to", OUTPUT_DIR)
    print("=" * 60)

if __name__ == '__main__':
    main()
