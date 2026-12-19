#!/usr/bin/env python3
"""
BriLLM v5.1 Segmented Adaptive Loop - Test Training Script
"""

import os, sys, time, argparse
from datetime import datetime

os.environ['OMP_NUM_THREADS'] = '16'
os.environ['MKL_NUM_THREADS'] = '16'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class TestDataset(Dataset):
    def __init__(self, vocab_size=6400, max_len=350, num_samples=100):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.num_samples = num_samples
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        input_ids = torch.randint(1, self.vocab_size, (9, self.max_len))
        labels = torch.randint(1, self.vocab_size, (self.max_len,))
        return input_ids, labels


def collate_fn(batch):
    ids_list = [item[0] for item in batch]
    labs_list = [item[1] for item in batch]
    
    B = len(ids_list)
    max_S = max(x.size(-1) for x in ids_list)
    
    p_ids = torch.zeros(B, 9, max_S, dtype=torch.long)
    p_labs = torch.zeros(B, max_S, dtype=torch.long)
    
    for i in range(B):
        S = min(ids_list[i].size(-1), max_S)
        ch = min(ids_list[i].size(0), 9)
        p_ids[i, :ch, :S] = ids_list[i][:ch, :S]
        
        L = min(labs_list[i].size(-1), max_S)
        p_labs[i, :L] = labs_list[i][:L]
    
    return {'input_ids': p_ids, 'labels': p_labs}


def train(args):
    device = torch.device('cpu')
    
    log(f"\n{'='*80}")
    log(f" BriLLM v5.1 SEGMENTED ADAPTIVE LOOP - TEST MODE")
    log(f"    Mode: CPU FP32 (No DDP)")
    log(f"    Precision: FP32")
    log(f"    Architecture: 8 Segments + 7 Pass-throughs + Final")
    log(f"    Segment T_max: [128, 32, 64, 32, 64, 32, 64, 128]")
    log(f"{'='*80}\n")
    
    ds = TestDataset(vocab_size=args.vocab, max_len=args.max_len, num_samples=100)
    loader = DataLoader(ds, batch_size=args.bs, num_workers=args.num_workers, 
                       collate_fn=collate_fn, drop_last=True)
    
    log(f"Dataset: {len(ds)} samples | Batches: {len(loader)}")
    
    from model.model_v51_segmented import (
        MiniMindDSBriLLMOmniV51_SegmentedLoop, BriCTMV51Config
    )
    
    cfg = BriCTMV51Config(
        vocab_size=args.vocab,
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        audio_vocab_size=args.audio_vocab,
        enable_segmented_loop=True,
        enable_global_coordinator=False,
    )
    
    log(f"\nBuilding v5.1 Segmented Model...")
    t0 = time.time()
    
    model = MiniMindDSBriLLMOmniV51_SegmentedLoop(cfg).to(device)
    
    log(f"Model built in {time.time()-t0:.1f}s")
    log(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=0.01)
    
    log(f"\n{'='*80}")
    log(" Starting Training...")
    log("=" * 80)
    
    step = 0
    t_start = time.time()
    
    for ep in range(args.epochs):
        log(f"\n--- Epoch {ep+1}/{args.epochs} ---")
        
        model.train()
        loss_sum, n = 0.0, 0
        
        for bi, batch in enumerate(loader):
            ids = batch['input_ids'].to(device)
            labs = batch['labels'].to(device)
            
            out = model(ids, labels=labs)
            
            loss = out['loss']
            if loss is None:
                continue
            
            opt.zero_grad()
            loss.backward()
            
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            
            loss_sum += loss.item()
            n += 1
            step += 1
            
            if step % args.log_every == 0:
                avg = loss_sum / n
                
                try:
                    import psutil
                    mem_gb = psutil.Process(os.getpid()).memory_info().rss / 1024**3
                except:
                    mem_gb = 0
                
                log(f"[v5.1-Seg] Ep:{ep+1}({step}) "
                   f"loss:{avg:.4f} "
                   f"mem:{mem_gb:.1f}GB")
        
        if n > 0:
            log(f"\nEpoch {ep+1}: Avg Loss = {loss_sum/n:.4f}")
    
    log(f"\n{'='*80}")
    log(f" Training Complete! Time: {(time.time()-t_start)/60:.1f}m")
    log("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_len', type=int, default=350)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--hidden', type=int, default=896)
    parser.add_argument('--intermediate', type=int, default=4864)
    parser.add_argument('--audio_vocab', type=int, default=1025)
    parser.add_argument('--bs', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--log_every', type=int, default=5)
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f" BriLLM v5.1 SEGMENTED ADAPTIVE LOOP - TEST")
    print(f"   Mode: CPU FP32 | BS={args.bs}")
    print(f"{'='*80}\n")
    
    train(args)