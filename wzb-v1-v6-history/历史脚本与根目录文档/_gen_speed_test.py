#!/usr/bin/env python3
"""Quick test: How fast is Qwen3.6-35B-A3B on this CPU?"""
import os, sys, time, torch

os.chdir('/REDACTED_HOME/minimind-o-master')

MODEL_PATH = "/REDACTED_HOME/minimind-o-master/models/Qwen/Qwen3___6-35B-A3b"

print("=" * 60)
print(" Qwen3.6-35B-A3B CPU Generation Speed Test")
print(f" Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f" PyTorch: {torch.__version__}")
print("=" * 60)

t0 = time.time()
print("\n[1] Loading tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
print(f"    Done in {time.time()-t0:.1f}s")

t1 = time.time()
print("\n[2] Loading model (CPU)...")
from transformers import AutoModelForCausalLM
torch.set_num_threads(96)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="cpu",
    trust_remote_code=True,
    low_cpu_mem_usage=True,
)
model.eval()
param_b = sum(p.numel() for p in model.parameters()) / 1e9
print(f"    Done in {time.time()-t1:.1f}s | Params: {param_b:.1f}B | Threads: {torch.get_num_threads()}")

# Test with a short prompt and small max_new_tokens
test_prompts = [
    "你好，请简短介绍一下自己。",
    "What is 2+2? Answer briefly.",
]

for i, prompt in enumerate(test_prompts):
    print(f"\n[3.{i+1}] Testing generation: '{prompt[:40]}...'")
    
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    input_len = inputs.input_ids.shape[1]
    print(f"    Input tokens: {input_len}")
    
    # Test with only 32 tokens first (quick test)
    t_gen = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_time = time.time() - t_gen
    
    response_ids = outputs[0][input_len:]
    response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    
    tokens_per_sec = len(response_ids) / gen_time if gen_time > 0 else 0
    
    print(f"    Generated {len(response_ids)} tokens in {gen_time:.1f}s")
    print(f"    Speed: {tokens_per_sec:.2f} tokens/sec")
    print(f"    Response: {response[:100]}...")
    
    # Estimate for 512 tokens
    est_512 = 512 / tokens_per_sec if tokens_per_sec > 0 else float('inf')
    est_sample = (input_len + 512) / tokens_per_sec if tokens_per_sec > 0 else float('inf')
    print(f"    Estimated 512 tokens: {est_512/60:.1f} min")
    print(f"    Estimated per sample (prompt+512): {est_sample/60:.1f} min")

print(f"\n{'='*60}")
total_time = time.time() - t0
print(f" Total test time: {total_time:.1f}s ({total_time/60:.1f}min)")
print("=" * 60)
