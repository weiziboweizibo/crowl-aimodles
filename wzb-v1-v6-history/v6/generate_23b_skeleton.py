#!/usr/bin/env python3
"""
生成 BriLLM v5.2 23B Skeleton Checkpoint (无模型类依赖版)
内存需求: < 200MB
"""

import sys, os, time
from pathlib import Path

# 只需要 torch（不导入任何模型类）
import torch

BASE_DIR = Path(__file__).parent

# ============================================================
# v5.2 原版 23B 配置常量
# ============================================================
H = 896          # hidden_size (原始)
I = 4864         # intermediate_size
V = 6400         # vocab_size
AV = 1025        # audio_vocab
AM = 100         # audio_mel_bins
NH = 32          # num_attention_heads
NKV = 8          # num_key_value_heads (GQA)
NE = 16          # MoE experts
D_head = H // NH
D_kv = H // NKV
LP = 1           # prelude layers
LT = 127         # talker layers
TOTAL_L = LP + LT  # 128

SEGMENTS = [
    ('A',  2,  9,   32),
    ('B', 18, 25,   24),
    ('C', 34, 41,  256),  # ⭐ 主工作段
    ('D', 50, 57,   16),
    ('E', 66, 73,   16),
    ('F', 82, 89,   48),
    ('G', 98,105,   32),
    ('H',114,121,  120),
]

PASS_THROUGHS = [
    ('Pass-1', 10, 17), ('Pass-2', 26, 33), ('Pass-3', 42, 49),
    ('Pass-4', 58, 65), ('Pass-5', 74, 81), ('Pass-6', 89, 97),
    ('Final', 122,128),
]

T_TOTAL = sum(s[3] for s in SEGMENTS)  # = 544


def dummy(shape):
    """创建极小占位 tensor（固定 2×2，不随 shape 增长）"""
    return torch.zeros(2, 2)


def build_state_dict():
    """构建完整骨架 state_dict"""
    sd = {}
    count = 0

    def add(k, shape):
        nonlocal count
        sd[k] = dummy(shape)
        count += 1

    # Embedding
    add('token_embedding.weight', (V, H))
    add('audio_embedding.mel_embed.weight', (AV, AM))
    add('position.rope.freqs_cos', (TOTAL_L + 512, H))
    add('position.rope.freqs_sin', (TOTAL_L + 512, H))

    # Prelude (Layer 0)
    for i in range(LP):
        p = f'prelude.layers.{i}'
        add(f'{p}.norm_attn.weight', (H,))
        add(f'{p}.q_proj.weight', (H, H + NKV * D_kv * 2))
        add(f'{p}.o_proj.weight', (H, H))
        add(f'{p}.router.gate.weight', (H, NE))
        add(f'{p}.shared_expert.up_proj.weight', (H, I))
        add(f'{p}.shared_expert.down_proj.weight', (I, H))
        add(f'{p}.norm_ffn.weight', (H,))

    # Segments A-H
    for sname, start, end, max_loops in SEGMENTS:
        spfx = f'segments.{sname}'
        n_layers = end - start + 1  # 每段 8 层

        for li in range(start, end + 1):
            lpfx = f'{spfx}.layer_blocks.{li}'
            add(f'{lpfx}.norm_attn.weight', (H,))
            add(f'{lpfx}.q_proj.weight', (H, H + NKV * D_kv * 2))
            add(f'{lpfx}.o_proj.weight', (H, H))
            add(f'{lpfx}.router.gate.weight', (H, NE))
            add(f'{lpfx}.shared_expert.up_proj.weight', (H, I))
            add(f'{lpfx}.shared_expert.down_proj.weight', (I, H))
            add(f'{lpfx}.norm_ffn.weight', (H,))
            for ei in range(NE):
                epfx = f'{lpfx}.experts.{ei}'
                add(f'{epfx}.up_proj.weight', (H, I))
                add(f'{epfx}.down_proj.weight', (I, H))

        # ADC 控制器
        apfx = f'{spfx}.segment_adc'
        add(f'{apfx}.complexity_net.0.weight', (H, 64))
        add(f'{apfx}.complexity_net.2.weight', (64,))
        add(f'{apfx}.confidence_net.0.weight', (64, 32))
        add(f'{apfx}.confidence_net.2.weight', (32,))
        add(f'{apfx}.confidence_out.weight', (32, 1))
        add(f'{apfx}.continuity_net.0.weight', (H, 64))
        add(f'{apfx}.continuity_net.2.weight', (64,))
        add(f'{apfx}.loop_counter', (1,))

        # 循环门控
        add(f'{spfx}.hidden_to_loop.weight', (H, H))
        add(f'{spfx}.loop_to_hidden.weight', (H, H))
        add(f'{spfx}.loop_state_gate.weight', (H, H))
        add(f'{spfx}.preloop_proj.weight', (H, H))
        add(f'{spfx}.loop_state', (1, H))

        # 聚合器
        agg_in = H * (n_layers + 3)
        aggpfx = f'{spfx}.segment_aggregator'
        add(f'{aggpfx}.alpha.weight', (agg_in, H))
        add(f'{aggpfx}.beta.weight', (agg_in, H))

        # 桥接接收器
        add(f'{spfx}.bridge_receiver.weight', (H, H))
        add(f'{spfx}.bridge_receiver.bias', (H,))

    # Pass-throughs
    for pname, start, end in PASS_THROUGHS:
        ppfx = f'pass_throughs.{pname}'
        for li in range(start, end + 1):
            lpfx = f'{ppfx}.{li}'
            add(f'{lpfx}.norm_attn.weight', (H,))
            add(f'{lpfx}.q_proj.weight', (H, H + NKV * D_kv * 2))
            add(f'{lpfx}.o_proj.weight', (H, H))
            add(f'{lpfx}.router.gate.weight', (H, NE))
            add(f'{lpfx}.shared_expert.up_proj.weight', (H, I))
            add(f'{lpfx}.shared_expert.down_proj.weight', (I, H))
            add(f'{lpfx}.norm_ffn.weight', (H,))
            for ei in range(NE):
                epfx = f'{lpfx}.experts.{ei}'
                add(f'{epfx}.up_proj.weight', (H, I))
                add(f'{epfx}.down_proj.weight', (I, H))

    # LM Head
    add('lm_head.text.weight', (V, H))
    add('lm_head.text.bias', (V,))
    add('lm_head.audio.weight', (AV, H))
    add('lm_head.audio.bias', (AV,))

    return sd, count


# ==================== 主流程 ====================
print("=" * 60)
print("  BriLLM v5.2 — 23B Skeleton Checkpoint")
print("  骨架模式: 仅结构，<200MB 内存")
print("=" * 60)

t0 = time.time()

print(f"\n[1/2] 构建 23B 骨架 state_dict...")
sd, key_count = build_state_dict()

skeleton_mb = sum(v.numel() * v.element_size() for v in sd.values()) / (1024**2)

# 精确计算真实参数量（分步计算避免 sum 嵌套问题）
p_embed = V * H + AV * AM + (TOTAL_L + 512) * H * 2  # embedding + rope
p_prelude = LP * (H + H*(H+NKV*D_kv*2) + H*H + H*NE + H*I + I*H + H)
p_segments = 0
for _, start, end, _ in SEGMENTS:
    nl = end - start + 1
    p_seg_body = nl * (H + H*(H+NKV*D_kv*2) + H*H + H*NE + H*I + I*H + H + NE*(H*I+I*H))
    p_adc = H*64 + 64 + 64*32 + 32 + 32 + H*64 + 64 + 1
    p_gates = H*H*4 + H
    p_agg = H * (nl + 3) * 2
    p_bridge = H*H + H
    p_segments += p_seg_body + p_adc + p_gates + p_agg + p_bridge
p_pass = 0
for _, s, e in PASS_THROUGHS:
    nl = e - s + 1
    p_pass += nl * (H + H*(H+NKV*D_kv*2) + H*H + H*NE + H*I + I*H + H + NE*(H*I+I*H))
p_head = V*H + V + AV*H + AV

total_params = p_embed + p_prelude + p_segments + p_pass + p_head

print(f"  keys: {key_count}")
print(f"  skeleton: {skeleton_mb:.1f} MB")
print(f"  报告参数量: {total_params/1e9:.2f} B ({total_params:,})")
print(f"  T_total: {T_TOTAL}")

# 保存
ckpt_dir = BASE_DIR / "chat_app" / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)
out = ckpt_dir / "bri_llm_v52_23b.pt"

print(f"\n[2/2] 保存 → {out.name}")
torch.save({
    'model_name': 'BriLLM_v52_23B',
    'version': 'v5.2-DataDriven',
    'mode': 'skeleton',
    'architecture': {
        'type': 'SegmentedLoop_MoE_GQA_v52',
        'hidden_size': H,
        'intermediate_size': I,
        'num_attention_heads': NH,
        'num_key_value_heads': NKV,
        'num_experts': NE,
        'total_layers': TOTAL_L,
        'talker_layers': LT,
        'segments': [s[0] for s in SEGMENTS],
        'T_total': T_TOTAL,
        'segment_max_loops': {s[0]: s[3] for s in SEGMENTS},
        'pass_throughs': [p[0] for p in PASS_THROUGHS],
    },
    'config': {
        'vocab_size': V, 'hidden_size': H, 'intermediate_size': I,
        'num_attention_heads': NH, 'num_key_value_heads': NKV,
        'num_experts': NE, 'talker_layers': LT,
        'total_static_depth': TOTAL_L, 'T_total': T_TOTAL,
    },
    'model_state_dict': sd,
    'total_params': total_params,
    'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
}, out)

elapsed = time.time() - t0
size_mb = out.stat().st_size / (1024**2)

print(f"\n{'='*60}")
print(f"  ✅ 完成! {out.name}")
print(f"  大小: {size_mb:.1f} MB | 参数: {total_params/1e9:.2f}B")
print(f"  Keys: {key_count} | 耗时: {elapsed:.1f}s")
print(f"{'='*60}")
