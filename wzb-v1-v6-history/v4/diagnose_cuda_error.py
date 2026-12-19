#!/usr/bin/env python3
"""
CUDA断言错误精确诊断工具

使用 CUDA_LAUNCH_BLOCKING=1 强制同步，定位真正的越界位置
"""

import os
import sys
import torch
import traceback

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 关键：强制同步CUDA操作

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from model.model_bri_ctm_pi_a2a_moe import create_bri_ctm_pi_a2a_moe


def diagnose_cuda_error():
    """逐步执行每个操作，精确定位越界"""
    print("=" * 70)
    print("🔬 CUDA断言错误 - 精确诊断模式")
    print("=" * 70)
    print("⚠️  已启用 CUDA_LAUNCH_BLOCKING=1 (同步模式)")
    print()
    
    device = torch.device('cuda')
    
    # 1. 创建模型
    print("[步骤1] 创建模型...")
    try:
        config = {
            'hidden_size': 768,
            'num_hidden_layers': 2,      # 最小配置加速诊断
            'num_talker_hidden_layers': 2,
            'sifu_hidden_size': 96,
            'vocab_size': 6400,
            'audio_vocab_size': 2112,
            'num_experts': 12,
            'num_experts_per_tok': 2,
            'enable_dual_stream': True,
            'enable_cmew': True,
            'enable_pinn': False,        # 先关闭PINN排除干扰
        }
        
        model = create_bri_ctm_pi_a2a_moe(**config)
        model = model.to(device)
        model.train()
        print("✅ 模型创建成功")
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        traceback.print_exc()
        return False
    
    # 2. 准备数据 (模拟真实场景：大值input_ids)
    print("\n[步骤2] 准备测试数据...")
    try:
        batch_size = 2
        seq_len = 64
        
        # 场景A: 包含超大值 (128257)
        input_ids_a = torch.randint(0, 6400, (batch_size, seq_len)).to(device)
        input_ids_a[0, 0] = 128257  # 特殊token
        
        # 场景B: 全部接近边界
        input_ids_b = torch.randint(2000, 6400, (batch_size, seq_len)).to(device)
        
        # 场景C: 包含负值 (理论上不应该，但防御性检查)
        input_ids_c = torch.randint(0, 6400, (batch_size, seq_len)).to(device)
        # input_ids_c[0, 0] = -1  # 负值测试
        
        spk_emb = torch.randn(batch_size, 192).to(device)
        
        print(f"   场A范围: [{input_ids_a.min()}, {input_ids_a.max()}]")
        print(f"   场B范围: [{input_ids_b.min()}, {input_ids_b.max()}]")
        print(f"   场C范围: [{input_ids_c.min()}, {input_ids_c.max()}]")
        print("✅ 数据准备完成")
    except Exception as e:
        print(f"❌ 数据准备失败: {e}")
        return False
    
    # 3. 测试Embedding层
    print("\n[步骤3] 测试 Embedding 层...")
    try:
        for name, ids in [("场A-特殊token", input_ids_a), ("场B-边界值", input_ids_b), ("场C-正常", input_ids_c)]:
            print(f"   测试 {name}...")
            
            # 测试 text embedding
            text_ids = ids.clone()
            mask = (text_ids == 128257)
            text_ids[mask] = 0
            text_ids = text_ids.clamp(0, model.embed_tokens.num_embeddings - 1)
            
            print(f"     → embed_tokens: shape={text_ids.shape}, range=[{text_ids.min()}, {text_ids.max()}]")
            h = model.embed_tokens(text_ids)  # 这里可能触发断言
            print(f"     ✅ embed_tokens 成功: output={h.shape}")
            
            # 测试 talker embedding
            safe_audio_ids = ids.clamp(0, model.talker_embed_tokens.num_embeddings - 1)
            print(f"     → talker_embed_tokens: shape={safe_audio_ids.shape}, range=[{safe_audio_ids.min()}, {safe_audio_ids.max()}]")
            talker_in = model.talker_embed_tokens(safe_audio_ids)  # 这里也可能触发
            print(f"     ✅ talker_embed_tokens 成功: output={talker_in.shape}")
            
    except RuntimeError as e:
        if "device-side assert" in str(e) or "index out of bounds" in str(e):
            print(f"\n❌❌❌ 找到了! Embedding层触发断言!")
            print(f"错误: {e}")
            traceback.print_exc()
            return False
        raise
    
    # 4. 测试完整前向传播 (分步)
    print("\n[步骤4] 测试完整前向传播 (逐步)...")
    try:
        test_ids = input_ids_a  # 使用最难的场景
        
        print("   4.1 调用 model.forward()...")
        with torch.cuda.amp.autocast(enabled=True):
            output = model(
                test_ids,
                audio_inputs=None,
                audio_lens=None,
                pixel_values=None,
                spk_emb=spk_emb,
            )
        
        print(f"   ✅ 前向传播成功!")
        print(f"      logits: {output.logits.shape}")
        print(f"      audio_logits: {output.audio_logits[0].shape}")
        print(f"      aux_loss: {output.aux_loss.item()}")
        
    except RuntimeError as e:
        if "device-side assert" in str(e):
            print(f"\n❌❌❌ 找到了! 前向传播触发断言!")
            print(f"\n📍 错误详情:")
            print(f"{e}")
            print(f"\n📍 完整堆栈:")
            traceback.print_exc()
            
            # 分析可能的越界点
            print(f"\n🔍 可能的原因:")
            print(f"   1. MoE路由中的索引操作")
            print(f"   2. Attention中的position_ids")
            print(f"   3. CTM双流中的tau计算")
            return False
        raise
    
    # 5. 测试反向传播
    print("\n[步骤5] 测试反向传播...")
    try:
        loss = output.logits.sum()
        loss.backward()
        print("✅ 反向传播成功")
    except RuntimeError as e:
        if "device-side assert" in str(e):
            print(f"\n❌❌❌ 反向传播触发断言!")
            print(f"{e}")
            traceback.print_exc()
            return False
        raise
    
    print("\n" + "=" * 70)
    print("✅ 所有步骤通过! 未发现CUDA断言错误")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = diagnose_cuda_error()
    sys.exit(0 if success else 1)
