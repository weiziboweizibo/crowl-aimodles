#!/usr/bin/env python3
"""
Bri CTM PI A2A MOE 快速测试脚本

验证 CUDA 断言错误是否已修复

用法:
    python test_model_fix.py
"""

import os
import sys
import torch
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from model.model_bri_ctm_pi_a2a_moe import create_bri_ctm_pi_a2a_moe


def test_model_forward():
    """测试模型前向传播"""
    print("=" * 70)
    print("🔥 Bri CTM PI A2A MOE 修复验证测试")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📱 设备: {device}")
    
    # 配置参数
    config = {
        'hidden_size': 768,
        'num_hidden_layers': 2,      # 减少层数加速测试
        'num_talker_hidden_layers': 2,
        'sifu_hidden_size': 96,
        'vocab_size': 6400,
        'audio_vocab_size': 2112,
        'num_experts': 12,
        'num_experts_per_tok': 2,
        'enable_dual_stream': True,
        'enable_cmew': True,
        'enable_pinn': False,         # 关闭PINN加速测试
    }
    
    print(f"\n🏗️ 创建模型 (轻量级配置)...")
    t0 = time.time()
    
    try:
        model = create_bri_ctm_pi_a2a_moe(**config)
        model = model.to(device)
        model.train()
        
        t1 = time.time()
        print(f"✅ 模型创建成功! 耗时: {t1-t0:.2f}s")
        
        # 统计参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"📊 参数量: {total_params/1e6:.2f}M")
        
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试数据 - 包含可能导致越界的值
    print(f"\n🧪 准备测试数据...")
    batch_size = 2
    seq_len = 64
    
    # 测试1: 正常范围 input_ids
    print(f"\n📋 测试1: 正常范围 input_ids [0, 6400)")
    input_ids_normal = torch.randint(0, config['vocab_size'], (batch_size, seq_len)).to(device)
    
    # 测试2: 包含大值 (可能触发 talker_embed_tokens 越界)
    print(f"📋 测试2: 边界值 input_ids (包含接近 vocab_size 的值)")
    input_ids_edge = torch.cat([
        torch.randint(0, 2100, (batch_size, seq_len // 2)),       # 音频范围
        torch.randint(2100, 6400, (batch_size, seq_len // 2)),     # 文本范围
    ], dim=1).to(device)
    
    # 测试3: 包含特殊token (128257)
    print(f"📋 测试3: 特殊token input_ids (包含128257)")
    input_ids_special = torch.randint(0, config['vocab_size'], (batch_size, seq_len)).to(device)
    input_ids_special[0, 0] = 128257  # 特殊token
    
    test_cases = [
        ("正常范围", input_ids_normal),
        ("边界混合值", input_ids_edge),
        ("特殊token", input_ids_special),
    ]
    
    all_passed = True
    
    for name, ids in test_cases:
        print(f"\n{'='*50}")
        print(f"▶️ 运行测试: {name}")
        print(f"   input_ids 范围: [{ids.min().item()}, {ids.max().item()}]")
        print(f"{'='*50}")
        
        try:
            t_start = time.time()
            
            # 前向传播
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                output = model(
                    ids,
                    audio_inputs=None,
                    audio_lens=None,
                    pixel_values=None,
                    spk_emb=torch.randn(batch_size, 192).to(device),
                )
            
            t_end = time.time()
            
            # 验证输出
            assert output.logits is not None, "text_logits 为空"
            assert output.audio_logits is not None, "audio_logits 为空"
            assert output.aux_loss is not None, "aux_loss 为空"
            
            print(f"✅ 测试通过! 耗时: {t_end-t_start:.3f}s")
            print(f"   📐 text_logits shape: {output.logits.shape}")
            print(f"   📐 audio_logits[0] shape: {output.audio_logits[0].shape}")
            print(f"   📈 aux_loss: {output.aux_loss.item():.6f}")
            
            if hasattr(output, 'physics_loss') and output.physics_loss is not None:
                print(f"   🔬 physics_loss: {output.physics_loss.item():.6f}")
                
        except RuntimeError as e:
            if "device-side assert" in str(e) or "index out of bounds" in str(e):
                print(f"❌ CUDA断言错误! (未完全修复)")
                print(f"   错误: {e}")
                all_passed = False
            else:
                raise
                
        except Exception as e:
            print(f"❌ 测试失败: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
    
    # 内存清理
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    print(f"\n{'='*70}")
    if all_passed:
        print("🎉 所有测试通过! CUDA断言错误已成功修复!")
    else:
        print("⚠️ 部分测试失败，需要进一步排查")
    print(f"{'='*70}")
    
    return all_passed


if __name__ == "__main__":
    success = test_model_forward()
    sys.exit(0 if success else 1)
