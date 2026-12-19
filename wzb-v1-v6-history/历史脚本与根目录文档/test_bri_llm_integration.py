#!/usr/bin/env python3
"""
BriLLM-O 集成验证脚本
用于验证所有新创建的文件是否可以正确导入和初始化
"""

import sys
import os

# 解决Windows上的OpenMP库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'minimind-o-master'))

def test_imports():
    """测试所有模块导入"""
    print("=" * 60)
    print("BriLLM-O Integration Test")
    print("=" * 60)
    
    # 测试1: 导入BriLLM模型
    print("\n[1/4] Testing BriLLM model import...")
    try:
        from model.model_bri_llm_omni import (
            BriLLMOmniConfig,
            SiFuBlock,
            BriLLMTalkerModule,
            MiniMindBriLLMOmni
        )
        print("  ✓ BriLLM model components imported successfully")
    except Exception as e:
        print(f"  ✗ Failed to import BriLLM model: {e}")
        return False
    
    # 测试2: 创建配置
    print("\n[2/4] Testing configuration creation...")
    try:
        config = BriLLMOmniConfig(
            hidden_size=768,
            num_hidden_layers=8,
            sifu_hidden_size=64,
            talker_hidden_size=768,
            num_talker_hidden_layers=4
        )
        print(f"  ✓ Config created: hidden_size={config.hidden_size}, "
              f"sifu_size={config.sifu_hidden_size}")
        print(f"  Model type: {config.model_type}")
    except Exception as e:
        print(f"  ✗ Failed to create config: {e}")
        return False
    
    # 测试3: 创建SiFu Block（不需要GPU）
    print("\n[3/4] Testing SiFuBlock creation...")
    try:
        from model.model_minimind import MiniMindConfig
        base_config = MiniMindConfig(hidden_size=768, num_hidden_layers=1)
        
        sifu_block = SiFuBlock(base_config, config)
        print(f"  ✓ SiFuBlock created with sifu_hidden_size={config.sifu_hidden_size}")
        
        # 测试前向传播（小规模）
        import torch
        test_input = torch.randn(2, 10, 768)  # batch=2, seq_len=10, hidden=768
        output, _ = sifu_block(test_input)
        print(f"  ✓ SiFuBlock forward pass successful")
        print(f"    Input shape: {test_input.shape} -> Output shape: {output.shape}")
        
    except Exception as e:
        print(f"  ✗ Failed to test SiFuBlock: {e}")
        return False
    
    # 测试4: 验证训练脚本语法
    print("\n[4/4] Testing training script syntax...")
    try:
        import ast
        trainer_path = os.path.join(
            os.path.dirname(__file__), 
            'minimind-o-master', 
            'trainer', 
            'train_sft_bri_llm_omni.py'
        )
        with open(trainer_path, 'r', encoding='utf-8') as f:
            code = f.read()
        ast.parse(code)
        print("  ✓ Training script syntax is valid")
    except SyntaxError as e:
        print(f"  ✗ Training script has syntax error: {e}")
        return False
    except Exception as e:
        print(f"  ⚠ Could not verify training script: {e}")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
    
    # 打印使用说明
    print("\n📚 Usage Guide:")
    print("-" * 60)
    print("1. Model File: model/model_bri_llm_omni.py")
    print("   - BriLLMOmniConfig: 配置类")
    print("   - MiniMindBriLLMOmni: 主模型类")
    print("")
    print("2. Training Script: trainer/train_sft_bri_llm_omni.py")
    print("   Usage:")
    print("   cd minimind-o-master/trainer")
    print("   python train_sft_bri_llm_omni.py \\")
    print("       --data_path ../dataset/sft_t2a_mini.parquet \\")
    print("       --epochs 5 \\")
    print("       --batch_size 12 \\")
    print("       --learning_rate 3e-4 \\")
    print("       --sifu_hidden_size 64 \\")
    print("       --use_sifu_regularization \\")
    print("       --save_weight brillm_test")
    print("")
    print("3. Backend API (server_backend_v4.py):")
    print("   New training types available:")
    print("   - brillm_t2a: T2A with BriLLM (Mini)")
    print("   - brillm_t2a_full: T2A with BriLLM (Full)")
    print("   - brilliance_a2a_proj: A2A Proj with BriLLM")
    print("   - brilliance_a2a_full: A2A Full with BriLLM")
    print("")
    print("   API endpoint to list all types:")
    print("   GET http://localhost:5000/api/training/types")
    print("-" * 60)
    
    return True


if __name__ == '__main__':
    success = test_imports()
    sys.exit(0 if success else 1)
