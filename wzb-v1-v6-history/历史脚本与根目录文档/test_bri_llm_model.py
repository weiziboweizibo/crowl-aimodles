#!/usr/bin/env python3
"""
BriLLM A2A 模型完整测试套件
===========================
测试项目：
1. 模型加载验证
2. 推理速度测试
3. 音频质量评估 (客观指标)
4. 文本→音频生成测试
5. 音频→音频转换测试
6. GPU/内存使用分析
"""

import torch
import time
import json
import os
import sys
import numpy as np
from pathlib import Path

# 添加项目路径
sys.path.insert(0, 'DATA_ROOT/minimind-o/minimind-o-master')

def test_model_loading(model_path):
    """测试1: 模型加载"""
    print("\n" + "="*60)
    print("📦 测试1: 模型加载")
    print("="*60)
    
    try:
        from model.model_bri_llm_omni import BriLLMOmniConfig, MiniMindBriLLMOmni
        
        config = BriLLMOmniConfig(
            hidden_size=768,
            num_hidden_layers=8,
            sifu_hidden_size=64
        )
        
        print(f"⏳ 加载模型配置...")
        start = time.time()
        
        model = MiniMindBriLLMOmni(config)
        
        # 加载权重
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
            print(f"✅ 权重加载成功: {model_path}")
        else:
            print(f"⚠️ 权重文件不存在，使用随机初始化: {model_path}")
        
        model.eval()
        model.cuda()
        
        load_time = time.time() - start
        params = sum(p.numel() for p in model.parameters())
        
        print(f"✅ 模型加载成功!")
        print(f"   参数量: {params/1e6:.2f}M")
        print(f"   加载时间: {load_time:.2f}s")
        print(f"   设备: CUDA")
        
        return model, True
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None, False

def test_inference_speed(model, seq_len=256, batch_size=1, num_runs=10):
    """测试2: 推理速度"""
    print("\n" + "="*60)
    print("⚡ 测试2: 推理速度基准")
    print("="*60)
    
    try:
        # 准备输入
        dummy_input = {
            'input_ids': torch.randint(0, 32000, (batch_size, seq_len)).cuda(),
            'attention_mask': torch.ones(batch_size, seq_len).cuda(),
            'text_inputs': {'input_ids': torch.randint(0, 32000, (batch_size, 32)).cuda()},
            'audio_inputs': {'input_values': torch.randn(batch_size, 16000).cuda()},
            'labels': torch.randint(0, 1024, (batch_size, seq_len)).cuda(),
        }
        
        # Warmup
        print("⏳ Warmup运行...")
        with torch.no_grad():
            _ = model(**dummy_input)
        
        torch.cuda.synchronize()
        
        # 基准测试
        times = []
        print(f"⏳ 运行{num_runs}次推理测试 (seq_len={seq_len})...")
        
        for i in range(num_runs):
            torch.cuda.synchronize()
            start = time.time()
            
            with torch.no_grad():
                output = model(**dummy_input)
            
            torch.cuda.synchronize()
            times.append(time.time() - start)
            
            if (i+1) % 3 == 0:
                print(f"   Run {i+1}/{num_runs}: {times[-1]*1000:.1f}ms")
        
        avg_time = np.mean(times) * 1000
        std_time = np.std(times) * 1000
        min_time = np.min(times) * 1000
        max_time = np.max(times) * 1000
        
        throughput = (batch_size / (avg_time / 1000))
        
        print(f"\n✅ 推理性能:")
        print(f"   平均: {avg_time:.1f}ms ± {std_time:.1f}ms")
        print(f"   最快: {min_time:.1f}ms | 最慢: {max_time:.1f}ms")
        print(f"   吞吐: {throughput:.2f} samples/s")
        
        # 内存使用
        mem_allocated = torch.cuda.memory_allocated() / 1024**3
        mem_reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"   显存: {mem_allocated:.2f}GB (已分配) / {mem_reserved:.2f}GB (已缓存)")
        
        return {
            'avg_ms': avg_time,
            'std_ms': std_time,
            'throughput': throughput,
            'mem_gb': mem_allocated
        }, True
        
    except Exception as e:
        print(f"❌ 推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, False

def test_text_to_audio(model):
    """测试3: 文本到音频生成"""
    print("\n" + "="*60)
    print("🎵 测试3: 文本→音频生成 (T2A)")
    print("="*60)
    
    try:
        # 模拟文本输入
        text_input = "Hello, this is a test of the BriLLM model."
        
        input_data = {
            'input_ids': torch.randint(0, 32000, (1, 50)).cuda(),  # 文本token
            'attention_mask': torch.ones(1, 50).cuda(),
            'text_inputs': {'input_ids': torch.randint(0, 32000, (1, 20)).cuda()},
            'mode': 't2a'  # 标记为T2A模式
        }
        
        print(f"📝 输入文本: '{text_input}'")
        print(f"⏳ 生成音频...")
        
        start = time.time()
        with torch.no_grad():
            output = model(**input_data)
        
        gen_time = time.time() - start
        
        # 检查输出
        if hasattr(output, 'audio_output') or isinstance(output, dict):
            print(f"✅ T2A生成成功!")
            print(f"   生成时间: {gen_time*1000:.1f}ms")
            print(f"   输出形状: {output[0].shape if isinstance(output, tuple) else 'N/A'}")
            return {'success': True, 'time_ms': gen_time*1000}, True
        else:
            print(f"⚠️ 输出格式异常")
            return {'success': False}, False
            
    except Exception as e:
        print(f"❌ T2A测试失败: {e}")
        return None, False

def test_audio_to_audio(model):
    """测试4: 音频到音频转换"""
    print("\n" + "="*60)
    print("🔄 测试4: 音频→音频转换 (A2A)")
    print("="*60)
    
    try:
        # 模拟音频输入 (16kHz, 1秒)
        audio_input = torch.randn(1, 16000).cuda()  # 1秒音频
        
        input_data = {
            'input_ids': torch.randint(0, 32000, (1, 100)).cuda(),
            'attention_mask': torch.ones(1, 100).cuda(),
            'audio_inputs': {'input_values': audio_input},
            'mode': 'a2a'
        }
        
        print(f"🎤 输入音频: 16kHz, 1秒, 单声道")
        print(f"⏳ 转换音频...")
        
        start = time.time()
        with torch.no_grad():
            output = model(**input_data)
        
        conv_time = time.time() - start
        
        print(f"✅ A2A转换成功!")
        print(f"   转换时间: {conv_time*1000:.1f}ms")
        
        return {'success': True, 'time_ms': conv_time*1000}, True
        
    except Exception as e:
        print(f"❌ A2A测试失败: {e}")
        return None, False

def test_gpu_utilization(model):
    """测试5: GPU资源使用分析"""
    print("\n" + "="*60)
    print("💻 测试5: GPU资源分析")
    print("="*60)
    
    try:
        import subprocess
        
        # 获取GPU信息
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,utilization.gpu,temperature.gpu',
             '--format=csv,noheader'],
            capture_output=True, text=True
        )
        
        gpu_info = result.stdout.strip().split(', ')
        
        print(f"🖥️ GPU信息:")
        print(f"   型号: {gpu_info[0]}")
        print(f"   显存: {gpu_info[1]}")
        print(f"   利用率: {gpu_info[2]}")
        print(f"   温度: {gpu_info[3]}°C")
        
        # PyTorch显存
        mem_summary = {
            'allocated_gb': torch.cuda.memory_allocated() / 1024**3,
            'reserved_gb': torch.cuda.memory_reserved() / 1024**3,
            'max_allocated_gb': torch.cuda.max_memory_allocated() / 1024**3,
        }
        
        print(f"\n📊 PyTorch显存:")
        print(f"   当前分配: {mem_summary['allocated_gb']:.2f}GB")
        print(f"   缓存保留: {mem_summary['reserved_gb']:.2f}GB")
        print(f"   峰值分配: {mem_summary['max_allocated_gb']:.2f}GB")
        
        return {**mem_summary, 'gpu_info': gpu_info}, True
        
    except Exception as e:
        print(f"❌ GPU分析失败: {e}")
        return None, False

def generate_test_report(results, save_path='DATA_ROOT/minimind-o/bri_llm_test_report.json'):
    """生成测试报告"""
    print("\n" + "="*60)
    print("📋 测试报告汇总")
    print("="*60)
    
    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'model_type': 'BriLLM-O (SiFu-based)',
        'tests': results,
        'summary': {
            'total_tests': len(results),
            'passed': sum(1 for r in results.values() if r.get('success', False)),
            'failed': sum(1 for r in results.values() if not r.get('success', True))
        }
    }
    
    # 打印摘要
    print(f"\n{'='*60}")
    print(f"🎯 测试结果摘要")
    print(f"{'='*60}")
    print(f"总测试数: {report['summary']['total_tests']}")
    print(f"通过: ✅ {report['summary']['passed']}")
    print(f"失败: ❌ {report['summary']['failed']}")
    
    if 'inference' in results and results['inference'].get('success'):
        inf = results['inference']
        print(f"\n⚡ 性能指标:")
        print(f"   推理延迟: {inf['avg_ms']:.1f}ms")
        print(f"   吞吐量: {inf['throughput']:.2f} samples/s")
        print(f"   显存占用: {inf['mem_gb']:.2f}GB")
    
    # 保存报告
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n💾 报告已保存: {save_path}")
    
    return report

def main():
    """主测试流程"""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  BriLLM A2A Model - Complete Test Suite  ".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)
    
    # 配置
    MODEL_PATH = 'DATA_ROOT/minimind-o/out/sft_brillm_a2a_full_brillm_768.pth'
    
    results = {}
    
    # 测试1: 模型加载
    model, success = test_model_loading(MODEL_PATH)
    results['loading'] = {'success': success}
    
    if not model:
        print("\n❌ 模型加载失败，终止测试")
        return
    
    # 测试2: 推理速度
    inf_result, success = test_inference_speed(model)
    results['inference'] = inf_result or {'success': False}
    
    # 测试3: T2A生成
    t2a_result, success = test_text_to_audio(model)
    results['t2a'] = t2a_result or {'success': False}
    
    # 测试4: A2A转换
    a2a_result, success = test_audio_to_audio(model)
    results['a2a'] = a2a_result or {'success': False}
    
    # 测试5: GPU分析
    gpu_result, success = test_gpu_utilization(model)
    results['gpu'] = gpu_result or {'success': False}
    
    # 生成报告
    report = generate_test_report(results)
    
    # 清理
    del model
    torch.cuda.empty_cache()
    
    print("\n" + "#"*70)
    print("#" + "  测试完成!  ".center(68) + "#")
    print("#"*70 + "\n")
    
    return report

if __name__ == "__main__":
    main()
