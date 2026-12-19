#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试模型配置 API 接口
"""

import requests
import json

def test_model_config_api():
    """测试 /api/model/config 接口"""
    
    server_ip = "REDACTED_REMOTE_HOST"
    api_port = 5000
    
    print("=" * 60)
    print("测试模型配置 API")
    print("=" * 60)
    
    # 测试1: 获取所有训练类型的配置汇总
    print("\n[测试1] 获取所有训练类型配置汇总...")
    try:
        url = f"http://{server_ip}:{api_port}/api/model/config"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                summary = data['data']['summary']
                print(f"   [OK] 总计 {summary['total_types']} 个训练类型")
                print(f"       - 参数量范围: {summary['min_params']:.2f}M - {summary['max_params']:.2f}M")
                print(f"       - 使用MoE的类型: {summary['types_with_moe']} 个")
                print(f"       - 使用CPU Offload: {summary['types_with_cpu_offload']} 个")
                print(f"       - 使用Accelerate: {summary['types_with_accelerate']} 个")
                
                # 显示前3个类型的详情
                print("\n   前3个训练类型:")
                for config in data['data']['configs'][:3]:
                    print(f"     - {config['type_id']}: ~{config['total_m']:.1f}M params, MoE={config['use_moe']}")
            else:
                print(f"   [FAIL] API返回失败: {data}")
        else:
            print(f"   [FAIL] HTTP错误: {response.status_code}")
    except Exception as e:
        print(f"   [ERROR] 请求失败: {e}")
    
    # 测试2: 获取特定训练类型的详细配置 (BriLLM T2A + Accelerate)
    print("\n[测试2] 获取 brillm_t2a_accelerate 详细配置...")
    try:
        url = f"http://{server_ip}:{api_port}/api/model/config?type=brillm_t2a_accelerate"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                info = data['data']
                print(f"   [OK] 训练类型: {info['training_type']}")
                print(f"       描述: {info['description']}")
                print(f"       模型架构: {info['model_type']}")
                print(f"       参数量: ~{info['total_approx']}")
                print(f"       Thinker参数: {info['thinker_m']}M")
                print(f"       Talker参数: {info['talker_m']}M")
                print(f"\n       架构配置:")
                arch = info['architecture']
                print(f"         - Hidden Size: {arch['hidden_size']}")
                print(f"         - Thinker层数: {arch['num_thinker_layers']}")
                print(f"         - Talker层数: {arch['num_talker_layers']}")
                print(f"         - SiFu维度: {arch['sifu_hidden_size']}")
                print(f"         - MoE: {'启用' if arch['use_moe'] else '禁用'}")
                
                print(f"\n       训练配置:")
                train_cfg = info['training_config']
                print(f"         - Batch Size: {train_cfg['batch_size']}")
                print(f"         - 累积步数: {train_cfg['accumulation_steps']}")
                print(f"         - 有效Batch: {train_cfg['effective_batch_size']}")
                print(f"         - 学习率: {train_cfg['learning_rate']}")
                print(f"         - Epochs: {train_cfg['epochs']}")
                
                print(f"\n       优化选项:")
                opt = info['optimization']
                print(f"         - CPU Offloading: {'启用' if opt['cpu_offload'] else '禁用'}")
                print(f"         - Accelerate异构: {'启用' if opt['use_accelerate'] else '禁用'}")
                print(f"         - SiFu正则化: {'启用' if opt['use_sifu_regularization'] else '禁用'}")
            else:
                print(f"   [FAIL] API返回失败: {data}")
        else:
            print(f"   [FAIL] HTTP错误: {response.status_code}")
    except Exception as e:
        print(f"   [ERROR] 请求失败: {e}")
    
    # 测试3: 获取普通 BriLLM T2A 配置（对比）
    print("\n[测试3] 获取 brillm_t2a 详细配置（对比）...")
    try:
        url = f"http://{server_ip}:{api_port}/api/model/config?type=brillm_t2a"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                info = data['data']
                opt = info['optimization']
                print(f"   [OK] brillm_t2a 配置:")
                print(f"       - CPU Offloading: {'启用' if opt['cpu_offload'] else '禁用'}")
                print(f"       - Accelerate异构: {'启用' if opt['use_accelerate'] else '禁用'}")
                print(f"       - 参数量: ~{info['total_approx']}")
        else:
            print(f"   [FAIL] HTTP错误: {response.status_code}")
    except Exception as e:
        print(f"   [ERROR] 请求失败: {e}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)

if __name__ == "__main__":
    test_model_config_api()
