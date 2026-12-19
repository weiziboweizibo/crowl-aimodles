#!/usr/bin/env python3
"""
测试 BriLLM A2A MOE PLUS 模型部署和训练启动
"""

import requests
import json
import time

SERVER_URL = "http://REDACTED_REMOTE_HOST:5000"

def test_api_connection():
    """测试API连接"""
    print("=" * 60)
    print("🔗 测试 API 连接...")
    try:
        response = requests.get(f"{SERVER_URL}/api/server_status", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ API 连接成功!")
            print(f"   服务器状态: {data.get('status', 'unknown')}")
            return True
        else:
            print(f"❌ API 返回错误: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        return False

def check_plus_config_exists():
    """检查 brillm_a2a_moe_plus 配置是否存在"""
    print("\n" + "=" * 60)
    print("📋 检查 brillm_a2a_moe_plus 配置...")
    
    try:
        # 获取可用的训练类型列表
        response = requests.get(f"{SERVER_URL}/api/training/types", timeout=10)
        
        if response.status_code == 200:
            types = response.json().get('types', [])
            print(f"   可用训练类型: {len(types)} 个")
            
            if 'brillm_a2a_moe_plus' in types:
                print("✅ brillm_a2a_moe_plus 配置已存在!")
                
                # 获取详细配置信息
                detail_resp = requests.get(
                    f"{SERVER_URL}/api/training/config/brillm_a2a_moe_plus",
                    timeout=10
                )
                
                if detail_resp.status_code == 200:
                    config = detail_resp.json()
                    print("\n📊 PLUS 版配置详情:")
                    print(f"   🎯 学习率: {config.get('learning_rate', 'N/A')}")
                    print(f"   🔄 训练轮数: {config.get('epochs', 'N/A')} epochs")
                    print(f"   📦 Batch Size: {config.get('batch_size', 'N/A')}")
                    print(f"   🔥 Warmup Steps: {config.get('warmup_steps', 'N/A')}")
                    print(f"   📉 Min LR Ratio: {config.get('min_lr_ratio', 'N/A')}")
                    print(f"   ⚡ SiFu Cache: {config.get('use_sifu_cache_inference', 'N/A')}")
                    print(f"   🚀 向量化注入: {config.get('vectorized_audio_inject', 'N/A')}")
                    print(f"   📝 描述: {config.get('description', 'N/A')}")
                    
                    # MoE 配置
                    print(f"\n🧠 MoE 配置:")
                    print(f"   专家数量: {config.get('num_experts', 'N/A')}")
                    print(f"   Top-K激活: {config.get('num_experts_per_tok', 'N/A')}")
                    print(f"   Shared Expert: {config.get('use_shared_expert', 'N/A')}")
                    print(f"   Shared Ratio: {config.get('shared_expert_ratio', 'N/A')}")
                    
                    return True
                else:
                    print(f"⚠️ 无法获取详细配置: {detail_resp.status_code}")
                    return False
            else:
                print("❌ brillm_a2a_moe_plus 配置不存在!")
                print(f"   可用类型: {types}")
                return False
        else:
            print(f"❌ 获取训练类型失败: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ 检查配置时出错: {e}")
        return False

def start_training():
    """启动 brillm_a2a_moe_plus 训练"""
    print("\n" + "=" * 60)
    print("🚀 启动 brillm_a2a_moe_plus 训练...")
    
    try:
        response = requests.post(
            f"{SERVER_URL}/api/training/start",
            json={'type': 'brillm_a2a_moe_plus'},
            timeout=30  # 给予足够时间让后端启动训练进程
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ 训练启动请求已发送!")
            print(f"   响应: {json.dumps(result, indent=2, ensure_ascii=False)}")
            return True
        else:
            print(f"❌ 启动训练失败: {response.status_code}")
            print(f"   响应: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ 启动训练时出错: {e}")
        return False

def monitor_logs(wait_seconds=15):
    """监控训练日志"""
    print("\n" + "=" * 60)
    print(f"📺 监控训练日志 (等待 {wait_seconds} 秒)...")
    print("   (查看 PLUS 版本特有参数是否正确加载)")
    
    try:
        # 等待一段时间让日志生成
        time.sleep(wait_seconds)
        
        # 获取日志
        response = requests.get(
            f"{SERVER_URL}/api/logs/training?lines=100",
            timeout=10
        )
        
        if response.status_code == 200:
            logs = response.json().get('logs', [])
            
            if logs:
                print(f"\n📜 最近 {len(logs)} 条日志:\n")
                for i, log in enumerate(logs[-20:], 1):  # 显示最后20条
                    print(f"   [{i}] {log}")
                
                # 检查是否有PLUS版本标识
                plus_indicators = [
                    'PLUS Mode',
                    'Warmup Steps',
                    'SiFu State Cache',
                    'Min LR Ratio',
                    '3e-4',
                    '3 Epochs'
                ]
                
                found_indicators = []
                for log in logs:
                    for indicator in plus_indicators:
                        if indicator in log and indicator not in found_indicators:
                            found_indicators.append(indicator)
                
                if found_indicators:
                    print(f"\n✅ 检测到 PLUS 版本标识: {found_indicators}")
                else:
                    print("\n⚠️ 未检测到 PLUS 版本标识 (日志可能还在加载)")
                
                return True
            else:
                print("⚠️ 日志为空 (训练可能还在初始化)")
                return False
        else:
            print(f"❌ 获取日志失败: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ 监控日志时出错: {e}")
        return False

def main():
    """主测试流程"""
    print("\n" + "🔥" * 30)
    print("  BriLLM A2A MOE PLUS 部署测试")
    print("🔥" * 30 + "\n")
    
    results = []
    
    # 测试1: API连接
    results.append(("API连接", test_api_connection()))
    
    # 测试2: 检查PLUS配置
    results.append(("PLUS配置", check_plus_config_exists()))
    
    if results[-1][1]:  # 只有配置存在才继续
        # 测试3: 启动训练
        results.append(("启动训练", start_training()))
        
        if results[-1][1]:  # 只有启动成功才监控日志
            # 测试4: 监控日志
            results.append(("日志监控", monitor_logs(15)))
    
    # 输出总结
    print("\n" + "=" * 60)
    print("📊 测试结果总结:")
    print("=" * 60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"   {name}: {status}")
    
    print(f"\n总计: {passed}/{total} 通过")
    
    if passed == total:
        print("\n🎉 所有测试通过! BriLLM A2A MOE PLUS 部署成功!")
        print("\n📌 下一步操作:")
        print("   1. 在前端界面选择 'BriLLM A2A MOE PLUS' 模型")
        print("   2. 点击开始训练按钮")
        print("   3. 观察训练日志中的 PLUS Mode 标识")
        print("   4. 对比原版 A2A MOE 的推理速度提升")
    else:
        print("\n⚠️ 部分测试未通过，请检查错误信息")

if __name__ == "__main__":
    main()
