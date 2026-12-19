#!/usr/bin/env python3
"""测试PLUS版本配置显示"""
import requests
import json

def test_plus_config():
    print("=" * 60)
    print("🔥 测试 BriLLM A2A MOE PLUS 配置显示")
    print("=" * 60)

    # 1. 测试模型配置API
    print("\n📋 1. 测试 /api/model/config 接口...")
    try:
        r = requests.get('http://REDACTED_REMOTE_HOST:5000/api/model/config',
                        params={'type': 'brillm_a2a_moe_plus'},
                        timeout=10)
        
        if r.status_code == 200:
            data = r.json().get('data', {})
            
            print(f"   ✅ API响应成功")
            print(f"\n   📊 PLUS版本配置详情:")
            print(f"   ├─ 训练类型: {data.get('training_type', 'N/A')}")
            print(f"   ├─ 描述: {data.get('description', 'N/A')}")
            print(f"   ├─ 模型架构: {data.get('model_type', 'N/A')}")
            print(f"   │")
            print(f"   ├─ 📚 训练配置:")
            tc = data.get('training_config', {})
            print(f"   │  ├─ 学习率: {tc.get('learning_rate', 'N/A')}")
            print(f"   │  ├─ Epochs: {tc.get('epochs', 'N/A')}")
            print(f"   │  ├─ Warmup Steps: {tc.get('warmup_steps', 'N/A')}")
            print(f"   │  └─ Batch Size: {tc.get('batch_size', 'N/A')} × {tc.get('accumulation_steps', 'N/A')}")
            print(f"   │")
            print(f"   ├─ ⚡ 优化配置:")
            opt = data.get('optimization', {})
            print(f"   │  ├─ DeepSpeed: {'ON' if opt.get('use_deepspeed') else 'OFF'}")
            print(f"   │  └─ CPU Offload: {'ON' if opt.get('cpu_offload') else 'OFF'}")
            print(f"   │")
            print(f"   ├─ 🚀 PLUS版推理优化:")
            inf = data.get('inference', {})
            if inf:
                print(f"   │  ├─ SiFu State Cache: {'✅ 启用' if inf.get('use_sifu_cache_inference') else '❌ 关闭'}")
                print(f"   │  └─ 向量化音频注入: {'✅ 启用' if inf.get('vectorized_audio_inject') else '❌ 关闭'}")
            else:
                print(f"   │  └─ ❌ 无PLUS配置信息")
            print(f"   │")
            print(f"   └─ 🧠 MoE配置:")
            arch = data.get('architecture', {})
            moe = arch.get('moe_config', {})
            if arch.get('use_moe') and moe:
                print(f"      ├─ 专家数: {moe.get('num_experts', 'N/A')}")
                print(f"      ├─ Top-K: {moe.get('num_experts_per_tok', 'N/A')}")
                print(f"      └─ Shared Expert: {'ON (' + str(int(moe.get('shared_expert_ratio', 0)*100)) + '%)' if moe.get('use_shared_expert') else 'OFF'}")

            # 验证关键字段
            checks = [
                (data.get('training_type') == 'brillm_a2a_moe_plus', "训练类型正确"),
                (data.get('training_config', {}).get('learning_rate') == '3e-4', "学习率=3e-4"),
                (data.get('training_config', {}).get('epochs') == '3', "Epochs=3"),
                (inf is not None and inf.get('use_sifu_cache_inference') == True, "SiFu Cache启用"),
                (arch.get('use_moe') == True, "MoE启用"),
            ]

            print(f"\n   ✅ 关键字段验证:")
            all_pass = True
            for check, desc in checks:
                status = "✅" if check else "❌"
                print(f"      {status} {desc}")
                if not check:
                    all_pass = False

            return all_pass

        else:
            print(f"   ❌ API返回错误: {r.status_code}")
            return False

    except Exception as e:
        print(f"   ❌ 请求失败: {e}")
        return False

    # 2. 测试训练类型列表
    print("\n\n📋 2. 测试训练类型列表是否包含PLUS...")
    try:
        r = requests.get('http://REDACTED_REMOTE_HOST:5000/api/training/types', timeout=10)
        types = [t['id'] for t in r.json().get('data', {}).get('types', [])]

        if 'brillm_a2a_moe_plus' in types:
            print(f"   ✅ brillm_a2a_moe_plus 已在列表中 (共{len(types)}个)")
            return True
        else:
            print(f"   ❌ brillm_a2a_moe_plus 不在列表中!")
            print(f"   可用类型: {types}")
            return False

    except Exception as e:
        print(f"   ❌ 获取训练类型失败: {e}")
        return False

if __name__ == "__main__":
    success = test_plus_config()

    print("\n" + "=" * 60)
    if success:
        print("🎉 所有检查通过! 前端可以正常显示PLUS版本!")
        print("\n📌 下一步:")
        print("   1. 在Windows启动前端: python minimind_monitor_api_v3.py")
        print("   2. 在下拉框选择 'BriLLM A2A MOE PLUS'")
        print("   3. 查看模型参数区域显示的 [PLUS] 标识和特殊配置")
    else:
        print("⚠️ 部分检查未通过，请查看上方错误信息")
    print("=" * 60)
