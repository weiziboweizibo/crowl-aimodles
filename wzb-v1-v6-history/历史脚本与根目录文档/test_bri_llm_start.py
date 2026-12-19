#!/usr/bin/env python3
"""测试BriLLM训练启动"""
import requests
import time

API_BASE = "http://REDACTED_REMOTE_HOST:5000"

def test_api():
    print("=" * 60)
    print("🧪 BriLLM A2A Full 训练测试")
    print("=" * 60)
    
    # 1. 健康检查
    print("\n[1/4] 检查后端服务...")
    try:
        r = requests.get(f"{API_BASE}/api/health", timeout=5)
        if r.status_code == 200:
            data = r.json()
            print(f"✅ 后端正常: {data['status']} (v{data['version']})")
        else:
            print(f"❌ 后端异常: {r.status_code}")
            return
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        return
    
    # 2. 检查GPU
    print("\n[2/4] 检查GPU状态...")
    try:
        r = requests.get(f"{API_BASE}/api/gpu", timeout=5)
        if r.status_code == 200 and r.json().get('success'):
            gpu = r.json()['data']['parsed']
            print(f"✅ GPU: {gpu['name']}")
            print(f"   显存: {gpu['memory_used']}/{gpu['memory_total']} MB")
            print(f"   温度: {gpu['temperature']}°C, 利用率: {gpu['utilization']}%")
        else:
            print("⚠️ 无法获取GPU信息")
    except Exception as e:
        print(f"⚠️ GPU检查异常: {e}")
    
    # 3. 启动训练
    print("\n[3/4] 启动 BriLLM A2A Full 训练...")
    try:
        r = requests.post(
            f"{API_BASE}/api/training/start",
            json={"type": "brillm_a2a_full"},
            timeout=30
        )
        
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                print(f"✅ 训练启动成功!")
                print(f"   消息: {data.get('message')}")
                print(f"   模型类型: {data.get('model_type')}")
                print(f"   日志文件: {data.get('log_file')}")
            else:
                print(f"❌ 启动失败: {data.get('error')}")
                return
        else:
            print(f"❌ API错误 ({r.status_code}): {r.text[:200]}")
            return
    except Exception as e:
        print(f"❌ 启动异常: {e}")
        return
    
    # 4. 等待并检查日志
    print("\n[4/4] 等待训练初始化 (10秒)...")
    time.sleep(10)
    
    try:
        r = requests.get(
            f"{API_BASE}/api/log",
            params={"type": "brillm_a2a_full", "lines": 20},
            timeout=10
        )
        
        if r.status_code == 200 and r.json().get('success'):
            data = r.json()['data']
            content = data.get('content', '')
            lines = content.split('\n')
            
            print(f"\n✅ 日志获取成功! (共{data.get('total_lines')}行)")
            print("-" * 60)
            
            # 显示最后15行
            for line in lines[-15:]:
                if line.strip():
                    print(f"  {line}")
            
            print("-" * 60)
            
            # 检查关键信息
            if 'Starting BriLLM-O Training' in content:
                print("\n🎉 训练已成功初始化！所有修复生效！")
            elif 'Error' in content or 'error' in content.lower():
                print("\n⚠️ 日志中发现错误，请检查上方输出")
            else:
                print("\n📝 训练正在启动中...")
                
        else:
            print(f"⚠️ 日志获取失败")
    except Exception as e:
        print(f"⚠️ 日志检查异常: {e}")

if __name__ == "__main__":
    test_api()
