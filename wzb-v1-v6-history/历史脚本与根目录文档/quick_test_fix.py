#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速验证训练修复效果

测试BriLLM A2A Full-Accel模式能否正常启动
"""

import sys
import io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import requests
import time
import json

SERVER = "http://REDACTED_REMOTE_HOST:5000"

def test_training_start():
    """测试启动BriLLM A2A Full-Accel训练"""
    
    print("=" * 70)
    print("🧪 快速验证: BriLLM A2A Full-Accel 训练启动")
    print("=" * 70)
    
    # 1. 停止现有训练
    print("\n[1/4] 停止现有训练...")
    try:
        resp = requests.post(f"{SERVER}/api/training/stop", 
                           json={"type": "all"}, timeout=10)
        print(f"   结果: {resp.json().get('message', 'OK')}")
    except Exception as e:
        print(f"   跳过: {e}")
    
    time.sleep(5)  # 等待端口释放
    
    # 2. 启动训练
    print("\n[2/4] 启动 brillm_a2a_full_accelerate 训练...")
    try:
        resp = requests.post(f"{SERVER}/api/training/start",
                           json={"type": "brillm_a2a_full_accelerate"},
                           timeout=15)
        result = resp.json()
        
        if result.get('success'):
            print(f"   ✅ 训练已成功启动!")
            print(f"   PID: {result.get('pid', 'N/A')}")
            print(f"   日志文件: {result.get('log_file', 'N/A')}")
        else:
            print(f"   ❌ 启动失败: {result.get('error', result)}")
            return False
            
    except Exception as e:
        print(f"   ❌ 请求失败: {e}")
        return False
    
    # 3. 等待并监控 (40秒)
    print("\n[3/4] 监控训练状态 (等待40秒)...")
    
    log_found = False
    gpu_ok = False
    no_errors = True
    
    for i in range(8):  # 每5秒检查一次，共40秒
        time.sleep(5)
        
        # 检查进程
        try:
            proc_resp = requests.get(f"{SERVER}/api/processes", timeout=5)
            if proc_resp.json().get('data', {}).get('training'):
                gpu_ok = True
                print(f"   [{(i+1)*5}s] ✅ GPU/进程检测正常")
            else:
                print(f"   [{(i+1)*5}s] ⚠️ 未检测到训练进程")
                no_errors = False
        except:
            pass
        
        # 获取最新日志行
        if i >= 2:  # 第15秒后开始检查日志
            try:
                log_resp = requests.get(f"{SERVER}/api/logs/training?lines=5", timeout=5)
                logs = log_resp.json().get('data', [])
                if logs and len(logs) > 0:
                    latest_log = str(logs[-1])
                    if '[BriLLM-O]' in latest_log or 'Epoch:' in latest_log or '✅' in latest_log:
                        log_found = True
                        # 截取关键信息
                        if len(latest_log) > 120:
                            latest_log = latest_log[:120] + "..."
                        print(f"   [{(i+1)*5}s] 📝 最新日志: {latest_log}")
                    
                    # 检查是否有错误关键词
                    if any(err in latest_log for err in ['Error', 'error', 'FAILED', 'Traceback']):
                        print(f"   [{(i+1)*5}s] ❌ 检测到错误!")
                        no_errors = False
                        
            except Exception as e:
                pass
    
    # 4. 最终报告
    print("\n[4/4] 验证结果:")
    print("-" * 50)
    
    all_ok = log_found and gpu_ok and no_errors
    
    if all_ok:
        print("   ✅ 所有检查项通过!")
        print("      - 进程运行正常")
        if log_found:
            print("      - 日志输出正常")
        print("      - 无检测到错误")
        print("\n🎉 修复成功! 训练可以正常运行!")
    else:
        print("   ⚠️ 部分检查未通过:")
        if not gpu_ok:
            print("      - ❌ 未检测到GPU使用")
        if not log_found:
            print("      - ❌ 未检测到训练日志")
        if not no_errors:
            print("      - ❌ 日志中可能有错误")
        print("\n💡 建议: 请查看完整日志确认问题")
    
    # 5. 清理：停止训练
    print("\n清理: 停止测试训练...")
    try:
        requests.post(f"{SERVER}/api/training/stop", json={"type": "all"}, timeout=10)
        print("   已停止")
    except:
        pass
    
    return all_ok


if __name__ == "__main__":
    success = test_training_start()
    sys.exit(0 if success else 1)
