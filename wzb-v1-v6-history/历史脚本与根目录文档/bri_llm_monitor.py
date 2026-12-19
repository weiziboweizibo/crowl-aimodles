#!/usr/bin/env python3
"""
BriLLM A2A 训练实时监控器
========================
功能:
- 实时显示训练进度
- Loss趋势分析
- 预计完成时间
- 系统资源监控
"""

import requests
import time
import sys
from datetime import datetime

API_BASE = "http://REDACTED_REMOTE_HOST:5000"
LOG_TYPE = "brillm_a2a_full"

def get_training_log(lines=200):
    """获取最新日志"""
    try:
        r = requests.get(f"{API_BASE}/api/log", 
                        params={"type": LOG_TYPE, "lines": lines}, 
                        timeout=10)
        if r.status_code == 200 and r.json().get('success'):
            return r.json()['data']
    except:
        pass
    return None

def get_gpu_info():
    """获取GPU状态"""
    try:
        r = requests.get(f"{API_BASE}/api/gpu", timeout=5)
        if r.status_code == 200 and r.json().get('success'):
            return r.json()['data']['parsed']
    except:
        pass
    return None

def parse_epoch_logs(log_content):
    """解析Epoch日志行"""
    import re
    pattern = r'Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\),\s*loss:\s*([\d.]+),\s*text:\s*([\d.]+),\s*audio:\s*([\d.]+)'
    
    matches = re.findall(pattern, log_content)
    
    if not matches:
        return None
    
    # 返回最后一条记录
    latest = matches[-1]
    return {
        'epoch': int(latest[0]),
        'total_epochs': int(latest[1]),
        'step': int(latest[2]),
        'total_steps': int(latest[3]),
        'loss': float(latest[4]),
        'text_loss': float(latest[5]),
        'audio_loss': float(latest[6])
    }

def format_time(seconds):
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.0f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f}分钟"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}小时{mins}分钟"

def monitor(interval=60, max_duration=None):
    """
    持续监控训练
    
    Args:
        interval: 刷新间隔（秒）
        max_duration: 最大监控时长（秒），None表示无限
    """
    start_time = time.time()
    prev_step = 0
    prev_time = start_time
    initial_loss = None
    
    print("\n" + "="*70)
    print("🔍 BriLLM A2A 实训练监控器")
    print("="*70)
    print(f"日志类型: {LOG_TYPE}")
    print(f"刷新间隔: {interval}秒")
    print(f"启动时间: {datetime.now().strftime('%H:%M:%S')}")
    print("="*70 + "\n")
    
    iteration = 0
    
    while True:
        iteration += 1
        current_time = time.time()
        
        # 检查最大时长
        if max_duration and (current_time - start_time) > max_duration:
            print("\n⏰ 达到最大监控时长，停止监控")
            break
        
        # 获取数据
        log_data = get_training_log()
        gpu_data = get_gpu_info()
        
        if not log_data:
            print(f"[{iteration}] ⚠️ 无法获取日志，重试中...")
            time.sleep(min(interval, 10))
            continue
        
        # 解析Epoch信息
        epoch_info = parse_epoch_logs(log_data.get('content', ''))
        
        # 清屏并显示
        os.system('cls' if sys.platform == 'win32' else 'clear')
        
        print("\n" + "="*70)
        print(f"🔄 BriLLM A2A Full Training Monitor - #{iteration}")
        print(f"   时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)
        
        if epoch_info:
            step = epoch_info['step']
            total_steps = epoch_info['total_steps']
            progress_pct = (step / total_steps) * 100
            
            # 计算速度
            elapsed = current_time - prev_time
            steps_done = step - prev_step
            speed = steps_done / elapsed if elapsed > 0 else 0
            
            # 初始loss记录
            if initial_loss is None:
                initial_loss = epoch_info['loss']
            
            # 预估剩余时间
            remaining_steps = total_steps - step
            eta_seconds = remaining_steps / speed if speed > 0 else 0
            
            # Loss改善
            loss_improvement = ((initial_loss - epoch_info['loss']) / initial_loss) * 100
            
            print(f"\n📊 训练进度:")
            print(f"   Epoch: {epoch_info['epoch']}/{epoch_info['total_epochs']}")
            print(f"   Step:  {step:,} / {total_steps:,} ({progress_pct:.2f}%)")
            
            print(f"\n📉 Loss指标:")
            print(f"   Total Loss: {epoch_info['loss']:.4f} (↓{loss_improvement:.1f}% from start)")
            print(f"   Text Loss:  {epoch_info['text_loss']:.4f}")
            print(f"   Audio Loss: {epoch_info['audio_loss']:.4f}")
            
            print(f"\n⚡ 性能:")
            print(f"   速度: {speed:.2f} steps/s ({speed*60:.1f}/min)")
            print(f"   ETA:  {format_time(eta_seconds)}")
            
            # 更新上一次记录
            prev_step = step
            prev_time = current_time
        else:
            print("\n⏳ 等待Epoch日志输出...")
            print(f"   日志行数: {log_data.get('total_lines', 'N/A')}")
        
        # GPU信息
        if gpu_data:
            print(f"\n💻 GPU状态:")
            print(f"   型号: {gpu_data.get('name', 'N/A')}")
            print(f"   利用率: {gpu_data.get('utilization', 'N/A')}%")
            print(f"   显存: {gpu_data.get('memory_used', 0):.0f}MB / {gpu_data.get('memory_total', 0):.0f}MB")
            print(f"   温度: {gpu_data.get('temperature', 'N/A')}°C")
        
        # 运行时间
        runtime = current_time - start_time
        print(f"\n⏱️ 运行时间: {format_time(runtime)}")
        
        # 下次刷新倒计时
        print(f"\n⏳ {interval}秒后刷新...")
        
        # 等待
        time.sleep(interval)

if __name__ == "__main__":
    import os
    
    # 默认每60秒刷新
    monitor(interval=60)
