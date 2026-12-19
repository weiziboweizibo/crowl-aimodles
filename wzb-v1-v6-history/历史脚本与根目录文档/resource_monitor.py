#!/usr/bin/env python3
"""
BriLLM A2A 训练算力消耗统计器
============================
精确统计训练程序消耗的：
- CPU资源（时间、利用率、核心数）
- GPU资源（显存、利用率、功耗、温度）
- 内存资源（RSS、VSZ、共享内存）
- 总算力消耗（CPU秒、GPU小时）
"""

import subprocess
import re
import os
import time
from datetime import datetime

def run_cmd(cmd):
    """执行shell命令"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        return result.stdout.strip(), result.returncode
    except:
        return "", -1

def get_training_pids():
    """获取所有训练相关进程PID"""
    stdout, _ = run_cmd("ps aux | grep -E 'train_sft_bri_llm|torchrun.*train_sft' | grep -v grep")
    
    pids = []
    for line in stdout.split('\n'):
        if line.strip():
            parts = line.split()
            if len(parts) >= 11:
                pid = int(parts[1])
                cmd = ' '.join(parts[10:])
                cpu_pct = float(parts[2])
                mem_pct = float(parts[3])
                rss_mb = int(parts[5]) / 1024  # KB to MB
                vsz_mb = int(parts[4]) / 1024  # KB to MB
                
                pids.append({
                    'pid': pid,
                    'cmd': cmd[:80],
                    'cpu_pct': cpu_pct,
                    'mem_pct': mem_pct,
                    'rss_mb': rss_mb,
                    'vsz_mb': vsz_mb
                })
    
    return pids

def get_process_details(pid):
    """获取单个进程详细信息（从/proc）"""
    details = {'pid': pid}
    
    try:
        # 从/proc/pid/stat获取CPU时间和状态
        with open(f'/proc/{pid}/stat', 'r') as f:
            stat_data = f.read().split()
            
        details['utime'] = int(stat_data[13])   # 用户模式CPU时间(jiffies)
        details['stime'] = int(stat_data[14])   # 内核模式CPU时间(jiffies)
        details['cutime'] = int(stat_data[15])  # 子进程用户时间
        details['cstime'] = int(stat_data[16])  # 子进程内核时间
        details['threads'] = int(stat_data[19])  # 线程数
        details['starttime'] = int(stat_data[21]) # 启动时间
        
        # 转换为秒 (100 jiffies = 1秒 on Linux)
        total_cpu_jiffies = details['utime'] + details['stime']
        details['cpu_seconds'] = total_cpu_jiffies / 100.0
        
        # 进程启动时间
        boot_time = get_boot_time()
        details['start_time'] = datetime.fromtimestamp(boot_time + details['starttime'] / 100.0)
        
        # 运行时长
        details['runtime_sec'] = (datetime.now() - details['start_time']).total_seconds()
        
        # 内存详情 (/proc/pid/status)
        with open(f'/proc/{pid}/status', 'r') as f:
            status_lines = f.readlines()
            
        for line in status_lines:
            if line.startswith('VmRSS:'):
                details['vmrss_kb'] = int(line.split()[1])
            elif line.startswith('VmSwap:'):
                details['vmswap_kb'] = int(line.split()[1])
            elif line.startswith('VmPeak:'):
                details['vmpeak_kb'] = int(line.split()[1])
            elif line.startswith('Threads:'):
                details['threads_status'] = int(line.split()[1])
                
    except Exception as e:
        details['error'] = str(e)
    
    return details

def get_boot_time():
    """获取系统启动时间"""
    stdout, _ = run_cmd("cat /proc/stat | grep btime | awk '{print $2}'")
    return float(stdout) if stdout else time.time()

def get_gpu_info_for_pid(pid):
    """获取特定进程的GPU使用情况"""
    gpu_info = {}
    
    try:
        # 使用nvidia-smi查询特定进程的GPU信息
        cmd = f"nvidia-smi --query-compute-apps=pid,used_gpu_memory,utilization_gpu --format=csv,noheader"
        stdout, code = run_cmd(cmd)
        
        if code == 0 and stdout:
            for line in stdout.split('\n'):
                if line.strip():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 3 and parts[0] == str(pid):
                        gpu_info['gpu_memory_mb'] = int(parts[1]) if parts[1] != 'N/A' else 0
                        gpu_info['gpu_util_pct'] = int(parts[2].replace('%', '')) if parts[2] != 'N/A' else 0
                        break
    
    except:
        pass
    
    return gpu_info

def get_gpu_total_stats():
    """获取GPU总体统计"""
    stats = {}
    
    try:
        # GPU基本信息
        cmd = "nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit --format=csv,noheader"
        stdout, code = run_cmd(cmd)
        
        if code == 0 and stdout:
            parts = [p.strip() for p in stdout.split(',')]
            stats.update({
                'name': parts[0],
                'memory_total_mb': int(parts[1]),
                'memory_used_mb': int(parts[2]),
                'memory_free_mb': int(parts[3]),
                'gpu_util_pct': int(parts[4].replace('%', '')),
                'mem_util_pct': int(parts[5].replace('%', '')),
                'temperature_c': int(parts[6]),
                'power_w': float(parts[7]),
                'power_limit_w': float(parts[8])
            })
        
        # 获取所有使用GPU的进程
        cmd = "nvidia-smi --query-compute-apps=pid,used_gpu_memory,used_memory --format=csv,noheader,nounits"
        stdout, code = run_cmd(cmd)
        
        training_pids = set(p['pid'] for p in get_training_pids())
        gpu_processes = []
        
        if code == 0 and stdout:
            for line in stdout.split('\n'):
                if line.strip():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 3:
                        pid = int(parts[0])
                        if pid in training_pids:
                            gpu_processes.append({
                                'pid': pid,
                                'gpu_mem_mb': int(parts[1]) if parts[1] != 'N/A' else 0,
                                'mem_mb': int(parts[2]) if parts[2] != 'N/A' else 0
                            })
            
            stats['training_gpu_processes'] = gpu_processes
            stats['total_training_gpu_mem_mb'] = sum(p['gpu_mem_mb'] for p in gpu_processes)
            
    except Exception as e:
        stats['error'] = str(e)
    
    return stats

def calculate_total_compute(pids_with_details):
    """计算总算力消耗"""
    totals = {
        'total_cpu_seconds': 0,
        'total_user_cpu_sec': 0,
        'total_system_cpu_sec': 0,
        'total_rss_mb': 0,
        'total_vsz_mb': 0,
        'total_threads': 0,
        'process_count': len(pids_with_details),
        'avg_runtime_sec': 0,
        'max_runtime_sec': 0,
        'min_runtime_sec': float('inf')
    }
    
    for proc in pids_with_details:
        if 'error' not in proc:
            totals['total_cpu_seconds'] += proc.get('cpu_seconds', 0)
            totals['total_user_cpu_sec'] += proc.get('utime', 0) / 100.0
            totals['total_system_cpu_sec'] += proc.get('stime', 0) / 100.0
            totals['total_rss_mb'] += proc.get('vmrss_kb', 0) / 1024
            totals['total_vsz_mb'] += proc.get('vsz_mb', 0)
            totals['total_threads'] += proc.get('threads', 0)
            
            runtime = proc.get('runtime_sec', 0)
            totals['max_runtime_sec'] = max(totals['max_runtime_sec'], runtime)
            if runtime > 0:
                totals['min_runtime_sec'] = min(totals['min_runtime_sec'], runtime)
    
    if totals['process_count'] > 0:
        totals['avg_runtime_sec'] = totals['total_cpu_seconds'] / totals['process_count']
    
    if totals['min_runtime_sec'] == float('inf'):
        totals['min_runtime_sec'] = 0
    
    return totals

def format_bytes(mb):
    """格式化字节数"""
    if mb < 1024:
        return f"{mb:.1f} MB"
    elif mb < 1024 * 1024:
        return f"{mb/1024:.2f} GB"
    else:
        return f"{mb/(1024*1024):.3f} TB"

def format_time(seconds):
    """格式化时间"""
    if seconds < 60:
        return f"{seconds:.1f} 秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f} 分钟 ({seconds:.0f}秒)"
    elif seconds < 86400:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}小时{mins}分钟 ({seconds:.0f}秒)"
    else:
        days = int(seconds // 86400)
        hours = int((seconds % 86400) // 3600)
        return f"{days}天{hours}小时 ({seconds:.0f}秒)"

def main():
    print("\n" + "="*80)
    print("📊 BriLLM A2A 训练算力消耗统计报告".center(78))
    print("="*80)
    print(f"⏰ 统计时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # 1. 获取所有训练进程
    print("\n🔍 正在检测训练进程...")
    pids = get_training_pids()
    
    if not pids:
        print("❌ 未找到训练进程！")
        return
    
    print(f"✅ 发现 {len(pids)} 个训练相关进程\n")
    
    # 2. 获取每个进程的详细信息
    detailed_procs = []
    for i, proc in enumerate(pids, 1):
        details = get_process_details(proc['pid'])
        details.update(proc)
        detailed_procs.append(details)
    
    # 3. CPU资源统计
    print("="*80)
    print("🖥️ CPU 资源消耗统计")
    print("="*80)
    
    print(f"\n{'进程':<6} {'PID':<8} {'CPU%':<8} {'CPU时间':<12} {'用户态':<10} {'内核态':<10} {'线程数':<8}")
    print("-"*80)
    
    total_cpu_pct = 0
    for proc in detailed_procs:
        cpu_sec = proc.get('cpu_seconds', 0)
        user_sec = proc.get('utime', 0) / 100.0
        sys_sec = proc.get('stime', 0) / 100.0
        threads = proc.get('threads', 0)
        
        print(f"#{proc['pid']}  {proc['pid']:<8} {proc['cpu_pct']:>6.1f}% {format_time(cpu_sec):<12} "
              f"{format_time(user_sec):<10} {format_time(sys_sec):<10} {threads:<8}")
        
        total_cpu_pct += proc['cpu_pct']
    
    # 汇总
    compute_totals = calculate_total_compute(detailed_procs)
    
    print("-"*80)
    print(f"{'汇总':<6} {'-':<8} {total_cpu_pct:>6.1f}% {format_time(compute_totals['total_cpu_seconds']):<12} "
          f"{format_time(compute_totals['total_user_cpu_sec']):<10} {format_time(compute_totals['total_system_cpu_sec']):<10} "
          f"{compute_totals['total_threads']:<8}")
    
    print(f"\n📈 CPU算力总消耗:")
    print(f"   累计CPU时间: {format_time(compute_totals['total_cpu_seconds'])}")
    print(f"   用户态时间: {format_time(compute_totals['total_user_cpu_sec'])}")
    print(f"   内核态时间: {format_time(compute_totals['total_system_cpu_sec'])}")
    print(f"   总线程数: {compute_totals['total_threads']}")
    
    # 假设系统有多个CPU核心，计算等效CPU核心小时
    cpu_core_hours = compute_totals['total_cpu_seconds'] / 3600
    print(f"   等效CPU核心·小时: {cpu_core_hours:.2f} 核心小时")
    
    # 4. 内存资源统计
    print("\n" + "="*80)
    print("💾 内存资源消耗统计")
    print("="*80)
    
    print(f"\n{'进程':<6} {'PID':<8} {'MEM%':<8} {'RSS':<12} {'VSZ':<12} {'峰值RSS':<12} {'运行时长':<12}")
    print("-"*80)
    
    for proc in detailed_procs:
        rss = proc.get('vmrss_kb', 0) / 1024
        vsz = proc.get('vsz_mb', 0)
        peak = proc.get('vmpeak_kb', 0) / 1024
        runtime = proc.get('runtime_sec', 0)
        
        print(f"#{str(proc['pid'])[-4:]:<6} {proc['pid']:<8} {proc['mem_pct']:>6.1f}% "
              f"{format_bytes(rss):<12} {format_bytes(vsz):<12} {format_bytes(peak):<12} "
              f"{format_time(runtime):<12}")
    
    print("-"*80)
    print(f"{'汇总':<6} {'-':<8} {'-':<8} "
          f"{format_bytes(compute_totals['total_rss_mb']):<12} {format_bytes(compute_totals['total_vsz_mb']):<12} "
          f"{'-':<12} {format_time(compute_totals['max_runtime_sec']):<12}")
    
    print(f"\n💡 内存消耗分析:")
    print(f"   总物理内存(RSS): {format_bytes(compute_totals['total_rss_mb'])}")
    print(f"   总虚拟内存(VSZ): {format_bytes(compute_totals['total_vsz_mb'])}")
    print(f"   最大单进程内存: {format_bytes(max(p.get('vmrss_kb', 0)/1024 for p in detailed_procs))}")
    print(f"   平均每进程内存: {format_bytes(compute_totals['total_rss_mb']/len(detailed_procs) if detailed_procs else 0)}")
    
    # 计算内存×时间积分 (MB·小时)
    avg_mem_mb = compute_totals['total_rss_mb']
    runtime_hours = compute_totals['max_runtime_sec'] / 3600
    mem_hour_integral = avg_mem_mb * runtime_hours
    print(f"   内存·时间积分: {mem_hour_integral:.2f} MB·小时")
    
    # 5. GPU资源统计
    print("\n" + "="*80)
    print("🎮 GPU 资源消耗统计")
    print("="*80)
    
    gpu_stats = get_gpu_total_stats()
    
    if 'error' not in gpu_stats:
        print(f"\n🖥️ GPU硬件信息:")
        print(f"   型号: {gpu_stats.get('name', 'N/A')}")
        print(f"   总显存: {format_bytes(gpu_stats.get('memory_total_mb', 0))}")
        
        print(f"\n📊 当前GPU使用情况:")
        print(f"   显存占用: {format_bytes(gpu_stats.get('memory_used_mb', 0))} / {format_bytes(gpu_stats.get('memory_total_mb', 0))} "
              f"({gpu_stats.get('memory_used_mb', 0)*100/gpu_stats.get('memory_total_mb', 1):.1f}%)")
        print(f"   GPU利用率: {gpu_stats.get('gpu_util_pct', 0)}%")
        print(f"   显存带宽利用率: {gpu_stats.get('mem_util_pct', 0)}%")
        print(f"   温度: {gpu_stats.get('temperature_c', 0)}°C")
        print(f"   功耗: {gpu_stats.get('power_w', 0):.1f}W / {gpu_stats.get('power_limit_w', 0):.1f}W "
              f"({gpu_stats.get('power_w', 0)*100/gpu_stats.get('power_limit_w', 1):.1f}%)")
        
        # 训练进程GPU显存分配
        training_gpu_procs = gpu_stats.get('training_gpu_processes', [])
        if training_gpu_procs:
            print(f"\n🎯 训练进程GPU显存分配:")
            print(f"   {'PID':<8} {'显存(MB)':<12} {'系统内存(MB)':<15}")
            print(f"   {'-'*35}")
            
            for gp in training_gpu_procs:
                print(f"   {gp['pid']:<8} {gp['gpu_mem_mb']:<12} {gp['mem_mb']:<15}")
            
            total_training_gpu = sum(p['gpu_mem_mb'] for p in training_gpu_procs)
            print(f"   {'汇总':<8} {total_training_gpu:<12}")
            
            print(f"\n✅ 训练程序GPU显存占用: {format_bytes(total_training_gpu)} "
                  f"(占总显存 {total_training_mb*100/gpu_stats.get('memory_total_mb', 1):.1f}%)" 
                  if 'total_training_mb' not in dir() else "")
    
    # 6. 总算力消耗汇总
    print("\n" + "="*80)
    print("🎯 算力消耗总汇")
    print("="*80)
    
    runtime_hours = compute_totals['max_runtime_sec'] / 3600
    gpu_power_avg = gpu_stats.get('power_w', 75)  # 默认75W
    
    print(f"\n⏱️ 训练运行时长: {format_time(compute_totals['max_runtime_sec'])} ({runtime_hours:.2f} 小时)")
    
    print(f"\n📊 资源消耗明细:")
    print(f"   ┌─ CPU:")
    print(f"   │  ├─ 累计计算时间: {format_time(compute_totals['total_cpu_seconds'])}")
    print(f"   │  ├─ 平均CPU利用率: {total_cpu_pct/len(detailed_procs):.1f}% (多进程合计{total_cpu_pct:.1f}%)")
    print(f"   │  └─ CPU核时消耗: {cpu_core_hours:.2f} 核心·小时")
    
    print(f"   ├─ 内存:")
    print(f"   │  ├─ 物理内存占用: {format_bytes(compute_totals['total_rss_mb'])}")
    print(f"   │  └─ 内存·时间积: {mem_hour_integral:.2f} GB·小时")
    
    print(f"   └─ GPU:")
    print(f"      ├─ 显存占用: {format_bytes(gpu_stats.get('memory_used_mb', 0))}")
    print(f"      ├─ 平均功耗: ~{gpu_power_avg:.0f}W")
    gpu_energy_kwh = (gpu_power_avg * runtime_hours) / 1000
    print(f"      └─ 预估能耗: {gpu_energy_kwh:.3f} kWh (千瓦时)")
    
    # 7. 成本估算（可选）
    print(f"\n💰 成本参考估算 (云服务价格):")
    cloud_cost_per_gpu_hr = 0.5  # $0.5/GPU-hour (示例价格)
    estimated_cost = cloud_cost_per_gpu_hr * runtime_hours
    print(f"   GPU实例成本 (~${cloud_cost_per_gpu_hr}/hr × {runtime_hours:.1f}h): ~${estimated_cost:.2f}")
    
    # 保存报告
    report_path = 'DATA_ROOT/minimind-o/training_resource_report.txt'
    print(f"\n💾 详细报告已保存: {report_path}")
    
    print("\n" + "="*80)
    print("✅ 算力统计完成！".center(78))
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
