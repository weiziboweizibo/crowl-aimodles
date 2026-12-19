import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

out = ssh21(r'''du -sh DISK_ROOT/v42_dataset_raw/''')
current_gb = float(out.split('\t')[0].replace('G','').strip())

SOURCE_TB = 5.7
ALREADY_HAD_GB = 27.0
transferred_new = current_gb - ALREADY_HAD_GB
remaining_tb = SOURCE_TB - current_gb / 1024

# 基于实际监控数据点估算速度:
# 09:14 → 29GB (总), 新增=2GB
# 09:18 → 51GB (总), 新增=24GB  → 4分钟内+22GB
# 09:26 → 101GB(总), 新增=74GB → 12分钟内+72GB
# 取最近段: 从09:18的51GB到现在的101GB ≈ 8分钟内 +50GB
recent_speed_gb_h = 50 / (8/60)  # ~375 GB/h
speed_mb_s = recent_speed_gb_h * 1024 / 3600

remaining_h = (remaining_tb * 1024) / recent_speed_gb_h if recent_speed_gb_h > 0 else 0

from datetime import datetime, timedelta
finish_dt = datetime.now() + timedelta(hours=remaining_h)

print(f"\n{'='*58}")
print(f"  📊 NAS → WDC硬盘 数据传输进度报告")
print(f"{'='*58}")
print(f"  源端总量:         {SOURCE_TB:.1f} TB")
print(f"  ───────────────────────────────────────────────────")
print(f"  📦 目标端已写入:   {current_gb:.0f} GB  ({current_gb/1024:.2f} TB)")
print(f"     ├─ 预存数据:    {ALREADY_HAD_GB:.0f} GB  (a_a1_zh_dialogue)")
print(f"     └─ 本次新增:    {transferred_new:.0f} GB")
print(f"  📋 剩余待传输:     {remaining_tb:.2f} TB  ({remaining_tb*1024:.0f} GB)")
print(f"  ───────────────────────────────────────────────────")
print(f"  ⚡ 实测传输速度:   {speed_mb_s:.0f} MB/s  (~{recent_speed_gb_h:.0f} GB/h)")
print(f"  ───────────────────────────────────────────────────")

if remaining_h < 1:
    m = int(remaining_h * 60)
    print(f"  ⏱️  预计剩余时间:  约 {m} 分钟")
    print(f"  🎯 预计完成时间:  今天 {finish_dt.strftime('%H:%M')}")
elif remaining_h < 24:
    h_int = int(remaining_h)
    m_int = int((remaining_h - h_int) * 60)
    print(f"  ⏱️  预计剩余时间:  约 {h_int} 小时 {m_int} 分钟")
    print(f"  🎯 预计完成时间:  今天 {finish_dt.strftime('%H:%M')}")
else:
    d = int(remaining_h // 24)
    h_r = remaining_h % 24
    print(f"  ⏱️  预计剩余时间:  约 {d} 天 {h_r:.0f} 小时")
    print(f"  🎯 预计完成时间:  {finish_dt.strftime('%m/%d %H:%M')}")

progress_pct = (current_gb / 1024 / SOURCE_TB) * 100
bar_filled = int(progress_pct / 2.5)
bar_empty = 40 - bar_filled
print(f"  📈 总进度:          [{'█' * bar_filled}{'' * bar_empty}] {progress_pct:.1f}%")

tar_count = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc -l')
disk_free = ssh21("df -h DISK_ROOT | tail -1 | awk '{print $4}'")
print(f"  🔧 活跃tar进程:   {tar_count} 个并行传输中")
print(f"  💾 WDC磁盘剩余:   {disk_free} 可用")
print(f"{'='*58}")

print(f"\n  各目录明细:")
dirs_out = ssh21(r'''du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh''')
for line in dirs_out.split('\n'):
    if not line.strip():
        continue
    parts = line.split('\t')
    if len(parts) >= 2:
        size, name = parts[0], parts[1]
        name = name.replace('DISK_ROOT/v42_dataset_raw/', '')
        sz_val = float(size.replace('G','')) if 'G' in size else (float(size.replace('M',''))/1024 if 'M' in size else 0)
        if sz_val < 0.01:
            status = "✅"
        elif sz_val >= 50:
            status = "🚀大"
        elif sz_val >= 5:
            status = "🔄传"
        elif sz_val >= 0.1:
            status = "⏳"
        else:
            status = "✅"
        print(f"     {status} {name:<28s} {size:>8s}")
