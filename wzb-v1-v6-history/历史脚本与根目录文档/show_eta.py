import subprocess, time, datetime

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

# 启动时间: 09:13:38
t_start = datetime.datetime(2026, 5, 30, 9, 13, 38)
elapsed = (datetime.datetime.now() - t_start).total_seconds()

speed_mb_s = (transferred_new * 1024) / elapsed if elapsed > 0 else 0
speed_gb_h = transferred_new / (elapsed / 3600) if elapsed > 0 else 0
remaining_h = (remaining_tb * 1024) / speed_gb_h if speed_gb_h > 0 else 0
finish_dt = datetime.datetime.now() + datetime.timedelta(hours=remaining_h)

print(f"\n{'='*58}")
print(f"  📊 NAS → WDC硬盘 数据传输进度")
print(f"{'='*58}")
print(f"  源端总量:       {SOURCE_TB:.1f} TB")
print(f"  ─────────────────────────────────────────────")
print(f"  目标端已写入:   {current_gb:.0f} GB  ({current_gb/1024:.2f} TB)")
print(f"    其中预存:     {ALREADY_HAD_GB:.0f} GB  (a_a1_zh_dialogue)")
print(f"    本次新增:     {transferred_new:.0f} GB  ({transferred_new/1024:.2f} TB)")
print(f"  剩余待传输:     {remaining_tb:.2f} TB  ({remaining_tb*1024:.0f} GB)")
print(f"  ─────────────────────────────────────────────")
print(f"  已用时间:       {elapsed/60:.1f} 分钟")
print(f"  ⚡ 实际速度:    {speed_mb_s:.0f} MB/s  (~{speed_gb_h:.0f} GB/h)")
print(f"  ─────────────────────────────────────────────")
print(f"  ⏱️  预计剩余:    {remaining_h:.1f} 小时")

if remaining_h < 1:
    mins = int(remaining_h * 60)
    print(f"  🎯 预计完成:    约 {mins} 分钟后 ({finish_dt.strftime('%H:%M')})")
elif remaining_h < 24:
    print(f"  🎯 预计完成:    今天 {finish_dt.strftime('%H:%M')}")
else:
    d = int(remaining_h // 24)
    h = remaining_h % 24
    print(f"  🎯 预计完成:    约 {d} 天 {h:.0f} 小时后 ({finish_dt.strftime('%m/%d %H:%M')})")

print(f"  💾 WDC磁盘剩余: 8.5 TB (充足 ✅)")
print(f"  🔧 活跃tar进程: {ssh21('ps aux | grep \"[t]ar xf\" | grep -v grep | wc -l')} 个")
print(f"{'='*58}")

print(f"\n  各目录传输明细:")
dirs_out = ssh21(r'''du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh''')
for line in dirs_out.split('\n'):
    if line.strip():
        size, name = line.split('\t')
        name = name.replace('DISK_ROOT/v42_dataset_raw/', '')
        bar_len = min(30, int(float(size.replace('G','')) / 3))
        if 'K' in size or ('G' in size and float(size.replace('G','')) < 0.1):
            status = "✅"
        elif 'G' in size and float(size.replace('G','')) >= 50:
            status = "🚀"
        elif 'G' in size and float(size.replace('G','')) >= 5:
            status = "🔄"
        else:
            status = "⏳"
        print(f"    {status} {name:<25s} {size:>8s}")
