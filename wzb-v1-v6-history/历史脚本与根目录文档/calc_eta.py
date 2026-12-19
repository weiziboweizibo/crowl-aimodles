import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 快速获取当前数据
print("获取实时数据...")
out = ssh21(r'''du -sh DISK_ROOT/v42_dataset_raw/ && echo "---" && du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh && echo "---" && ps aux | grep "[t]ar xf" | grep -v grep | wc -l && echo "---" && df -h DISK_ROOT | tail -1''')

print(out)

# ===== 基于已知数据估算 =====
# 已知:
#   源端总量 = 5.7 TB (之前确认过)
#   09:14 时 = 29GB
#   09:18 时 = 51GB
#   4分钟增长 = 22GB (但含之前已有27GB的a_a1_zh_dialogue)
#   实际新增传输 = 51-27 = 24GB 在约5分钟内(09:13启动到09:18)

SOURCE_TB = 5.7
ALREADY_HAD_GB = 27  # a_a1_zh_dialogue是之前测试时传的

lines = out.split('\n')
total_line = lines[0] if lines else ""
current_gb_str = total_line.split('\t')[0] if '\t' in total_line else "0"
try:
    current_gb = float(current_gb_str.replace('G',''))
except:
    current_gb = 51

transferred_new_gb = current_gb - ALREADY_HAD_GB
remaining_tb = SOURCE_TB - (current_gb / 1024)

# 从09:13:38启动到现在的时间
now_ts = time.time()
# 启动时间大约 09:13:38
start_h, start_m, start_s = 9, 13, 38
elapsed_min = (now_ts - time.mktime((2026,5,30,start_h,start_m,start_s,0,0,0,-1))) / 60

if elapsed_min > 0 and transferred_new_gb > 0:
    speed_mb_s = (transferred_new_gb * 1024) / (elapsed_min * 60)
    speed_gb_h = transferred_new_gb / elapsed_min
    
    remaining_sec = remaining_tb * 1024 * 1024 / speed_mb_s if speed_mb_s > 0 else 0
    remaining_h = remaining_sec / 3600

    finish_time = time.localtime(time.time() + remaining_sec)

    print(f"\n{'='*55}")
    print(f"📊 传输完成时间估算")
    print(f"{'='*55}")
    print(f"  源端总量:     {SOURCE_TB} TB")
    print(f"  目标端已写:   {current_gb:.1f} GB ({ALREADY_HAD_GB}GB为预存)")
    print(f"  新增已传输:   {transferred_new_gb:.1f} GB")
    print(f"  剩余待传输:   {remaining_tb:.2f} TB ({remaining_tb*1024:.0f} GB)")
    print(f"  已用时间:     {elapsed_min:.1f} 分钟")
    print(f"  ───────────────────────────────")
    print(f"  ⚡ 实际速度:   {speed_mb_s:.1f} MB/s ({speed_gb_h:.1f} GB/h)")
    print(f"  ───────────────────────────────")
    print(f"  ⏱️  预计剩余:   {remaining_h:.1f} 小时")
    if remaining_h < 24:
        print(f"  🎯 预计完成:   {time.strftime('%H:%M', finish_time)} (今天)")
    elif remaining_h < 48:
        print(f"  🎯 预计完成:   明天 {time.strftime('%H:%M', finish_time)}")
    else:
        days = int(remaining_h // 24)
        hr = remaining_h % 24
        print(f"  🎯 预计完成:   约{days}天{hr:.0f}小时后")
    print(f"{'='*55}")
else:
    print("\n无法估算(数据不足)")
