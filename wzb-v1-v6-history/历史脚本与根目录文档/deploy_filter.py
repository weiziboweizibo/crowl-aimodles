import subprocess, base64, time

def ssh21(cmd, timeout=30):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.stderr.strip()

# 读取本地脚本
with open(r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\build_521gb_dataset.py', 'r', encoding='utf-8') as f:
    script_content = f.read()

encoded = base64.b64encode(script_content.encode('utf-8')).decode()

print("部署521GB数据集筛选脚本到服务器...\n")

# Step 1: 写入脚本
out, err = ssh21(f'''
mkdir -p MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb
echo "{encoded}" | base64 -d > MOUNT_ROOT/新加卷/v42_dataset_raw/build_521gb.py
chmod +x MOUNT_ROOT/新加卷/v42_dataset_raw/build_521gb.py
echo "SCRIPT_OK $(wc -c < MOUNT_ROOT/新加卷/v42_dataset_raw/build_521gb.py) bytes"
''')
print(f"写入: {out}")

# Step 2: 检查依赖
print("\n检查Python依赖...")
out2, err2 = ssh21('python3 -c "import pyarrow; import pandas; print(pyarrow.__version__, pandas.__version__)" 2>&1')
if 'No module' in out2 or 'ModuleNotFoundError' in out2 or err2:
    print(f"缺少依赖, 安装中...")
    out3, _ = ssh21('pip3 install pyarrow pandas -q 2>&1 | tail -3', timeout=120)
    print(f"安装结果: {out3}")
else:
    print(f"依赖已就绪: {out2}")

# Step 3: 后台运行
print("\n启动筛选(后台模式)...")
out4, err4 = ssh21(r'''
cd MOUNT_ROOT/新加卷/v42_dataset_raw
nohup python3 build_521gb.py > v42_train_521gb/console.log 2>&1 &
echo "PID=$!"
sleep 3
ps aux | grep "[b]uild_521gb" | grep -v grep | head -1 || echo "NOT_RUNNING"
''')
print(f"启动: {out4}")

# 等待后检查初始日志
time.sleep(15)

out5, _ = ssh21('ps aux | grep "[b]uild_521gb" | grep -v grep | wc | awk "{print $1}"; head -20 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null || echo "(无日志)"')
print(f"\n状态检查:\n{out5}")
