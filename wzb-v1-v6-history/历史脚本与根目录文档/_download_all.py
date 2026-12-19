import paramiko, os, time, sys

REMOTE_BASE = '/REDACTED_HOME/minimind-o-master'
LOCAL_BASE = r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE'

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_GPU_HOST', port=22, username='REDACTED_USER')
sftp = ssh.open_sftp()

def download(remote_path, local_path):
    """Download a single file with progress"""
    print(f'  Downloading: {os.path.basename(remote_path)}')
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    sftp.get(remote_path, local_path)
    size_mb = os.path.getsize(local_path) / 1048576
    print(f'  Done: {local_path} ({size_mb:.1f} MB)')

# === 1. Model code (small files) ===
print('=== 1/4: Downloading model code ===')
files_to_download = [
    ('model/model_v52_04b_textonly.py', 'minimind-o-master/model/model_v52_04b_textonly.py'),
    ('model/tokenizer.json', 'minimind-o-master/model/tokenizer.json'),
    ('model/tokenizer_config.json', 'minimind-o-master/model/tokenizer_config.json'),
]
for remote_rel, local_rel in files_to_download:
    remote_full = f'{REMOTE_BASE}/{remote_rel}'
    local_full = f'{LOCAL_BASE}/{local_rel}'
    try:
        download(remote_full, local_full)
    except Exception as e:
        print(f'  ERROR downloading {remote_rel}: {e}')

# === 2. HTML frontend ===
print('\n=== 2/4: Downloading frontend ===')
try:
    sftp.get(f'{REMOTE_BASE}/chat_app/static/index.html',
             f'{LOCAL_BASE}/chat_app/static/index.html')
    print('  Frontend downloaded OK')
except Exception as e:
    print(f'  ERROR: {e}')

# === 3. Checkpoint (large file - best_epoch_18.pt ~4.9GB) ===
print('\n=== 3/4: Downloading checkpoint (~5GB, this takes a while)... ===')
ckpt_remote = f'{REMOTE_BASE}/checkpoints_v52_04b_textonly/best_epoch_18.pt'
ckpt_local = f'{LOCAL_BASE}/chat_app/checkpoints/best_epoch_18.pt'

# Check if already exists locally
if os.path.exists(ckpt_local):
    local_size = os.path.getsize(ckpt_local)
    # Check remote size
    stdin, stdout, stderr = ssh.exec_command(f'stat -c%s {ckpt_remote}', timeout=10)
    remote_size = int(stdout.read().decode().strip())
    if local_size == remote_size:
        print(f'  Checkpoint already fully downloaded ({local_size/1048576:.1f} MB)')
    else:
        print(f'  Partial download found ({local_size/1048576:.1f}/{remote_size/1048576:.1f} MB), re-downloading...')
        os.remove(ckpt_local)
else:
    print('  Starting download...')

if not os.path.exists(ckpt_local):
    t0 = time.time()
    def progress(transferred, total):
        mb = transferred / 1048576
        total_mb = total / 1048576
        pct = transferred / total * 100
        elapsed = time.time() - t0
        speed_mb = (transferred / 1048576) / elapsed if elapsed > 0 else 0
        sys.stdout.write(f'\r  Progress: {mb:.0f}/{total_mb:.0f}MB ({pct:.1f}%) {speed_mb:.1f}MB/s')
        sys.stdout.flush()

    sftp.get(ckpt_remote, ckpt_local, callback=progress)
    elapsed = time.time() - t0
    final_mb = os.path.getsize(ckpt_local) / 1048576
    print(f'\n  Done! {final_mb:.1f} MB in {elapsed:.0f}s ({final_mb/elapsed:.1f} MB/s)')

sftp.close()

# === 4. Verify all files ===
print('\n=== 4/4: Verification ===')
required_files = [
    'minimind-o-master/model/model_v52_04b_textonly.py',
    'minimind-o-master/model/tokenizer.json',
    'minimind-o-master/model/tokenizer_config.json',
    'chat_app/static/index.html',
    'chat_app/checkpoints/best_epoch_18.pt',
]
for f in required_files:
    path = f'{LOCAL_BASE}/{f}'
    if os.path.exists(path):
        sz = os.path.getsize(path)
        unit = 'MB' if sz > 1048576 else 'KB'
        val = sz / 1048576 if sz > 1048576 else sz / 1024
        print(f'  OK: {f} ({val:.1f} {unit})')
    else:
        print(f'  MISSING: {f}')

ssh.close()
print('\nAll downloads complete!')
