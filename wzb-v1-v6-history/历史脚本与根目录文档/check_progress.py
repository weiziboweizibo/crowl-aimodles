import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=30):
    try:
        stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode('utf-8', errors='ignore')
        err = stderr.read().decode('utf-8', errors='ignore')
        return out.strip(), err.strip()
    except Exception as e:
        return '', str(e)

print('='*60)
print('DOWNLOAD PROGRESS REPORT -', time.strftime('%Y-%m-%d %H:%M:%S'))
print('='*60)

# 1. Process check
out, _ = r('ps aux | grep -E "(python3|wget)" | grep -v grep | wc -l')
print(f'\nRunning processes: {out}')

if int(out) > 0:
    out2, _ = r('ps aux | grep -E "(python3|wget)" | grep -v grep')
    print('Active processes:')
    for line in out2.split('\n')[:10]:
        if line:
            print(f'  {line}')

# 2. Disk usage
out, _ = r('df -h NAS_VOLUME/科研素材/v42_infinite_dataset/raw/')
lines = out.split('\n')
for l in lines:
    print(f'Disk: {l}')

# 3. Phase sizes (quick stats)
print('\nPhase data sizes:')
phases = [
    ('a_dialogue', 'A-Dialogue'),
    ('a_tts', 'A-TTS'),
    ('a_music', 'A-Music'),
    ('a_augment', 'A-Augment'),
    ('b_text', 'B-Text'),
    ('c_code', 'C-Code'),
    ('d_dialects', 'D-Dialects'),
]

for dir_name, label in phases:
    out, err = r(f'du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/{dir_name} 2>/dev/null', timeout=15)
    if out:
        print(f'  {label}: {out}')
    else:
        out2, _ = r(f'ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/{dir_name}/ 2>/dev/null | wc -l')
        print(f'  {label}: ({out2} sub-items, du timed out)')

# 4. Recent logs
print('\nRecent download logs:')
out, _ = r('ls -lt /tmp/hf_download/*.log 2>/dev/null | head -5')
if out:
    for line in out.split('\n'):
        if line.strip():
            logfile = line.split()[-1]
            tail_out, _ = r(f'tail -2 {logfile}', timeout=10)
            print(f'  [{logfile.split("/")[-1]}] {tail_out[:120]}')

# 5. Large downloaded files
print('\nLarge downloaded files (>100MB):')
out, _ = r('find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -type f -size +100M 2>/dev/null | head -20')
if out:
    count = len(out.split('\n'))
    print(f'  Found {count} large files')
else:
    print('  No large files found')

ssh.close()
