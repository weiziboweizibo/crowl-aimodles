import subprocess
# Kill all python training processes
result = subprocess.run(['ps', 'aux'], capture_output=True, text=True)
pids = []
for line in result.stdout.split('\n'):
    if 'python' in line and ('train_v52' in line or 'launch_v2' in line):
        parts = line.split()
        if len(parts) >= 2:
            pids.append(parts[1])
for pid in pids:
    subprocess.run(['kill', '-9', pid], capture_output=True)
    print(f"Killed PID {pid}")
print(f"Total killed: {len(pids)}")
