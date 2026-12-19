import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(3)

print("\nStarting T2A training (with exec + append mode fix)...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 't2a'}, timeout=30)
print(f"Start response: {r.json()}")

if not r.json().get('success'):
    print("Failed to start")
    exit(1)

print("\nWaiting 2 minutes for training to complete...")
completed = False
for i in range(24):
    time.sleep(5)
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=10)
    proc = r.json()
    running = proc['data']['running']
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=20', timeout=10)
    log = r.json()
    content = log['data']['content'] if log.get('success') else ''
    
    # Check progress
    r = requests.get(f'{BASE}/api/progress', timeout=10)
    progress = r.json()
    
    if not running:
        print(f"\n✓ Training completed at {i*5+5}s!")
        print(f"Final progress: {progress.get('data', {})}")
        print(f"Last log lines:")
        for line in content.strip().split('\n')[-5:]:
            print(f"  {line}")
        completed = True
        break
    elif 'Epoch:' in content:
        for line in content.strip().split('\n'):
            if 'Epoch:' in line:
                latest_epoch = line
        print(f"  {i*5+5}s: Running - {latest_epoch[:80]}")
    else:
        lines = content.strip().split('\n')
        last_line = lines[-1] if lines else '...'
        print(f"  {i*5+5}s: {last_line[:80]}")

if not completed:
    print("\nTraining still running after 2 minutes")
    r = requests.get(f'{BASE}/api/processes', timeout=10)
    print(f"Process status: {r.json()['data']}")
