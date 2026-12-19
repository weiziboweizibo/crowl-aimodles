import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Stop any existing training
print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(2)

# Start T2A training
print("\nStarting T2A training with updated backend...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 't2a'}, timeout=30)
print(f"Start response: {r.json()}")

if not r.json().get('success'):
    print("Failed to start training")
    exit(1)

print("Training started successfully!")
print("\nMonitoring training for 30 seconds...")

for i in range(6):
    time.sleep(5)
    print(f"\n--- Check {i+1}/6 (after {5*(i+1)}s) ---")
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=10)
    proc = r.json()
    print(f"Process: {'RUNNING' if proc['data']['running'] else 'STOPPED'} (count: {proc['data']['count']})")
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=10', timeout=10)
    log = r.json()
    if log.get('success'):
        content = log['data']['content']
        lines = content.strip().split('\n')
        print(f"Log lines: {len(lines)}")
        if 'Epoch:' in content:
            print(f"✓ Training progress found!")
            for line in lines[-3:]:
                if 'Epoch:' in line:
                    print(f"  {line}")
        else:
            print(f"Latest log: {lines[-2:] if len(lines) > 1 else lines}")
