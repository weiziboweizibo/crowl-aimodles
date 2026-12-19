import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(5)

print("\nStarting BriLLM T2A Mini training (batch_size=4)...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 'brillm_t2a'}, timeout=30)
print(f"Start response: {r.json()}")

if r.json().get('success'):
    print("Waiting 45 seconds for training to initialize and run first steps...")
    time.sleep(45)
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=50', timeout=15)
    log = r.json()
    if log.get('success'):
        content = log['data']['content']
        print(f"\n=== Log Output (last 2000 chars) ===")
        print(content[-2000:] if len(content) > 2000 else content)
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=15)
    proc = r.json()
    print(f"\nProcess status: {proc['data']}")
    
    if proc['data']['running']:
        # Check GPU
        r = requests.get(f'{BASE}/api/gpu', timeout=15)
        gpu = r.json()
        if gpu.get('success'):
            data = gpu['data']
            print(f"GPU: {data.get('utilization', 'N/A')}%, Memory: {data.get('memory_used', 'N/A')}/{data.get('memory_total', 'N/A')}")
        
        # Check progress
        r = requests.get(f'{BASE}/api/progress', timeout=15)
        prog = r.json()
        if prog.get('success'):
            print(f"Progress: {prog['data']}")
        
        print("\n✓ BriLLM training is RUNNING successfully!")
else:
    print("Failed to start!")
