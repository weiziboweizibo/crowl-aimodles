import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

print("Testing BriLLM A2A Full (port 29573)...")
print("=" * 50)

# Start training
r = requests.post(f'{BASE}/api/training/start', json={'type': 'brillm_a2a_full'}, timeout=30)
print(f"Start response: {r.json()}")

if r.json().get('success'):
    print("Waiting 20 seconds for initialization...")
    time.sleep(20)
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=30', timeout=15)
    log = r.json()
    if log.get('success'):
        content = log['data']['content']
        if 'address already in use' in content:
            print("❌ Port conflict still exists!")
            print(content[-500:])
        elif 'Traceback' in content:
            print("⚠️ Training error:")
            print(content[-800:])
        else:
            print("✓ Training started successfully!")
            print(f"Log (last 600 chars):")
            print(content[-600:] if len(content) > 600 else content)
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=15)
    proc = r.json()
    print(f"\nProcess status: {proc['data']}")
    
    # Check GPU
    r = requests.get(f'{BASE}/api/gpu', timeout=15)
    gpu = r.json()
    if gpu.get('success'):
        data = gpu['data']
        print(f"GPU: {data.get('utilization', 'N/A')}%, Memory: {data.get('memory_used', 'N/A')}/{data.get('memory_total', 'N/A')}")
else:
    print(f"Failed to start: {r.json()}")
