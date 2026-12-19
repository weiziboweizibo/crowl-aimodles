#!/usr/bin/env python3
import requests
import time

SERVER = "http://REDACTED_REMOTE_HOST:5000"

# 1. 停止现有训练
print("[1/4] Stopping existing training...")
try:
    resp = requests.post(f"{SERVER}/api/training/stop", json={"type": "all"}, timeout=10)
    print(f"   Result: {resp.json().get('message', 'OK')}")
except Exception as e:
    print(f"   Skip: {e}")

time.sleep(5)  # Wait for port release

# 2. Start DeepSpeed training
print("\n[2/4] Starting brillm_a2a_full_deepspeed (DeepSpeed ZeRO-Offload)...")
try:
    resp = requests.post(f"{SERVER}/api/training/start",
                       json={"type": "brillm_a2a_full_deepspeed"},
                       timeout=15)
    result = resp.json()
    
    if result.get('success'):
        print(f"   SUCCESS! Training started")
        print(f"   Log file: {result.get('log_file', 'N/A')}")
    else:
        print(f"   FAILED: {result.get('error', result)}")
        exit(1)
        
except Exception as e:
    print(f"   ERROR: {e}")
    exit(1)

# 3. Monitor for 45 seconds
print("\n[3/4] Monitoring training (45 seconds)...")
for i in range(9):
    time.sleep(5)
    
    # Check log file
    try:
        import subprocess
        result = subprocess.run(
            ['ssh', 'REDACTED_USER@REDACTED_REMOTE_HOST', 
             'tail -20 DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log 2>/dev/null'],
            capture_output=True, text=True, timeout=10
        )
        if result.stdout:
            lines = result.stdout.strip().split('\n')
            # Find key info
            for line in lines[-5:]:
                if any(kw in line for kw in ['DeepSpeed', 'ZeRO', 'deepspeed', 'OFFLOAD', '✅', '❌']):
                    print(f"   [{(i+1)*5}s] {line.strip()}")
    except Exception as e:
        pass

# 4. Check final status
print("\n[4/4] Final verification...")
try:
    result = subprocess.run(
        ['ssh', 'REDACTED_USER@REDACTED_REMOTE_HOST',
         'tail -50 DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log 2>/dev/null | grep -E "(DeepSpeed|ZeRO|Model Params|Epoch|ERROR|Traceback)" | tail -10'],
        capture_output=True, text=True, timeout=10
    )
    if result.stdout:
        print("   Key logs:")
        for line in result.stdout.strip().split('\n'):
            print(f"     {line}")
except Exception as e:
    print(f"   Check error: {e}")

print("\n" + "="*60)
print("Test completed!")
print("="*60)
