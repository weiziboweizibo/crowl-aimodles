#!/usr/bin/env python3
import requests
import time
import subprocess

SERVER = "http://REDACTED_REMOTE_HOST:5000"

print("=" * 70)
print("Testing BriLLM A2A Full+DS Training (with fix)")
print("=" * 70)

# 1. Stop any existing training
print("\n[1/3] Stopping existing training...")
try:
    r = requests.post(f"{SERVER}/api/training/stop", json={"type": "all"}, timeout=10)
    print(f"   {r.json().get('message', 'OK')}")
except:
    print("   Skipped")

time.sleep(5)

# 2. Start DeepSpeed training via API
print("\n[2/3] Starting brillm_a2a_full_deepspeed...")
try:
    r = requests.post(f"{SERVER}/api/training/start",
                     json={"type": "brillm_a2a_full_deepspeed"},
                     timeout=15)
    result = r.json()
    
    if result.get('success'):
        print(f"   ✅ SUCCESS! Training started")
        print(f"   Log file: {result.get('log_file', 'N/A')}")
    else:
        print(f"   ❌ FAILED: {result}")
        exit(1)
except Exception as e:
    print(f"   ❌ ERROR: {e}")
    exit(1)

# 3. Monitor for 50 seconds
print("\n[3/3] Monitoring for 50 seconds...")
for i in range(10):
    time.sleep(5)
    
    # Check server log directly
    try:
        proc = subprocess.run(
            ['ssh', 'REDACTED_USER@REDACTED_REMOTE_HOST',
             'tail -30 DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log 2>/dev/null'],
             capture_output=True, text=True, timeout=10
        )
        
        if proc.stdout:
            lines = proc.stdout.strip().split('\n')
            # Look for key markers
            for line in lines[-10:]:
                if any(kw in line for kw in ['DeepSpeed', 'ZeRO', 'Model Params', 'Epoch:', 
                                            '✅', 'gpu:', 'DataLoader ready']):
                    print(f"   [{(i+1)*5}s] {line.strip()[:100]}")
                    
                    # If we see Epoch log with gpu, it's fully working!
                    if 'Epoch:' in line and 'gpu:' in line:
                        print("\n" + "="*70)
                        print("🎉🎉🎉 DEEPSPEED TRAINING FULLY WORKING!")
                        print("="*70)
                        import sys
                        sys.exit(0)
    except Exception as e:
        pass

print("\n[CHECK] Checking final status...")
proc = subprocess.run(
    ['ssh', 'REDACTED_USER@REDACTED_REMOTE_HOST',
     'tail -50 DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log 2>/dev/null | grep -E "(DeepSpeed|ZeRO|Model Params|Epoch|ERROR|Traceback)" | tail -15'],
    capture_output=True, text=True, timeout=10
)

if proc.stdout:
    print("   Key logs found:")
    for line in proc.stdout.strip().split('\n')[:10]:
        print(f"      {line}")

print("\n" + "="*70)
print("Test completed - check above for results")
print("="*70)
