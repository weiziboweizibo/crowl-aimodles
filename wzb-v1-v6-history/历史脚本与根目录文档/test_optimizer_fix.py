#!/usr/bin/env python3
import requests
import time
import subprocess
import sys

SERVER = "http://REDACTED_REMOTE_HOST:5000"

print("=" * 70)
print("Testing BriLLM A2A Full+DS Training (Optimizer Fix)")
print("=" * 70)

# 1. Stop any existing training
print("\n[1/4] Stopping existing training...")
try:
    r = requests.post(f"{SERVER}/api/training/stop", json={"type": "all"}, timeout=10)
    print(f"   {r.json().get('message', 'OK')}")
except Exception as e:
    print(f"   Skipped: {e}")

time.sleep(3)

# 2. Start DeepSpeed training via API
print("\n[2/4] Starting brillm_a2a_full_deepspeed...")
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
        sys.exit(1)
except Exception as e:
    print(f"   ❌ ERROR: {e}")
    sys.exit(1)

# 3. Monitor for 60 seconds
print("\n[3/4] Monitoring for 60 seconds...")
success_markers = []
error_found = False

for i in range(12):
    time.sleep(5)
    
    # Check server log directly
    try:
        proc = subprocess.run(
            ['ssh', 'REDACTED_USER@REDACTED_REMOTE_HOST',
             'tail -50 DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log 2>/dev/null'],
            capture_output=True, text=True, timeout=10
        )
        
        if proc.stdout:
            lines = proc.stdout.strip().split('\n')
            # Look for key markers
            for line in lines[-15:]:
                if any(kw in line for kw in ['DeepSpeed初始化成功', 'ZeRO Stage', 
                                            'Epoch:', 'gpu:', 'DataLoader ready',
                                            'optimizer']):
                    # Avoid duplicate printing
                    marker = line.strip()[:120]
                    if marker not in success_markers:
                        success_markers.append(marker)
                        print(f"   [{(i+1)*5}s] ✅ {marker}")
                        
                        # If we see Epoch log with gpu, it's fully working!
                        if 'Epoch:' in line and 'gpu:' in line:
                            print("\n" + "="*70)
                            print("🎉🎉🎉 DEEPSPEED TRAINING FULLY WORKING!")
                            print("   - Optimizer fix successful")
                            print("   - GPU utilization monitoring active")
                            print("="*70)
                            sys.exit(0)
                
                # Check for errors
                if 'Traceback' in line or 'ERROR' in line or 'Exception' in line:
                    if not error_found:
                        error_found = True
                        print(f"   [{(i+1)*5}s] ⚠️  Error detected: {line.strip()[:150]}")
                        
                        # Check if it's the same optimizer error
                        if 'ZeRORuntimeException' in line or 'client provided optimizer' in line:
                            print("   ❌ SAME OPTIMIZER ERROR - Fix failed!")
                            
    except Exception as e:
        pass

# 4. Final status check
print("\n[4/4] Final status check...")
try:
    proc = subprocess.run(
        ['ssh', 'REDACTED_USER@REDACTED_REMOTE_HOST',
         'tail -100 DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log 2>/dev/null | grep -E "(DeepSpeed|ZeRO|Model Params|Epoch|ERROR|Traceback|optimizer|AdamW)" | tail -20'],
        capture_output=True, text=True, timeout=10
    )

    if proc.stdout:
        print("   Key logs found:")
        for line in proc.stdout.strip().split('\n')[:15]:
            print(f"      {line}")
            
        # Check if optimizer error is gone
        if 'ZeRORuntimeException' in proc.stdout and 'client provided optimizer' in proc.stdout:
            print("\n❌ OPTIMIZER ERROR STILL EXISTS!")
            print("   The fix did not work. Need to investigate further.")
            sys.exit(1)
        elif 'DeepSpeed初始化成功' in proc.stdout:
            print("\n✅ DeepSpeed initialized successfully!")
            print("   Optimizer configuration working correctly.")
        elif 'Epoch:' in proc.stdout:
            print("\n✅ Training is running!")
            
except Exception as e:
    print(f"   Could not check logs: {e}")

print("\n" + "=" * 70)
print("Test completed - check above for results")
print("=" * 70)
