#!/usr/bin/env python3
"""Upload 0.4B model files to server"""
import subprocess
import sys
import os
import base64
import tempfile

FILES = [
    {
        "local": r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\minimind-o-master\model\model_v52_04b.py",
        "remote": "/REDACTED_HOME/minimind-o-master/model/model_v52_04b.py",
        "name": "Model"
    },
    {
        "local": r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\minimind-o-master\trainer\train_v52_04b.py",
        "remote": "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b.py",
        "name": "Trainer"
    },
    {
        "local": r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\minimind-o-master\launch_v2_04b.py",
        "remote": "/REDACTED_HOME/minimind-o-master/launch_v2_04b.py",
        "name": "Launcher"
    },
]

SERVER = "REDACTED_USER@REDACTED_GPU_HOST"
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"

def upload_file(local_path, remote_path, name):
    print(f"\n{'='*60}")
    print(f"[{name}] Uploading: {os.path.basename(local_path)}")
    
    with open(local_path, 'rb') as f:
        file_data = f.read()
    
    file_size = len(file_data)
    print(f"  Size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
    
    encoded = base64.b64encode(file_data).decode('utf-8')
    tmp_remote = f"/tmp/{os.path.basename(remote_path)}_b64.txt"
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.b64', delete=False, encoding='utf-8') as f:
        f.write(encoded)
        tmp_local = f.name
    
    try:
        scp_result = subprocess.run(
            [SCP, tmp_local, f'{SERVER}:{tmp_remote}'],
            capture_output=True, text=True, timeout=120
        )
        
        if scp_result.returncode != 0:
            print(f"  ❌ SCP error: {scp_result.stderr}")
            return False
        
        decode_cmd = f"base64 -d {tmp_remote} > {remote_path} && chmod 644 {remote_path} && rm -f {tmp_remote} && echo 'OK'"
        result = subprocess.run([SSH, SERVER, decode_cmd], capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0 or 'OK' not in result.stdout:
            print(f"  ❌ Decode error: {result.stderr}")
            return False
        
        vresult = subprocess.run([SSH, SERVER, f"wc -l {remote_path}"], capture_output=True, text=True)
        print(f"  ✅ Uploaded: {vresult.stdout.strip()}")
        return True
        
    finally:
        os.unlink(tmp_local)

def main():
    print("=" * 60)
    print("📦 Uploading 0.4B Nano Model Files to Server")
    print(f"   Server: {SERVER}")
    print("=" * 60)
    
    success_count = 0
    for file_info in FILES:
        if upload_file(file_info["local"], file_info["remote"], file_info["name"]):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"✅ Upload complete: {success_count}/{len(FILES)} files")
    print(f"{'='*60}")
    return success_count == len(FILES)

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
