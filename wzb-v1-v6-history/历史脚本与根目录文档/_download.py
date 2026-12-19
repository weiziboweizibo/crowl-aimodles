"""Download server files via subprocess SSH"""
import subprocess, os

server = "REDACTED_USER@REDACTED_GPU_HOST"
ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
files = [
    ("/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py",
     r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\train_server.py"),
    ("/REDACTED_HOME/minimind-o-master/launch_v2_04b_textonly.py",
     r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\launch_server.py"),
]

for remote, local in files:
    print(f"Downloading {remote} ...")
    result = subprocess.run(
        [ssh, "-p", "22", server, f"cat {remote}"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        with open(local, 'w', encoding='utf-8') as f:
            f.write(result.stdout)
        print(f"  OK: {len(result.stdout)} bytes -> {os.path.basename(local)}")
    else:
        print(f"  FAIL: {result.stderr[:200]}")
