import paramiko
import sys

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

try:
    ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
    print("=== NAS Connected ===\n")

    base = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

    # 1. Check FLEURS directory structure
    print("--- [1] FLEURS Directory Structure ---")
    cmd = f"ls -la {base}/ 2>/dev/null"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    print(stdout.read().decode().strip())

    # 2. Count files in data/ subdirectory
    print("\n--- [2] data/ file count ---")
    cmd = f"find {base}DATA_ROOT/ -type f 2>/dev/null | wc -l"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    data_files = stdout.read().decode().strip()
    print(f"  Files in data/: {data_files}")

    # 3. Count files in parquet-data/
    print("\n--- [3] parquet-data/ file count ---")
    cmd = f"find {base}/parquet-data/ -type f 2>/dev/null | wc -l"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    parquet_files = stdout.read().decode().strip()
    print(f"  Files in parquet-data/: {parquet_files}")

    # 4. Check total size of each
    print("\n--- [4] Size breakdown ---")
    cmd = f"du -sh {base}DATA_ROOT/ {base}/parquet-data/ {base}/.cache/ 2>/dev/null"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    print(stdout.read().decode().strip())

    # 5. Check for .incomplete or .tmp files (signs of interrupted download)
    print("\n--- [5] Incomplete/temp files check ---")
    cmd = f"find {base}/ -name '*.incomplete' -o -name '*.tmp' -o -name '*.part' 2>/dev/null | head -20"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    out = stdout.read().decode().strip()
    if out:
        print(f"  Found incomplete files:\n{out}")
    else:
        print("  No incomplete files found")

    # 6. Check if there's a .huggingface metadata
    print("\n--- [6] HuggingFace metadata ---")
    cmd = f"ls -la {base}/.cache/ 2>/dev/null; cat {base}/.cache/*.json 2>/dev/null | head -20"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    print(stdout.read().decode().strip() or "No cache metadata")

    # 7. Check what languages are downloaded
    print("\n--- [7] Languages in data/ ---")
    cmd = f"ls {base}DATA_ROOT/ 2>/dev/null | head -30"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    langs = stdout.read().decode().strip().split('\n')
    print(f"  Total language dirs: {len([l for l in langs if l.strip()])}")
    for l in langs[:30]:
        if l.strip():
            print(f"    {l}")
    if len(langs) > 30:
        print(f"    ... and {len(langs)-30} more")

    # 8. Check hf CLI availability
    print("\n--- [8] HF CLI path ---")
    cmd = "which hf 2>/dev/null || find / -name 'hf' -type f 2>/dev/null | head -5 || echo 'hf not found as command'"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    print(stdout.read().decode().strip())
    
    cmd = "pip3 show huggingface_hub 2>/dev/null | grep -E '(Version|Location)'"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    print(stdout.read().decode().strip() or "huggingface_hub not installed via pip")

except Exception as e:
    print(f"ERROR: {e}")
finally:
    ssh.close()
