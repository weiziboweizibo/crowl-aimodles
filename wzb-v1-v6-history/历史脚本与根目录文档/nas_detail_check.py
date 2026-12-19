import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=60)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    return out.strip(), err.strip()

print("=" * 70)
print("b_text/ 子目录及大小:")
print("=" * 70)
o, e = run(f"for d in {BASE}/b_text/*/; do echo \"$(du -sh '$d' 2>/dev/null)\"; done | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("c_code/ 子目录及大小:")
print("=" * 70)
o, e = run(f"for d in {BASE}/c_code/*/; do echo \"$(du -sh '$d' 2>/dev/null)\"; done | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("d_dialects/ 子目录及大小:")
print("=" * 70)
o, e = run(f"for d in {BASE}/d_dialects/*/; do echo \"$(du -sh '$d' 2>/dev/null)\"; done | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("a_music/ 子目录及大小:")
print("=" * 70)
o, e = run(f"for d in {BASE}/a_music/*/; do echo \"$(du -sh '$d' 2>/dev/null)\"; done | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("a2_tts_parallel/ 子目录及大小:")
print("=" * 70)
o, e = run(f"for d in {BASE}/a2_tts_parallel/*/; do echo \"$(du -sh '$d' 2>/dev/null)\"; done | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("a3_music_env/ 子目录及大小:")
print("=" * 70)
o, e = run(f"for d in {BASE}/a3_music_env/*/; do echo \"$(du -sh '$d' 2>/dev/null)\"; done | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("a_a1_zh_dialogue / a_a1_en_dialogue / a_a1_multi_dialogue 内容:")
print("=" * 70)
for d in ["a_a1_zh_dialogue", "a_a1_en_dialogue", "a_a1_multi_dialogue", "phase_a_audio", "phase_b_text", "phase_c_code", "phase_d_dialect"]:
    o, e = run(f"ls -la {BASE}/{d}/ 2>/dev/null")
    print(f"\n--- {d}/ ---")
    print(o if o else "(empty)")

print("\n" + "=" * 70)
print("空目录或极小目录 (<10MB):")
print("=" * 70)
cmd = f"find {BASE} -maxdepth 3 -type d | while read d; do sz=$(du -sb \"$d\" 2>/dev/null | cut -f1); if [ \"$sz\" -lt 10485760 ]; then echo \"$sz $d\"; fi; done | sort -n | head -40"
o, e = run(cmd)
print(o if o else "(none)")

ssh.close()
