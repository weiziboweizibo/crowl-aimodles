import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

# c_code 快速检查
print("💻 C-代码:")
c_big = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -gt 104857600 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn")
if c_big:
    total_c = 0
    for line in c_big.split('\n'):
        p = line.split(' ', 1)
        if len(p)==2:
            gb = int(p[0])/1073741824
            total_c += gb
            print(f"   ✅ {gb:.1f} GB  {p[1]}")
    print(f"   合计: {total_c:.1f} GB")
else:
    print("   (无>100MB的目录)")

c_all = r("ls -d NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/ 2>/dev/null | wc -l")
c_empty = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -lt 1048576 ]; then echo x; fi; done | wc -l")
print(f"   总子目录: {c_all}, 有数据: ~{int(c_all)-int(c_empty) if c_all.isdigit() and c_empty.isdigit() else '?'}, 空: {c_empty}")

# d_dialects 快速检查  
print("\n🗣️ D-方言:")
d_big = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -gt 104857600 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn")
if d_big:
    total_d = 0
    for line in d_big.split('\n'):
        p = line.split(' ', 1)
        if len(p)==2:
            gb = int(p[0])/1073741824
            total_d += gb
            print(f"   ✅ {gb:.1f} GB  {p[1]}")
    print(f"   合计: {total_d:.1f} GB")

d_all = r("ls -d NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/*/ 2>/dev/null | wc -l")

# b_text 空目录完整列表
print("\n📖 B-文本 空目录完整列表(95个):")
b_empty = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -lt 1048576 ]; then echo \"$(basename $d)\"; fi; done | sort")
if b_empty:
    all_e = b_empty.split('\n')
    print(f"  共{len(all_e)}个空目录:")
    for name in all_e:
        print(f"    ⬚ {name}")

# a_music 空目录
print("\n🎵 A-音乐 空目录(19个):")
m_empty = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -lt 1048576 ]; then echo \"$(basename $d)\"; fi; done | sort")
if m_empty:
    for name in m_empty.split('\n'):
        print(f"    ⬚ {name}")

# a2_tts
print("\n🔊 A2-TTS:")
tts_big = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -gt 52428800 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn")
if tts_big:
    for line in tts_big.split('\n'):
        p = line.split(' ', 1)
        if len(p)==2:
            print(f"   ✅ {int(p[0])/1073741824:.1f} GB  {p[1]}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()
