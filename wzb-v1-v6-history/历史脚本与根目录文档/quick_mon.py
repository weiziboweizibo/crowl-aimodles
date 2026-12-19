import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=30):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

out, _ = ssh(r"""
echo "$(date '+%H:%M:%S')"
echo "---PROC---"
ps aux | grep '[p]ython' | grep -v grep | wc -l
ps aux | grep '[p]ython' | grep -v grep | sort -t'=' -k2 -rn | head -5 | awk '{printf "CPU=%s MEM=$s\n", $3, $4}'
echo "---DL---"
for n in voxpopuli thestack_v3 chatbot_arena; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    [ -f "$f" ] && printf "[%s] %s\n" "$n" "$(tail -1 "$f" 2>/dev/null)"
done
echo "---SIZE---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/
df -h NAS_VOLUME/ | tail -1
""", t=35)
print(out)
