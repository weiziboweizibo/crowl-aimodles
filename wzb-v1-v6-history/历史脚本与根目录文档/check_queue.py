import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo "=== 1. HF进程实际在干什么？(检查CPU和网络) ==="
for pid in $(ps aux | grep 'hf download' | grep -v grep | awk '{print $2}'); do
    cpu=$(ps -p $pid -o %cpu --no-headers 2>/dev/null | tr -d ' ')
    mem=$(ps -p $pid -o %mem --no-headers 2>/dev/null | tr -d ' ')
    cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ' | head -c 120)
    # Check if process is doing network I/O
    net_r=$(cat /proc/$pid/io 2>/dev/null | grep read_bytes | awk '{print $2}')
    net_w=$(cat /proc/$pid/io 2>/dev/null | grep write_bytes | awk '{print $2}')
    printf "PID=%s CPU=%s%% MEM=%s%% NET_R=%sB NET_W=%sB\nCMD: %s\n" "$pid" "$cpu" "$mem" "${net_r:-0}" "${net_w:-0}" "$cmdline"
done

echo ""
echo "=== 2. 169-byte Wiki文件内容 (是不是错误页?) ==="
F="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_de.xml.bz2"
echo "Size: $(stat -c%s "$F") bytes"
head -c 500 "$F" 2>/dev/null | cat -v | head -5
echo ""

echo ""
echo "=== 3. The Stack v1 目录里到底有什么? ==="
ls -laR NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/ 2>/dev/null | head -20
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1 -type f 2>/dev/null | while read f; do
    printf "%8d B  %s\n" "$(stat -c%s "$f")" "$f"
done | sort -rn | head -10

echo ""
echo "=== 4. HF日志最后20行(看有没有error) ==="
tail -20 "$LOGS/aria2_v14_hf.log" 2>/dev/null || echo "(no log)"

echo ""
echo "=== 5. 单个Wiki日志(de) ==="
tail -10 "$LOGS/wiki_de.log" 2>/dev/null || echo "(no de log)"
''')
print(out)
client.close()
