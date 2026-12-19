import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=45):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

# 检查SuperGLUE和PG-19是否真的有数据
print("=== 检查刚下载的数据集 ===\n")
out, _ = ssh(r"""
echo "--- SuperGLUE ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/super_glue/
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/super_glue/ -type f -size +10K 2>/dev/null | head -10
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/super_glue/

echo ""
echo "--- PG-19 v2 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19/
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19/ -type f -size +100K 2>/dev/null | head -10
""", t=30)
print(out)

# 测试一批已知能在hf-mirror下载的、有实际内容的大中型数据集
print("\n=== 测试可用数据集(非LFS) ===\n")

test_cmd = r"""
echo "[批量测试] 各数据集在hf-mirror上的可访问性:"
for repo in \
    "HuggingFaceM4/web_sight" \
    "stingning/embodied" \
    "allenai/tulu-v2-sft-mixture" \
    "nvidia/ChatQA" \
    "Salesforce/dialogstudio" \
    "camel-ai/camel" \
    "lighteval/MATH-Light" \
    "qasper/qasper" \
    "google/fleurs" \
    "microsoft/hifi-gan" \
    "HuggingFaceH4/CodeAlpaca_20K" \
    "codeparrot/apps"; do
    CODE=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 8 --max-time 12 \
        "https://hf-mirror.com/api/datasets/$repo" 2>/dev/null)
    if [ "$CODE" = "200" ]; then echo "  ✅ $repo"
    elif [ "$CODE" = "401" ] || [ "$CODE" = "403" ]; then echo "  🔒 $repo (认证)"
    else echo "  ❌ $repo ($CODE)"; fi
done
"""
out, _ = ssh(test_cmd, t=180)
print(out)
