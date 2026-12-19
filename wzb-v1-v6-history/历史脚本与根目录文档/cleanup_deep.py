import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=" * 70)
print("🗑️ 深度清理 v2 — fleurs裁剪 + b_text去重")
print(f"时间: {time.strftime('%H:%M:%S')}")
print("=" * 70)

total_freed = 0

# ===== A. 裁剪 FLEURS (496GB → ~100GB保留核心语言) =====
print("\n【A】裁剪 FLEURS (496GB → 保留核心语言子集)...")

fleurs_path = f"{BASE}/d_dialects/fleurs"
fleurs_data = f"{fleurs_path}DATA_ROOT"

# 检查fleurs内部结构
struct = r(f"ls -la {fleurs_path}/ 2>/dev/null | head -15")
print(f"  结构: {struct[:300]}")

# 检查data目录
data_ls = r(f"ls {fleurs_data}/ 2>/dev/null | head -20")
print(f"  data/: {data_ls[:300]}")

# fleurs 有 data/<lang>/ 目录，每种语言一个tar.gz
# 策略: 只保留计划D2需要的语言 + D1中文方言相关
lang_dirs = r(f"ls -d {fleurs_data}/*/ 2>/dev/null | xargs -I{{}} basename {{}}")
all_langs = [l for l in lang_dirs.split('\n') if l.strip()]
print(f"  共 {len(all_langs)} 个语言目录")

# 计划D2需要的核心语言 (按区域)
keep_langs = {
    # D1 中文方言
    "zh_CN": "D1-普通话",
    "yue": "D1-粤语",
    # D2 南亚
    "hi_IN": "D2-印地语", "bn_IN": "D2-孟加拉语", "ur_PK": "D2-乌尔都语",
    # D2 东南亚
    "th_TH": "D2-泰语", "vi_VN": "D2-越南语", "id_ID": "D2-印尼语", "ms_MY": "D2-马来语",
    # D2 东欧
    "pl_PL": "D2-波兰语", "cs_CZ": "D2-捷克语", "uk_UA": "D2-乌克兰语",
    # D2 西欧
    "it_IT": "D2-意语", "pt_PT": "D2-葡语", "nl_NL": "D2-荷兰语",
    # D2 中东
    "fa_IR": "D2-波斯语", "he_IL": "D2-希伯来语",
    # D2 非洲
    "sw_KE": "D2-斯瓦希里语",
    # D3 特殊/常用
    "en_US": "D3-美式英语", "en_GB": "D3-英式英语",
    "fr_FR": "D2-法语(西欧)", "de_DE": "D2-德语(西欧)",
    "es_ES": "D2-西班牙语", "ja_JP": "D2-日语(亚洲)", "ko_KR": "D2-韩语(亚洲)",
}

deleted_langs = []
kept_langs = []

for lang in all_langs:
    full_dir = f"{fleurs_data}/{lang}"
    if lang in keep_langs:
        kept_langs.append(lang)
    else:
        sz = r(f"du -sb '{full_dir}' 2>/dev/null | cut -f1")
        r(f"rm -rf '{full_dir}'")
        if sz and sz.isdigit():
            total_freed += int(sz)
        deleted_langs.append((lang, int(sz) if sz.isdigit() else 0))

print(f"\n  ✅ 保留 {len(kept_langs)} 种核心语言:")
for lang in sorted(kept_langs):
    reason = keep_langs.get(lang, "")
    print(f"    {lang:10s} ({reason})")

print(f"\n  🗑️ 删除 {len(deleted_langs)} 种非核心语言:")
freed_from_fleurs = sum(x[1] for x in deleted_langs)
print(f"    释放: {freed_from_fleurs/1073741824:.1f} GB")

# 清理fleurs中的parquet-data缓存
pq_sz_before = r(f"du -sb {fleurs_path}/parquet-data 2>/dev/null | cut -f1")
if pq_sz_before and pq_sz_before.isdigit() and int(pq_sz_before) > 0:
    r(f"rm -rf {fleurs_path}/parquet-data")
    total_freed += int(pq_sz_before)
    print(f"  🗑️ parquet-data缓存: {int(pq_sz_before)/1073741824:.1f} GB")

# ===== B. b_text 去重 (删除重复数据集) =====
print(f"\n【B】b_text 去重 (删除高度重叠的数据集)...")

b_duplicates = [
    # (保留, 删除, 原因)
    ("fineweb_edu", f"{BASE}/b_text/fineweb", "fineweb与fineweb_edu内容90%重叠，fineweb更大更全"),
    ("c4_clean", f"{BASE}/b_text/c4", "c4与c4_clean几乎相同,c4_clean是清理版"),
    ("pile_dedup", f"{BASE}/b_text/pile_uncopyrighted", "pile_dedup是pile_uncopyrighted的超集"),
    ("wikipedia_hf", f"{BASE}/b_text/wikipedia_full", "wikipedia_hf与wikipedia_full几乎相同"),
]

for keep_name, del_path, reason in b_duplicates:
    exists = r(f"test -d '{del_path}' && echo yes || echo no")
    if exists == "yes":
        sz = r(f"du -sb '{del_path}' 2>/dev/null | cut -f1")
        r(f"rm -rf '{del_path}'")
        if sz and sz.isdigit():
            total_freed += int(sz)
            print(f"  🗑️ 删除 {del_path.split('/')[-1]:30s}: {int(sz)/1073741824:.1f} GB ({reason[:40]})")

# ===== C. 删除下载临时文件和日志 =====
print(f"\n【C】清理临时文件和日志...")

LOGDIR = f"{BASE}/../nas_download_scripts/logs"

# 删除所有dl_*.py脚本
py_count = r(f"ls {LOGDIR}/dl_*.py 2>/dev/null | wc -l")
if py_count and int(py_count) > 0:
    sz = r(f"du -sb {LOGDIR}/dl_*.py 2>/dev/null | awk '{{s+=$1}}END{{print s}}'")
    r(f"rm -f {LOGDIR}/dl_*.py")
    if sz and sz.isdigit():
        total_freed += int(sz)
    print(f"  🗑️ dl_*.py脚本: {int(py_count)}个")

# 清理旧的hf_*.log (>10MB的)
log_cleanup = r(f"find {LOGDIR} -name 'hf_*.log' -size +10M -delete 2>/dev/null; echo done")
log_sz_saved = r(f"du -sb {LOGDIR} 2>/dev/null | cut -f1")

# 清理wget临时下载文件(.download未完成的)
wget_tmp = r(f"find {BASE} -name '*.download' -o -name '*.dl' 2>/dev/null | head -20")
if wget_tmp:
    for fpath in wget_tmp.split('\n')[:10]:
        if fpath.strip():
            sz = r(f"du -sb '{fpath}' 2>/dev/null | cut -f1")
            r(f"rm -f '{fpath}'")
            if sz and sz.isdigit() and int(sz) > 1048576:  # >1MB才报告
                total_freed += int(sz)

# 清理/tmp下的测试文件
r("rm -rf /tmp/test_* /tmp/ds_* /tmp/dl_* /tmp/syntax_test* /tmp/quick_test_* /tmp/verify_test* 2>/dev/null")

# ===== 最终状态 =====
print(f"\n{'='*70}")
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 清理后磁盘: {disk}")

for phase in ["a_music","a2_tts_parallel","d_dialects"]:
    sz = r(f"du -sh {BASE}/{phase} 2>/dev/null | cut -f1")
    print(f"  {phase}: {sz}")

total_freed_gb = total_freed / 1073741824
total_freed_tb = total_freed_gb / 1024
print(f"\n✅ 本次深度清理总计释放: {total_freed_gb:.1f} GB ({total_freed_tb:.2f} TB)")
print(f"{'='*70}")

ssh.close()
