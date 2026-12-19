import paramiko
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  🚀 启动 train.tar.gz 高速批量下载")
print("  目标: 103个语言 × train.tar.gz (音频数据)")
print("=" * 70)

# 生成完整的aria2c下载脚本
# 包含所有103个语言的train.tar.gz
aria_script = '''#!/bin/bash
# aria2c 批量下载 FLEURS train.tar.gz
# 最大并发: 16连接/文件, 同时下载多个文件

MIRROR="https://hf-mirror.com"
REPO="google/fleurs"
OUTDIR="''' + FLEURS + '''data"
LOGFILE="/tmp/aria2_targz.log"
INPUTFILE="/tmp/aria2_targz.txt"

mkdir -p "$OUTDIR"
mkdir -p /tmp

# 生成下载列表
cat > "$INPUTFILE" << 'URLEOF'
'''

# 添加所有103个语言 (从扫描结果获取的完整列表)
LANGS = [
    "af_za", "am_et", "ar_eg", "as_in", "ast_es", "az_az", "be_by", "bg_bg",
    "bn_in", "bs_ba", "ca_es", "ceb_ph", "ckb_iq", "cmn_hans_cn", "cs_cz",
    "cy_gb", "da_dk", "de_de", "el_gr", "en_us", "es_419", "et_ee",
    "fa_ir", "ff_sn", "fi_fi", "fil_ph", "fr_fr", "ga_ie", "gl_es",
    "gu_in", "ha_ng", "he_il", "hi_in", "hr_hr", "hu_hu", "hy_am",
    "id_id", "ig_ng", "is_is", "it_it", "ja_jp", "jv_id", "ka_ge",
    "kam_ke", "kea_cv", "kk_kz", "km_kh", "kn_in", "ko_kr", "ky_kg",
    "lb_lu", "lg_ug", "ln_cd", "lo_la", "lt_lt", "luo_ke", "lv_lv",
    "mi_nz", "mk_mk", "ml_in", "mn_mn", "mr_in", "ms_my", "mt_mt",
    "my_mm", "nb_no", "ne_np", "nl_nl", "nso_za", "ny_mw", "oc_fr",
    "om_et", "or_in", "pa_in", "pl_pl", "ps_af", "pt_br", "ro_ro",
    "ru_ru", "sd_in", "sk_sk", "sl_si", "sn_zw", "so_so", "sr_rs",
    "sv_se", "sw_ke", "ta_in", "te_in", "tg_tj", "th_th", "tr_tr",
    "uk_ua", "umb_ao", "ur_pk", "uz_uz", "vi_vn", "wo_sn", "xh_za",
    "yo_ng", "yue_hant_hk", "zu_za"
]

for lang in LANGS:
    url = f'https://hf-mirror.com/google/fleurs/resolve/mainDATA_ROOT/{lang}/train.tar.gz'
    out_path = f'{FLEURS}data/{lang}/train.tar.gz'
    aria_script += f'{url}\n  dir={FLEURS}data/{lang}\n  out=train.tar.gz\n\n'

aria_script += '''URLEOF

echo "下载列表已生成: $(wc -l < $INPUTFILE) 行"

# 杀掉之前的aria2c进程
pkill -9 aria2c 2>/dev/null
sleep 1

# 启动 aria2c (最大性能配置)
echo "启动 aria2c..."
nohup aria2c \\
    --input-file="$INPUTFILE" \\
    --dir="$OUTDIR" \\
    --log="$LOGFILE" \\
    --log-level=notice \\
    --file-allocation=falloc \\
    -x 16 \\
    -s 16 \\
    -k 4M \\
    --min-split-size=1M \\
    --max-concurrent-downloads=10 \\
    --max-connection-per-server=16 \\
    --split=16 \\
    --min-split-size=1M \\
    --continue=true \\
    --max-tries=50 \\
    --retry-wait=5 \\
    --timeout=30 \\
    --connect-timeout=15 \\
    --lowest-speed-limit=0 \\
    --max-download-limit=0 \\
    --check-certificate=false \\
    --auto-file-renaming=false \\
    --allow-overwrite=true \\
    --summary-interval=60 \\
    --save-session=/tmp/aria2_session.txt \\
    --save-session-interval=60 \\
    > /tmp/aria2_stdout.log 2>&1 &

ARIA_PID=$!
echo $ARIA_PID > /tmp/aria2_targz.pid
echo "aria2c PID: $ARIA_PID"
echo "日志: $LOGFILE"
echo "标准输出: /tmp/aria2_stdout.log"
'''

print("\n正在上传并执行aria2c脚本...")
out, err = ssh(aria_script, t=30)
print(out)
if err.strip():
    print("STDERR:", err[:500])

# 等待几秒让aria2c启动
time.sleep(5)

# 验证aria2c是否在运行
print("\n验证aria2c运行状态:")
out, _ = ssh("ps aux | grep aria2c | grep -v grep", t=10)
if out.strip():
    print("✅ aria2c 正在运行:")
    print(out)
else:
    print("❌ aria2c 未运行，检查日志:")
    out, _ = ssh("tail -30 /tmp/aria2_stdout.log 2>/dev/null; tail -20 /tmp/aria2_targz.log 2>/dev/null", t=10)
    print(out)

# 检查是否开始下载
print("\n初始下载状态:")
out, _ = ssh("sleep 3 && ls -lhS " + FLEURS + "data/*/train.tar.gz 2>/dev/null | head -10", t=20)
if out.strip():
    print(out)
else:
    print("(尚未有文件开始写入)")

# 显示磁盘空间
print("\n磁盘空间:")
out, _ = ssh("df -h NAS_VOLUME/ | tail -1", t=5)
print(out.strip())

print("\n" + "=" * 70)
print("  aria2c 已启动! 用以下命令监控:")
print(f"  SSH到NAS后执行: watch -n 5 'ls -lhS {FLEURS}data/*/train.tar.gz 2>/dev/null | head -15'")
print("=" * 70)
