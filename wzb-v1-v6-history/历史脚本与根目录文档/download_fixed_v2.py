#!/usr/bin/env python3
"""
=============================================
  修正版: 所有文件名已通过WebFetch验证
  使用 -k 绕过SSL证书过期问题
=============================================
"""
import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)
print('[+] NAS Connected')

def run(cmd, t=180):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

SCRIPT = r'''#!/bin/bash
set -e
D="$1"; L="$2"
mkdir -p "$D/03_speech_chinese" "$D/04_speech_multilingual" "$D/02_speech_tts" \
     "$D/01_speech_libri" "$D/08_audio_music" "$D/09_noise_misc" "$L"
LOG="$L/download_fixed_v2.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "========== FIXED v2 - ALL FILENAMES VERIFIED via WebFetch =========="
CN="https://openslr.magicdatatech.com/resources"
W="https://dumps.wikimedia.org"

dl() {
    local url="$1" out="$2" name="${3:-$(basename $out)}"
    log ">> $name"
    rm -f "$out"
    curl -fLk --retry 5 --retry-delay 3 --connect-timeout 30 --max-time 28800 \
        --progress-bar -o "$out" "$url" 2>>"$LOG"
    local sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$sz" -lt 1000 ]; then
        log "<< FAIL($sz bytes): $name"
        return 1
    fi
    local mb=$((sz/1048576))
    log "<< OK: ${mb}MB - $name"
}

# ============================================================
#  GROUP 1: 已确认正确的大文件 (优先下载!)
# ============================================================
log "[G1] LARGE VERIFIED FILES"

# HiFi-TTS v0 (SLR109) - 正确文件名: hi_fi_tts_v0.tar.gz (39GB)
dl "$CN/109/hi_fi_tts_v0.tar.gz" "$D/02_speech_tts/hifi_tts_v0.tar.gz" "HiFi-TTS v0 (39GB)" &

# MagicData Read train (SLR68) - 49GB
dl "$CN/68/train_set.tar.gz" "$D/03_speech_chinese/magicdata_read_train.tar.gz" "MagicData Read train (49GB)" &

# LibriSpeech large files
dl "$CN/12/train-other-500.tar.gz" "$D/01_speech_libri/train-other-500.tar.gz" "LibriSpeech other-500 (28GB)" &
dl "$CN/12/train-clean-360.tar.gz" "$D/01_speech_libri/train-clean-360.tar.gz" "LibriSpeech clean-360 (21GB)" &

# LibriTTS large files
dl "$CN/60/train-other-500.tar.gz" "$D/02_speech_tts/libritts_other500.tar.gz" "LibriTTS other-500 (42GB)" &
dl "$CN/60/train-clean-360.tar.gz" "$D/02_speech_tts/libritts_clean360.tar.gz" "LibriTTS clean-360 (26GB)" &

# AISHELL-3 (SLR93) - 18GB
dl "$CN/93/data_aishell3.tgz" "$D/03_speech_chinese/aishell3.tgz" "AISHELL-3 (18GB)" &

# CN-Celeb v2 (SLR82) - 主包 21GB (还有分卷但先下主包)
dl "$CN/82/cn-celeb_v2.tar.gz" "$D/03_speech_chinese/cn_celeb_v2.tar.gz" "CN-Celeb v2 (21GB)" &

# Mobvoi Hotwords (SLR87) - 正确名: mobvoi_hotword_dataset.tgz (17GB)
dl "$CN/87/mobvoi_hotword_dataset.tgz" "$D/03_speech_chinese/mobvoi_hotwords.tgz" "Mobvoi Hotwords (17GB)" &

# Golos Russian (SLR114) - 正确名: golos_opus.tar.gz (17GB)
dl "$CN/114/golos_opus.tar.gz" "$D/04_speech_multilingual/golos_opus.tar.gz" "Golos Russian (17GB)" &

wait; log "[G1 done]"

# ============================================================
#  GROUP 2: 中型已验证文件
# ============================================================
log "[G2] MEDIUM VERIFIED FILES"

# THCHS-30 (SLR18) - data_thchs30.tgz (6GB) [原名正确!只是SSL问题]
dl "$CN/18/data_thchs30.tgz" "$D/03_speech_chinese/thchs30.tgz" "THCHS-30 Chinese (6GB)" &

# AISHELL-1 (SLR33) - data_aishell.tgz (15GB)
dl "$CN/33/data_aishell.tgz" "$D/03_speech_chinese/aishell1.tgz" "AISHELL-1 (15GB)" &

# Korean Zeroth (SLR40) - 正确名: zeroth_korean.tar.gz (9.6GB)
dl "$CN/40/zeroth_korean.tar.gz" "$D/04_speech_multilingual/korean_zeroth.tar.gz" "Korean Zeroth (9.6GB)" &

# RuLS Russian (SLR96) - 正确名: ruls_data.tar.gz (8.5GB)
dl "$CN/96/ruls_data.tar.gz" "$D/04_speech_multilingual/ruls_data.tar.gz" "RuLS Russian (8.5GB)" &

# Primewords Chinese (SLR47) - 正确名: primewords_md_2018_set1.tar.gz (8.4GB)
dl "$CN/47/primewords_md_2018_set1.tar.gz" "$D/03_speech_chinese/primewords.tgz" "Primewords Chinese (8.4GB)" &

# MUSAN noise (SLR17) - musan.tar.gz (10GB)
dl "$CN/17/musan.tar.gz" "$D/09_noise_misc/musan.tar.gz" "MUSAN Noise/Music/Speech (10GB)" &

# Free ST Chinese (SLR38) - 正确名: ST-CMDS-20170001_1-OS.tar.gz (7.7GB)
dl "$CN/38/ST-CMDS-20170001_1-OS.tar.gz" "$D/03_speech_chinese/freest_chinese.tar.gz" "Free ST Chinese (7.7GB)" &

# LibriSpeech medium
dl "$CN/12/train-clean-100.tar.gz" "$D/01_speech_libri/train-clean-100.tar.gz" "LibriSpeech clean-100 (5.9GB)" &

# LibriTTS medium
dl "$CN/60/train-clean-100.tar.gz" "$D/02_speech_tts/libritts_clean100.tar.gz" "LibriTTS clean-100 (7.2GB)" &

# German TTS Thorsten (SLR95) - 正确名: thorsten-de_v02.tgz (2.8GB)
dl "$CN/95/thorsten-de_v02.tgz" "$D/02_speech_tts/thorsten_de.tgz" "German TTS Thorsten (2.8GB)" &

# CMU Arctic (SLR39) - LDC2006S37.tar.gz (2GB)
dl "$CN/39/LDC2006S37.tar.gz" "$D/02_speech_tts/cmu_arctic.tgz" "CMU Arctic TTS (2GB)" &

# AISHELL-4 (SLR111) - 多文件: train_L(24G), train_M(6.6G), train_S(13G), test(4.9G)
dl "$CN/111/train_M.tar.gz" "$D/03_speech_chinese/aishell4_train_M.tar.gz" "AISHELL-4 train_M (6.6GB)" &
dl "$CN/111/train_S.tar.gz" "$D/03_speech_chinese/aishell4_train_S.tar.gz" "AISHELL-4 train_S (13GB)" &
dl "$CN/111/test.tar.gz" "$D/03_speech_chinese/aishell4_test.tar.gz" "AISHELL-4 test (4.9GB)" &

wait; log "[G2 done]"

# ============================================================
#  GROUP 3: 小型已验证文件 + 多语言补充
# ============================================================
log "[G3] SMALL VERIFIED + MULTILINGUAL"

# Pansori TEDxKR (SLR58) - pansori-tedxkr-corpus-1.0.tar.gz (167MB)
dl "$CN/58/pansori-tedxkr-corpus-1.0.tar.gz" "$D/04_speech_multilingual/pansori_tedxkr.tar.gz" "Pansori TEDx Korean (167MB)" &

# Deeply Korean / Seoul Corpus (SLR97) - KoreanReadSpeechCorpus.tar.gz (268MB)
dl "$CN/97/KoreanReadSpeechCorpus.tar.gz" "$D/04_speech_multilingual/deeply_korean.tar.gz" "Deeply Korean Read Speech (268MB)" &

# Seoul Corpus (SLR113) - sound.tgz (2.4GB) 主要数据
dl "$CN/113/sound.tgz" "$D/04_speech_multilingual/seoul_corpus_sound.tgz" "Seoul Corpus Sound (2.4GB)" &

# MediaSpeech (SLR108) - 按语言分文件: AR ES FR TR
dl "$CN/108/AR.tgz" "$D/04_speech_mediaspeech/AR.tgz" "MediaSpeech Arabic (606MB)" &
dl "$CN/108/ES.tgz" "$D/04_speech_mediaspeech/ES.tgz" "MediaSpeech Spanish (579MB)" &
dl "$CN/108/FR.tgz" "$D/04_speech_mediaspeech/FR.tgz" "MediaSpeech French (631MB)" &
dl "$CN/108/TR.tgz" "$D/04_speech_mediaspeech/TR.tgz" "MediaSpeech Turkish (613MB)" &

# EmoV-DB (SLR115) - 按情感+说话人分文件, 下载主要几个 (~1.2GB total)
dl "$CN/115/bea_Angry.tar.gz" "$D/04_speech_emov/bea_Angry.tar.gz" "EmoV bea Angry (93MB)" &
dl "$CN/115/bea_Neutral.tar.gz" "$D/04_speech_emov/bea_Neutral.tar.gz" "EmoV bea Neutral (101MB)" &
dl "$CN/115/sam_Angry.tar.gz" "$D/04_speech_emov/sam_Angry.tar.gz" "EmoV sam Angry (66MB)" &
dl "$CN/115/sam_Neutral.tar.gz" "$D/04_speech_emov/sam_Neutral.tar.gz" "EmoV sam Neutral (53MB)" &
dl "$CN/115/jenie_Angry.tar.gz" "$D/04_speech_emov/jenie_Angry.tar.gz" "EmoV jenie Angry (88MB)" &
dl "$CN/115/bea_Sleepy.tar.gz" "$D/04_speech_emov/bea_Sleepy.tar.gz" "EmoV bea Sleepy (184MB)" &
dl "$CN/115/sam_Amused.tar.gz" "$D/04_speech_emov/sam_Amused.tar.gz" "EmoV sam Amused (108MB)" &
dl "$CN/115/bea_Disgusted.tar.gz" "$D/04_speech_emov/bea_Disgusted.tar.gz" "EmoV bea Disgusted (126MB)" &

# RWCP sound scene (SLR13) - RWCP.tar.gz (1.4GB)
dl "$CN/13/RWCP.tar.gz" "$D/09_noise_misc/RWCP.tar.gz" "RWCP Sound Scene (1.4GB)" &

# TEDx Spanish corpus (SLR67) - tedx_spanish_corpus.tgz (2.2GB)
dl "$CN/67/tedx_spanish_corpus.tgz" "$D/04_speech_multilingual/tedx_spanish.tar.gz" "TEDx Spanish (2.2GB)" &

# Golos kenlms model (SLR114) - kenlms.tar.gz (4.4GB)
dl "$CN/114/kenlms.tar.gz" "$D/04_speech_multilingual/golos_kenlms.tar.gz" "Golos kenlms Model (4.4GB)" &

# MagicData dev/test (SLR68)
dl "$CN/68/dev_set.tar.gz" "$D/03_speech_chinese/magicdata_dev.tar.gz" "MagicData Dev (1GB)" &
dl "$CN/68/test_set.tar.gz" "$D/03_speech_chinese/magicdata_test.tar.gz" "MagicData Test (2GB)" &

# LibriSpeech dev/test sets
dl "$CN/12/dev-clean.tar.gz" "$D/01_speech_libri/dev-clean.tar.gz" "LibriSpeech dev-clean (322MB)" &
dl "$CN/12/test-clean.tar.gz" "$D/01_speech_libri/test-clean.tar.gz" "LibriSpeech test-clean (331MB)" &
dl "$CN/12/dev-other.tar.gz" "$D/01_speech_libri/dev-other.tar.gz" "LibriSpeech dev-other (300MB)" &
dl "$CN/12/test-other.tar.gz" "$D/01_speech_libri/test-other.tar.gz" "LibriSpeech test-other (314MB)" &

# LibriTTS dev/test sets
dl "$CN/60/dev-clean.tar.gz" "$D/02_speech_tts/libritts_dev_clean.tar.gz" "LibriTTS dev-clean (1.2GB)" &
dl "$CN/60/dev-other.tar.gz" "$D/02_speech_tts/libritts_dev_other.tar.gz" "LibriTTS dev-other (882MB)" &
dl "$CN/60/test-clean.tar.gz" "$D/02_speech_tts/libritts_test_clean.tar.gz" "LibriTTS test-clean (1.1GB)" &
dl "$CN/60/test-other.tar.gz" "$D/02_speech_tts/libritts_test_other.tar.gz" "LibriTTS test-other (920MB)" &

# THCHS-30 noise (SLR18) - test-noise.tgz (1.8GB)
dl "$CN/18/test-noise.tgz" "$D/09_noise_misc/thchs30_noise.tar.gz" "THCHS-30 Test Noise (1.8GB)" &

wait; log "[G3 done]"

# ============================================================
#  GROUP 4: VoxForge 大规模多语言 (Javanese 17GB + Bengali 14GB)
# ============================================================
log "[G4] VOXFORGE MULTILINGUAL (Javanese + Bengali)"

# Javanese (SLR35) - 16个zip文件 x ~1.1GB = ~17GB
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    dl "$CN/35/asr_javanese_${c}.zip" "$D/04_speech_voxforge/jav_${c}.zip" "Javanese part ${c}" &
done

# Bengali M-AILABS (SLR53) - 16个zip文件 x ~870MB = ~14GB
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    dl "$CN/53/asr_bengali_${c}.zip" "$D/04_speech_voxforge/ben_${c}.zip" "Bengali part ${c}" &
done

wait; log "[G4 done]"

# ============================================================
#  SUMMARY
# ============================================================
log ""
log "============================================================="
log "  FIXED v2 DOWNLOAD COMPLETE!"
log "  Time: $(date)"
log "============================================================="

TOTAL=$(find "$D" -type f -exec stat -c%s {} + 2>/dev/null | awk '{s+=$1} END{print s+0}')
log "Total downloaded: $((TOTAL/1073741824)) GB ($((TOTAL/1048576)) MB)"

echo ""
echo "=== Directory sizes ==="
du -sh "$D"/*/ 2>/dev/null | sort -rh | head -20

echo ""
echo "=== Disk ==="
df -h NAS_VOLUME | tail -1

echo ""
echo "=== Top 25 largest files ==="
find "$D" -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$D/||")"
done | sort -rn | head -25

echo "FIXED_V2_DONE_$(date +%Y%m%d_%H%M%S)" > "$L/.phase_fixed_v2_done"
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

launch = f'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "{b64_script}" | base64 -d > "$SD/download_fixed_v2.sh"
chmod +x "$SD/download_fixed_v2.sh"
echo "Script: $(wc -l < "$SD/download_fixed_v2.sh") lines, $(wc -c < "$SD/download_fixed_v2.sh") bytes"

nohup bash "$SD/download_fixed_v2.sh" "$RAW" "$LOGS" > "$LOGS/fixed_v2_output.log" 2>&1 &
PID=$!
echo "PID=$!"
sleep 15

echo ""
echo "=== Active downloads: $(ps aux | grep -E 'curl|wget' | grep -v grep | wc -l) ==="
echo ""
echo "=== Dir sizes ==="
du -sh "$RAW"/*/ 2>/dev/null | sort -rh | head -10
echo ""
du -sh "$RAW" 2>/dev/null
echo ""
df -h NAS_VOLUME | tail -1
'''

b64_launch = base64.b64encode(launch.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64_launch}" | base64 -d | bash', 120)

print(out)
if err:
    print('STDERR:', err[:500])

client.close()
print('\n[+] Fixed v2 script launched with all corrected filenames!')