import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

print("=" * 65)
print("OPENSLR COMPREHENSIVE TEST -", time.strftime('%H:%M:%S'))
print("=" * 65)

# Test ALL relevant OpenSLR datasets
openslr_tests = [
    # Music/Audio
    ("SLR17-MUSAN", "https://www.openslr.org/resources/17/musan.tar.gz"),
    ("SLR28-RIR", "https://www.openslr.org/resources/28/rir_noises.zip"),
    ("SLR103-ESC50", "https://www.openslr.org/resources/103/ESC-50.tar.gz"),
    
    # Speech/TTS
    ("SLR33-AISHELL2", "https://www.openslr.org/resources/33/AISHELL-ASRCNCELI.tar.gz"),
    ("SLR38-AISHELL3", "https://www.openslr.org/resources/38/data_aishell3.tar.gz"),
    ("SLR51-TEDLIUM", "https://www.openslr.org/resources/51/TED-LIUM-release3.tar.gz"),
    ("SLR53-VoxForge", "https://www.openslr.org/resources/53/VoxForge_en.tar.gz"),
    ("SLR54-MAILABS", "https://www.openslr.org/resources/54/en_US-STIRPITS_16000.tar.gz"),
    ("SLR57-CUMULTI", "https://www.openslr.org/resources/57/cu_multilingual_en_es_de_fr_it_pl_ru_zh_cs_tr.tar.gz"),
    ("SLR62-MAGICDATA", "https://www.openslr.org/resources/62/magicdata_train.tar.gz"),
    ("SLR68-CV_ZH", "https://www.openslr.org/resources/68/cv-corpus-7.0-zh-CN.tar.gz"),
    ("SLR69-SWBD", "https://www.openslr.org/resources/69/swbd_celex_linguistic.tar.gz"),
    ("SLR71-CSS10", "https://www.openslr.org/resources/71/CSS10.zip"),
    ("SLR80-SPGI", "https://www.openslr.org/resources/80/SPGISpeech.tar.gz"),
    ("SLR93-GRID", "https://www.openslr.org/resources/93/GRID.zip"),
    ("SLR94-MLS_EN", "https://www.openslr.org/resources/94/mls_english.tar.gz"),
    ("SLR94-MLS_NL", "https://www.openslr.org/resources/94/mls_dutch.tar.gz"),
    ("SLR94-MLS_FR", "https://www.openslr.org/resources/94/mls_french.tar.gz"),
    ("SLR94-MLS_IT", "https://www.openslr.org/resources/94/mls_italian.tar.gz"),
    ("SLR94-MLS_ES", "https://www.openslr.org/resources/94/mls_spanish.tar.gz"),
    ("SLR94-MLS_PT", "https://www.openslr.org/resources/94/mls_portuguese.tar.gz"),
    ("SLR109-GIGA", "https://www.openslr.org/resources/109/GigaSpeech_P.tar.gz"),
    ("SLR111-KESPEECH", "https://www.openslr.org/resources/111/train_1st.tar.gz"),
    ("SLR112-BIAOBEIJING", "https://www.openslr.org/resources/108/biaobei_opensource Mandarin corpus.tar.gz"),
    ("SLR113-POLYGLOT", "https://www.openslr.org/resources/104/openslr_dysarthric_elan.tar.gz"),
    ("SLR115-Earnings22", "https://www.openslr.org/resources/115/earnings22.tar.gz"),
    ("SLR118-GIGAVOX", "https://www.openslr.org/resources/118/gigavox_tarfile.tar.gz"),
    ("SLR119-LIBRITTS_R", "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz"),
    ("SLR119-LIBRITTS_360", "https://www.openslr.org/resources/121/LibriTTS_rClean-360.tar.gz"),
    ("SLR119-LIBRITTS_500", "https://www.openslr.org/resources/121/LibriTTS_rClean-500.tar.gz"),
    ("SLR119-LIBRITTS_OTHER", "https://www.openslr.org/resources/121/LibriTTS_rOther-500.tar.gz"),
    
    # Dialect/Multilingual
    ("SLR89-GLOBALPHONE_RU", "https://www.openslr.org/resources/89/Russian.tar.gz"),
    ("SLR89-GLOBALPHONE_FR", "https://www.openslr.org/resources/89/French.tar.gz"),
    ("SLR36-GlobalSpanish", "https://www.openslr.org/resources/36/globalphone_spanish.tar.gz"),
    ("SLR89-GLOBALPHONE_PT", "https://www.openslr.org/resources/89/Portuguese.tar.gz"),
]

working_urls = []
for name, url in openslr_tests:
    result = r(f"wget --spider --timeout=8 '{url}' 2>&1 | tail -3", timeout=15)
    if "200 OK" in result or "exists" in result.lower():
        size_line = [l for l in result.split('\n') if 'ength' in l]
        size_info = size_line[0] if size_line else "?"
        working_urls.append((name, url))
        print(f"  ✅ {name:30s} -> {size_info[:50]}")
    elif "404" in result:
        print(f"  ❌ {name:30s} -> 404")
    elif "timed out" in result.lower():
        print(f"  ⏱️  {name:30s} -> Timeout")
    else:
        short = result.replace('\n',' ')[:60]
        print(f"  ❓ {name:30s} -> {short}")

print(f"\n{'='*65}")
print(f"WORKING OpenSLR URLs: {len(working_urls)}")

# Now launch ALL working downloads
if len(working_urls) > 0:
    print(f"\n[LAUNCHING ALL {len(working_urls)} WORKING DOWNLOADS...]")
    BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
    LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
    
    r("pkill -9 wget 2>/dev/null; sleep 1")
    
    launched = 0
    for name, url in working_urls:
        # Categorize into correct directory
        nlower = name.lower()
        if any(k in nlower for k in ['musan','esc','slr17','slr103']):
            ddir = f"{BASE}/a_music/osl_{name}"
        elif any(k in nlower for k in ['libritts','slr119','mailabs','slr54','css10','slr71','grid','slr93','tedlium','slr51']):
            ddir = f"{BASE}/phase_a_audio/osl_{name}"
        elif any(k in nlower for k in ['aishell','magicdata','slr62','biaobei','slr112','kespeech','slr111','giga','slr109','cv_zh','slr68','earnings','slr115','gigavox','slr118','swbd','slr69','polyglot','slr113']):
            ddir = f"{BASE}/a_a1_zh_dialogue/osl_{name}"
        elif any(k in nlower for k in ['mls','globalphone','slr89','slr94','voxforge','slr53','cumulti','slr57','spanish','slr36']):
            ddir = f"{BASE}/d_dialects/osl_{name}"
        elif 'rir' in nlower or 'slr28' in nlower:
            ddir = f"{BASE}/a_augment/osl_{name}"
        else:
            ddir = f"{BASE}/a_music/osl_{name}"
        
        ofile = url.split('/')[-1]
        
        # Check existing size >100MB skip
        existing = r(f"stat -c%s '{ddir}/{ofile}' 2>/dev/null")
        if existing and int(existing) > 104857600:
            sz_mb = int(existing)/1048576
            print(f"  SKIP {name}: {sz_mb:.0f}MB exists")
            continue
        
        r(f"mkdir -p '{ddir}'")
        pid = r(f"cd '{ddir}' && nohup wget --tries=50 --retry-connrefused --waitretry=5 "
               f"--timeout=3600 --continue '{url}' -O '{ofile}' "
               f">>{LOGDIR}/osl_{name}.log 2>&1 & echo $!")
        if pid and pid.isdigit():
            launched += 1
            time.sleep(1)
            if launched % 5 == 0:
                print(f"  ... launched {launched} so far")
    
    time.sleep(3)
    wg = r("ps aux | grep wget | grep -v grep | wc -l")
    disk = r("df -h NAS_VOLUME/ | tail -1")
    print(f"\n✅ Launched {launched} downloads!")
    print(f"   Wget processes: {wg}")
    print(f"   Disk: {disk}")

ssh.close()
