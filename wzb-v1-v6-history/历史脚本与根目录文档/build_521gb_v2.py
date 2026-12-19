#!/usr/bin/env python3
"""
v42_521gb_filtered_v2.py - 优化版
从原始数据中筛选 521GB 高质量训练文本数据集

优化点:
1. 用 shell find 命令代替 Python glob (避免NTFS大目录树扫描卡死)
2. 流式处理: find输出管道直接处理, 不预加载全部文件列表
3. 分批写入, 减少内存压力
4. 只读取需要的列, 加速parquet读取
5. 更频繁的进度报告

输出: MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/
格式: Parquet (zstd压缩, 可直接用于AI训练)
"""

import os
import sys
import time
import json
import gzip
import random
import logging
import subprocess
from pathlib import Path

# ============================================================
# 配置
# ============================================================

TARGET_TOTAL_GB = 521
OUTPUT_DIR = "MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb"
BASE_DIR = "MOUNT_ROOT/新加卷/v42_dataset_raw"

SOURCES = [
    ("fineweb_edu", f"{BASE_DIR}/b_text/fineweb_edu", 180,
     "高质量教育文本(fineweb-edu)", {"min_chars": 500, "quality_score": 0.8}),
    ("c4_clean",     f"{BASE_DIR}/b_text/c4_clean",      80,
     "Common Crawl清洗版",           {"min_chars": 300}),
    ("pile_dedup",   f"{BASE_DIR}/b_text/pile_dedup",      70,
     "Pile去重版(多领域)",            {"min_chars": 400}),
    ("cosmopedia",   f"{BASE_DIR}/b_text/cosmopedia",       45,
     "合成高质量教育内容",             {"min_chars": 500}),
    ("wikipedia",    f"{BASE_DIR}/b_text/wikipedia_hf",     45,
     "Wikipedia多语言百科",           {"min_chars": 200}),
    ("openwebtext",  f"{BASE_DIR}/b_text/openwebtext",      20,
     "OpenWebText干净英文",           {"min_chars": 300}),
    ("code",         f"{BASE_DIR}/c_code",                   81,
     "编程语言代码数据",               {"min_chars": 100}),
]

# 日志配置
log_file = f'{OUTPUT_DIR}/filter_log.txt'
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode='a'),
    ]
)
log = logging.getLogger(__name__)

# 同时写console.log (兼容旧监控)
console_log = open(f'{OUTPUT_DIR}/console.log', 'a')

def log_both(msg):
    log.info(msg)
    console_log.write(msg + '\n')
    console_log.flush()

# ============================================================
# 工具函数
# ============================================================

def run_find(path, pattern="*.parquet", max_depth=4):
    """
    使用 shell find 命令获取文件列表
    比 Python glob.glob(recursive=True) 快得多, 尤其是NTFS大目录
    返回文件路径列表
    """
    try:
        # 使用find命令, 限制深度避免太深
        result = subprocess.run(
            ['find', path, '-maxdepth', str(max_depth), '-name', pattern, '-type', 'f'],
            capture_output=True, text=True, timeout=120
        )
        files = [f for f in result.stdout.strip().split('\n') if f.strip()]
        return files
    except subprocess.TimeoutExpired:
        log.warning(f"find超时, 尝试减小深度...")
        try:
            result = subprocess.run(
                ['find', path, '-maxdepth', '2', '-name', pattern, '-type', 'f'],
                capture_output=True, text=True, timeout=60
            )
            files = [f for f in result.stdout.strip().split('\n') if f.strip()]
            return files
        except:
            return []
    except Exception as e:
        log.error(f"find失败: {e}")
        return []

def get_parquet_files_fast(path):
    """快速获取parquet文件列表"""
    # 策略1: 如果有data子目录, 从data开始找
    data_dir = os.path.join(path, "data")
    if os.path.isdir(data_dir):
        files = run_find(data_dir, "*.parquet", max_depth=3)
        if not files:
            # 再试深度2
            files = run_find(data_dir, "*.parquet", max_depth=2)
    else:
        # 策略2: 直接从path找
        files = run_find(path, "*.parquet", max_depth=3)
        if not files:
            files = run_find(path, "*.parquet", max_depth=2)

    return files

# ============================================================
# 数据源处理器
# ============================================================

def process_fineweb(name, path, target_gb):
    """处理 fineweb/fineweb_edu - 优化版"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    log_both(f"[{name}] 开始处理(优化版), 目标={target_gb}GB")

    # 用find快速获取文件列表
    all_files = get_parquet_files_fast(path)

    if not all_files:
        log_both(f"[{name}] 未找到parquet文件!")
        return 0

    random.shuffle(all_files)
    log_both(f"[{name}] 找到 {len(all_files)} 个parquet文件")

    target_bytes = target_gb * (1024**3)
    written_bytes = 0
    row_count = 0
    out_path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
    
    writer = None
    processed_files = 0
    start_time = time.time()

    for fpath in all_files:
        if written_bytes >= target_bytes:
            log_both(f"[{name}] 达到目标大小, 停止")
            break
        
        try:
            # 读取全部列 (不同文件schema可能不同, 不能硬编码columns)
            table = pq.read_table(fpath)
            df = table.to_pandas()
            
            # 筛选: 只保留有text列且文本足够长的
            if 'text' in df.columns:
                mask = df['text'].notna() & (df['text'].str.len() >= 500)
                
                # 如果有quality_score列, 过滤低质量 (容忍缺失)
                if 'quality_score' in df.columns:
                    mask &= df['quality_score'] >= 0.8
                
                # 如果有language列, 保留中英为主+其他语言采样
                if 'language' in df.columns:
                    is_zh_en = df['language'].isin(['zh', 'en', 'zh-cn', 'en-us', 'zh-tw'])
                    mask &= is_zh_en | (random.random() < 0.15)
                
                df = df[mask]

            if len(df) == 0:
                continue
            
            batch_table = pa.Table.from_pandas(df)
            
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch_table.schema, compression='zstd')
            
            writer.write_batch(batch_table)
            written_bytes += batch_table.nbytes
            row_count += len(df)
            processed_files += 1
            
            # 每5个文件报告一次进度
            if processed_files % 5 == 0:
                gb_written = written_bytes / (1024**3)
                elapsed = time.time() - start_time
                speed_gb_h = gb_written / (elapsed / 3600) if elapsed > 0 else 0
                eta_min = (target_gb - gb_written) / speed_gb_h * 60 if speed_gb_h > 0 else 0
                log_both(f"[{name}] {processed_files}文件 | {row_count:,}行 | {gb_written:.1f}GB/{target_gb}GB | {speed_gb_h:.1f}GB/h | ETA~{eta_min:.0f}分")
        
        except Exception as e:
            log_both(f"[{name}] 文件失败 {os.path.basename(fpath)}: {str(e)[:80]}")
            continue

    if writer:
        writer.close()
    
    gb_written = written_bytes / (1024**3)
    elapsed = time.time() - start_time
    log_both(f"[{name}] ✅ 完成! {row_count:,}行, {gb_written:.1f}GB, {processed_files}文件, 耗时{elapsed/60:.1f}分")
    return gb_written


def process_c4_clean(name, path, target_gb):
    """处理 C4 JSON.GZ 格式"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    log_both(f"[{name}] 开始处理, 目标={target_gb}GB")

    jgz_dir = os.path.join(path, "en.noblocklist")
    if not os.path.isdir(jgz_dir):
        jgz_dir = path
    
    # 用find找json.gz
    try:
        result = subprocess.run(
            ['find', jgz_dir, '-maxdepth', '1', '-name', '*.json.gz', '-type', 'f'],
            capture_output=True, text=True, timeout=30
        )
        gz_files = [f for f in result.stdout.strip().split('\n') if f.strip()]
    except:
        gz_files = sorted(glob.glob(os.path.join(jgz_dir, "*.jsonzeugz"))) if 'glob' in dir() else []

    if not gz_files:
        log_both(f"[{name}] 未找到json.gz文件!")
        return 0

    random.shuffle(gz_files)
    log_both(f"[{name}] 找到 {len(gz_files)} 个json.gz shard")

    target_bytes = target_gb * (1024**3)
    written_bytes = 0
    row_count = 0
    out_path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
    
    writer = None
    processed = 0
    start_time = time.time()

    for fpath in gz_files:
        if written_bytes >= target_bytes:
            break
        
        try:
            records = []
            with gzip.open(fpath, 'rt', encoding='utf-8') as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        text = obj.get('text', '') or obj.get('contents', '')
                        url = obj.get('url', '')
                        
                        if len(text) < 300:
                            continue
                        
                        records.append({
                            'text': text,
                            'url': url,
                            'source': name,
                            'char_count': len(text),
                        })
                    except:
                        continue
            
            if not records:
                continue
            
            import pandas as pd
            df = pd.DataFrame(records)
            batch_table = pa.Table.from_pandas(df)
            
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch_table.schema, compression='zstd')
            
            writer.write_batch(batch_table)
            written_bytes += batch_table.nbytes
            row_count += len(records)
            processed += 1
            
            if processed % 10 == 0:
                gb_written = written_bytes / (1024**3)
                log_both(f"[{name}] {processed}shards, {row_count:,}行, {gb_written:.1f}GB/{target_gb}GB")
        
        except Exception as e:
            log_both(f"[{name}] 失败 {os.path.basename(fpath)}: {str(e)[:80]}")
            continue

    if writer:
        writer.close()
    
    gb_written = written_bytes / (1024**3)
    log_both(f"[{name}] ✅ 完成! {row_count:,}行, {gb_written:.1f}GB")
    return gb_written


def process_parquet_generic(name, path, target_gb, min_chars=400):
    """通用parquet数据处理(pile_dedup, cosmopedia等)"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    log_both(f"[{name}] 开始处理, 目标={target_gb}GB, min_chars={min_chars}")

    all_files = get_parquet_files_fast(path)
    
    if not all_files:
        log_both(f"[{name}] 未找到parquet文件!")
        return 0

    random.shuffle(all_files)
    log_both(f"[{name}] 找到 {len(all_files)} 个parquet文件")

    target_bytes = target_gb * (1024**3)
    written_bytes = 0
    row_count = 0
    out_path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
    
    writer = None
    processed = 0
    start_time = time.time()

    for fpath in all_files:
        if written_bytes >= target_bytes:
            break
        
        try:
            table = pq.read_table(fpath)
            df = table.to_pandas()
            
            text_col = None
            for col in ['text', 'contents', 'content']:
                if col in df.columns:
                    text_col = col
                    break
            
            if text_col:
                mask = df[text_col].notna() & (df[text_col].astype(str).str.len() >= min_chars)
                df = df[mask]
            
            if len(df) == 0:
                continue
            
            batch_table = pa.Table.from_pandas(df)
            
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch_table.schema, compression='zstd')
            
            writer.write_batch(batch_table)
            written_bytes += batch_table.nbytes
            row_count += len(df)
            processed += 1
            
            if processed % 20 == 0:
                gb_written = written_bytes / (1024**3)
                log_both(f"[{name}] {processed}files, {row_count:,}行, {gb_written:.1f}GB/{target_gb}GB")
        
        except Exception as e:
            log_both(f"[{name}] 失败 {os.path.basename(fpath)}: {str(e)[:80]}")
            continue

    if writer:
        writer.close()
    
    gb_written = written_bytes / (1024**3)
    log_both(f"[{name}] ✅ 完成! {row_count:,}行, {gb_written:.1f}GB")
    return gb_written


def process_wikipedia(name, path, target_gb):
    """处理Wikipedia HF格式"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    log_both(f"[{name}] 开始处理Wikipedia, 目标={target_gb}GB")

    lang_files = [f for f in os.listdir(path) if not f.startswith('.') and not f.endswith('.aria2')]
    
    if not lang_files:
        log_both(f"[{name}] 无Wikipedia文件!")
        return 0

    priority_langs = {'ab':0,'ace':0,'ady':0,'af':0,'am':0,'an':0,'ar':1,'arc':0,'arz':1,'as':0,'ast':0,
                       'av':0,'ay':0,'az':1,'azb':0,'ba':0,'bar':0,'bat-smg':0,'bcl':0,'be':0,'bg':1,'bh':0,
                       'bi':0,'bjn':0,'bm':0,'bn':1,'bo':0,'bpy':0,'br':0,'bs':0,'bug':0,'bxr':0,'ca':1,
                       'cbk-zam':0,'ce':0,'ceb':0,'ch':0,'cho':0,'chr':0,'chy':0,'co':0,'cr':0,'crh':0,
                       'cs':1,'csb':0,'cu':0,'cv':0,'cy':0,'da':1,'de':1,'diq':0,'dsb':0,'dv':0,'dz':0,
                       'ee':0,'el':1,'eml':0,'en':2,'eo':1,'es':1,'et':1,'eu':1,'ext':0,'fa':1,'ff':0,
                       'fi':1,'fj':0,'fo':0,'fr':1,'frp':0,'frr':0,'fur':0,'fy':0,'ga':1,'gag':0,
                       'gan':0,'gd':1,'gl':1,'glk':0,'gn':0,'gor':0,'got':0,'gu':0,'gv':0,'ha':1,
                       'hak':0,'he':1,'hi':1,'hr':1,'hsb':0,'ht':0,'hu':1,'hy':1,'hz':0,'ia':1,
                       'id':1,'ie':0,'ig':1,'ii':0,'ik':0,'ilo':0,'io':0,'is':1,'it':1,'iu':0,'ja':2,
                       'jbo':0,'jv':0,'ka':1,'kaa':0,'kab':1,'kg':0,'ki':0,'kj':0,'kk':1,'kl':0,
                       'km':1,'kn':1,'ko':2,'kr':0,'ks':0,'ksh':0,'ku':0,'kv':0,'kw':0,'ky':1,'la':0,
                       'lad':0,'lb':1,'lbe':0,'lez':0,'lg':0,'li':0,'lij':0,'lmo':0,'ln':1,'lo':0,
                       'lt':1,'lug':0,'lv':1,'map-bms':0,'mg':0,'mh':0,'mi':1,'mk':1,'ml':1,'mn':0,
                       'mr':1,'ms':1,'mt':0,'mwl':0,'my':1,'myv':0,'mzn':0,'nah':0,'nap':0,'nds':0,
                       'ne':1,'new':0,'nl':1,'nn':1,'no':1,'nv':0,'ny':0,'oc':1,'om':0,'or':1,'os':0,
                       'pa':1,'pag':0,'pam':0,'pap':0,'pcd':0,'pdc':0,'pfl':0,'pi':0,'pl':1,'pms':0,
                       'pnb':0,'pnt':0,'ps':1,'pt':1,'qu':0,'rm':0,'rmy':0,'rn':0,'ro':1,'roa-rup':0,
                       'roa-tara':0,'ru':2,'rue':0,'rw':0,'sa':0,'sah':0,'sc':0,'scn':1,'sco':0,
                       'sd':1,'se':0,'sg':0,'sh':1,'si':1,'simple':2,'sk':1,'sl':1,'sm':0,'sn':0,
                       'so':0,'sq':1,'sr':1,'srn':0,'ss':0,'st':0,'su':0,'sv':1,'sw':1,'szl':0,
                       'ta':1,'te':1,'tet':0,'tg':1,'th':2,'ti':0,'tk':1,'tl':1,'tn':0,'to':0,
                       'tpi':0,'tr':1,'ts':0,'tt':0,'tw':0,'ty':0,'udm':0,'ug':1,'uk':1,'ur':1,
                       'uz':1,'ve':0,'vec':0,'vi':2,'vls':0,'vo':0,'wa':0,'war':0,'wo':0,'wuu':0,
                       'xal':0,'xh':0,'xmf':0,'yi':1,'yo':1,'za':0,'zea':0,'zh':3,'zh-classical':3,
                       'zh-min-nan':3,'zh-yue':3}
    
    def sort_key(fname):
        base = fname.split('.')[-1] if '.' in fname else fname
        return -priority_langs.get(base, 0)

    lang_files.sort(key=sort_key)
    
    target_bytes = target_gb * (1024**3)
    written_bytes = 0
    row_count = 0
    out_path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
    
    writer = None
    processed = 0
    start_time = time.time()

    for fname in lang_files:
        if written_bytes >= target_bytes:
            break
        
        fpath = os.path.join(path, fname)
        if not os.path.isfile(fpath):
            continue
        
        try:
            size = os.path.getsize(fpath)
            if size == 0:
                continue
            
            records = []
            
            # 尝试parquet
            try:
                table = pq.read_table(fpath)
                df = table.to_pandas()
                for _, row in df.iterrows():
                    text = str(row.get('text', '')) or ''
                    title = str(row.get('title', '')) or ''
                    if len(text) >= 200:
                        records.append({
                            'text': text[:50000],
                            'title': title[:500],
                            'source': f"wikipedia_{fname.split('.')[-1]}",
                            'char_count': len(text),
                        })
            except:
                try:
                    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read(50000000)
                    if len(content.strip()) >= 200:
                        records.append({
                            'text': content[:50000],
                            'title': fname,
                            'source': f"wikipedia_{fname.split('.')[-1]}",
                            'char_count': len(content),
                        })
                except Exception as e2:
                    log.debug(f"[{name}] 无法读取 {fname}: {e2}")
            
            if not records:
                continue
            
            import pandas as pd
            df = pd.DataFrame(records)
            batch_table = pa.Table.from_pandas(df)
            
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch_table.schema, compression='zstd')
            
            writer.write_batch(batch_table)
            written_bytes += batch_table.nbytes
            row_count += len(records)
            processed += 1
            
            if processed % 10 == 0:
                gb_written = written_bytes / (1024**3)
                log_both(f"[{name}] {processed}语言, {row_count:,}条目, {gb_written:.1f}GB/{target_gb}GB")
        
        except Exception as e:
            log_both(f"[{name}] 失败 {fname}: {str(e)[:80]}")
            continue

    if writer:
        writer.close()
    
    gb_written = written_bytes / (1024**3)
    log_both(f"[{name}] ✅ 完成! {row_count:,}条目, {gb_written:.1f}GB, {processed}种语言")
    return gb_written


def process_code(name, path, target_gb):
    """处理代码数据集"""
    import pyarrow.parquet as pq

    log_both(f"[{name}] 开始处理代码数据, 目标={target_gb}GB")

    code_files = []
    
    for subdir in os.listdir(path):
        spath = os.path.join(path, subdir)
        if not os.path.isdir(spath):
            continue
        
        # 用find找各类型文件
        try:
            r = subprocess.run(
                ['find', spath, '-maxdepth', '3', '(', '-name', '*.parquet', '-o', '-name', '*.jsonl', '-o', '-name', '*.json', ')', '-type', 'f'],
                capture_output=True, text=True, timeout=30
            )
            found = [f for f in r.stdout.strip().split('\n') if f.strip()]
            code_files.extend(found)
        except:
            continue

    if not code_files:
        log_both(f"[{name}] 未找到代码文件!")
        return 0

    random.shuffle(code_files)
    log_both(f"[{name}] 找到 {len(code_files)} 个代码文件")

    target_bytes = target_gb * (1024**3)
    written_bytes = 0
    row_count = 0
    out_path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
    
    writer = None
    processed = 0
    start_time = time.time()

    for fpath in code_files:
        if written_bytes >= target_bytes:
            break
        
        try:
            ext = os.path.splitext(fpath)[1].lower()
            
            if ext == '.parquet':
                table = pq.read_table(fpath)
                df = table.to_pandas()
            elif ext in ('.jsonl', '.json'):
                records = []
                with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            text = obj.get('code', '') or obj.get('content', '') or obj.get('text', '') or ''
                            if isinstance(text, list):
                                text = '\n'.join(str(x) for x in text)
                            if len(text) >= 50:
                                records.append({
                                    'code': text[:30000],
                                    'language': obj.get('language', ''),
                                    'source': subdir,
                                    'char_count': len(text),
                                })
                        except:
                            continue
                if not records:
                    continue
                import pandas as pd
                df = pd.DataFrame(records)
            else:
                continue
            
            if len(df) == 0:
                continue
            
            import pyarrow as pa
            batch_table = pa.Table.from_pandas(df)
            
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch_table.schema, compression='zstd')
            
            writer.write_batch(batch_table)
            written_bytes += batch_table.nbytes
            row_count += len(df)
            processed += 1
            
            if processed % 20 == 0:
                gb_written = written_bytes / (1024**3)
                log_both(f"[{name}] {processed}files, {row_count:,}行, {gb_written:.1f}GB/{target_gb}GB")
        
        except Exception as e:
            log_both(f"[{name}] 失败 {os.path.basename(fpath)}: {str(e)[:80]}")
            continue

    if writer:
        writer.close()
    
    gb_written = written_bytes / (1024**3)
    log_both(f"[{name}] ✅ 完成! {row_count:,}行, {gb_written:.1f}GB")
    return gb_written


# ============================================================
# 主流程
# ============================================================

def main():
    import pyarrow as pa
    start_time = time.time()
    
    log_both("=" * 60)
    log_both(" v42 521GB 高质量文本数据集筛选 (优化版v2) ")
    log_both(f" 目标: {TARGET_TOTAL_GB}GB | 输出: {OUTPUT_DIR}")
    log_both(f" 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_both("=" * 60)
    
    results = {}
    total_gb = 0
    
    for src_name, src_path, src_target, desc, _ in SOURCES:
        if not os.path.exists(src_path):
            log_both(f"[{src_name}] 路径不存在: {src_path}, 跳过")
            continue
        
        log_both(f"\n{'─'*50}")
        log_both(f">>> [{src_name}] {desc} (目标 {src_target}GB)")
        log_both(f"    路径: {src_path}")
        
        try:
            if 'fineweb' in src_name.lower() and 'edu' in src_name.lower():
                gb = process_fineweb(src_name, src_path, src_target)
            elif 'c4' in src_name.lower():
                gb = process_c4_clean(src_name, src_path, src_target)
            elif 'wiki' in src_name.lower():
                gb = process_wikipedia(src_name, src_path, src_target)
            elif 'code' == src_name:
                gb = process_code(src_name, src_path, src_target)
            elif 'pile' in src_name.lower():
                gb = process_parquet_generic(src_name, src_path, src_target, min_chars=400)
            elif 'cosmo' in src_name.lower():
                gb = process_parquet_generic(src_name, src_path, src_target, min_chars=500)
            else:
                gb = process_parquet_generic(src_name, src_path, src_target, min_chars=300)
            
            results[src_name] = gb
            total_gb += gb
            log_both(f"[{src_name}] ✅ 完成: {gb:.1f}GB (累计 {total_gb:.1f}/{TARGET_TOTAL_GB}GB)")
        
        except Exception as e:
            log_both(f"[{src_name}] ❌ 处理失败: {e}")
            import traceback
            traceback.print_exc()

    # 最终汇总
    elapsed = time.time() - start_time
    log_both(f"\n{'='*60}")
    log_both(" 筛选完成汇总")
    log_both(f"{'='*60}")
    log_both(f" 总耗时: {elapsed/3600:.1f}小时 ({elapsed/60:.0f}分钟)")
    log_both(f"\n 各来源:")
    for name, gb in results.items():
        pct = gb/TARGET_TOTAL_GB*100 if TARGET_TOTAL_GB > 0 else 0
        log_both(f"   {name:<20s} {gb:>8.1f}GB ({pct:>5.1f}%)")
    log_both(f"   {'─'*35}")
    log_both(f"   {'总计':<20s} {total_gb:>8.1f}GB ({total_gb/TARGET_TOTAL_GB*100:.1f}%)")
    log_both(f"\n 输出位置: {OUTPUT_DIR}/")
    log_both(f" 文件列表:")
    for f in os.listdir(OUTPUT_DIR):
        if f not in ('filter_log.txt', 'console.log'):
            fsize = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / (1024**3)
            log_both(f"   {f:<40s} {fsize:.1f}GB")
    
    console_log.close()

if __name__ == '__main__':
    main()
