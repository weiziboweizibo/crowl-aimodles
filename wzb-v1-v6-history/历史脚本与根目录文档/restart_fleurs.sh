#!/bin/bash
# ============================================================
# FLEURS Download Restart + Acceleration Script
# Target: google/fleurs on NAS via hf-mirror.com
# Strategy: HF CLI resume + aria2c parallel acceleration
# ============================================================

set -e

export PATH="/REDACTED_HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER=0

FLEURS_DIR="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG_DIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
ARIA2C="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

mkdir -p "$LOG_DIR"
LOGFILE="$LOG_DIR/fleurs_restart_$(date +%Y%m%d_%H%M%S).log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOGFILE"
}

log "=========================================="
log " FLEURS RESTART + ACCELERATION SCRIPT"
log "=========================================="
log "Target: google/fleurs"
log "Dir: $FLEURS_DIR"
log "HF Endpoint: $HF_ENDPOINT"

# ============================================================
# STEP 1: Check current state
# ============================================================
log ""
log "[STEP 1] Checking current FLEURS state..."

TOTAL_SIZE=$(du -sh "$FLEURS_DIR" 2>/dev/null | cut -f1)
DATA_FILES=$(find "$FLEURS_DIRDATA_ROOT" -type f 2>/dev/null | wc -l)
PARQUET_FILES=$(find "$FLEURS_DIR/parquet-data" -type f 2>/dev/null | wc -l)
LANG_DIRS=$(ls -d "$FLEURS_DIRDATA_ROOT/"*/ 2>/dev/null | wc -l)
INCOMPLETE_COUNT=$(find "$FLEURS_DIR/.cache" -name "*.incomplete" 2>/dev/null | wc -l)

log "  Current size: $TOTAL_SIZE"
log "  Languages:   $LANG_DIRS dirs in data/"
log "  Audio files: $DATA_FILES in data/"
log "  Parquet files: $PARQUET_FILES in parquet-data/"
log "  Incomplete:  $INCOMPLETE_COUNT files"

if [ "$INCOMPLETE_COUNT" -gt 0 ]; then
    log "  Incomplete files:"
    find "$FLEURS_DIR/.cache" -name "*.incomplete" 2>/dev/null | while read f; do
        log "    -> $(basename $f)"
    done
fi

# ============================================================
# STEP 2: Kill any existing stuck hf/aria2 processes for fleurs
# ============================================================
log ""
log "[STEP 2] Cleaning up old processes..."

pkill -f 'hf download.*fleurs' 2>/dev/null && log "  Killed old fleurs hf process" || log "  No old fleurs hf process"
sleep 2

# ============================================================
# STEP 3: Start HF CLI download with RESUME (background)
# ============================================================
log ""
log "[STEP 3] Starting HF CLI download (resume mode)..."

cd "$FLEURS_DIR"

nohup /REDACTED_HOME/.local/bin/hf download \
    google/fleurs \
    --local-dir "$FLEURS_DIR" \
    --resume \
    --max-workers 4 \
    > "$LOGDIR/hf_fleurs_main.log" 2>&1 &

HF_PID=$!
log "  HF CLI started! PID=$HF_PID"
log "  Log: $LOGDIR/hf_fleurs_main.log"
echo $HF_PID > "$LOGDIR/hf_fleurs.pid"

# Wait a moment and check if it started
sleep 5
if kill -0 $HF_PID 2>/dev/null; then
    log "  ✅ HF CLI process confirmed running (PID=$HF_PID)"
else
    log "  ❌ HF CLI failed to start, checking log..."
    tail -20 "$LOGDIR/hf_fleurs_main.log" 2>/dev/null | tee -a "$LOGFILE"
fi

# ============================================================
# STEP 4: Launch aria2c for incomplete files (parallel boost)
# ============================================================
log ""
log "[STEP 4] Launching aria2c acceleration for incomplete files..."

export LD_LIBRARY_PATH="$ARIA_LIB:$LD_LIBRARY_PATH"

INCOMPLETE_FILES=$(find "$FLEURS_DIR/.cache" -name "*.incomplete" 2>/dev/null)

if [ -z "$INCOMPLETE_FILES" ]; then
    log "  No incomplete files found for aria2c (HF may handle all)"
else
    log "  Found incomplete files, launching aria2c..."
    
    # Build URL list for aria2c from incomplete file metadata
    > "$LOGDIR/fleurs_aria2_urls.txt"
    
    for inc_file in $INCOMPLETE_FILES; do
        # Extract the URL from huggingface metadata if possible
        rel_path=$(echo "$inc_file" | sed "s|$FLEURS_DIR/.cache/huggingface/download/||" | sed 's|/[^/]*.incomplete$||')
        log "  Incomplete: $rel_path"
        
        # Construct direct hf-mirror URL
        hf_url="${HF_ENDPOINT}/google/fleurs/resolve/main/${rel_path}"
        echo "$hf_url" >> "$LOGDIR/fleurs_aria2_urls.txt"
    done
    
    log "  URLs prepared: $(wc -l < $LOGDIR/fleurs_aria2_urls.txt) files"
    
    # Launch aria2c with aggressive settings
    nohup $ARIA2C \
        -x 16 \
        -s 16 \
        -j 8 \
        -k 1M \
        --max-concurrent-downloads=8 \
        --split=16 \
        --min-split-size=4M \
        --continue=true \
        --allow-overwrite=true \
        --check-certificate=false \
        --auto-file-renaming=false \
        --dir="$FLEURS_DIR/.cache/huggingface/download" \
        --input-file="$LOGDIR/fleurs_aria2_urls.txt" \
        --log="$LOGDIR/aria2_fleurs.log" \
        --log-level=notice \
        > "$LOGDIR/aria2_fleurs.out" 2>&1 &
    
    ARIA_PID=$!
    log "  aria2c started! PID=$ARIA_PID"
    echo $ARIA_PID > "$LOGDIR/aria2_fleurs.pid"
fi

# ============================================================
# STEP 5: Verify both processes running
# ============================================================
log ""
log "[STEP 5] Verification after 10s..."
sleep 10

HF_RUNNING="❌"
ARIA_RUNNING="❌"

if kill -0 $HF_PID 2>/dev/null; then
    HF_RUNNING="✅"
fi

if [ -n "$ARIA_PID" ] && kill -0 $ARIA_PID 2>/dev/null; then
    ARIA_RUNNING="✅"
fi

log "  HF CLI (PID=$HF_PID):  $HF_RUNNING"
log "  aria2c (PID=${ARIA_PID:-N/A}): $ARIA_RUNNING"

# ============================================================
# SUMMARY
# ============================================================
log ""
log "=========================================="
log " STARTUP COMPLETE"
log "=========================================="
log "HF CLI PID:     $HF_PID  ($HF_RUNNING)"
log "aria2c PID:     ${ARIA_PID:-N/A}  ($ARIA_RUNNING)"
log "Log file:       $LOGFILE"
log "Monitor:        watch -n 5 'du -sh $FLEURS_DIR'"
log "Stop HF:        kill $HF_PID"
log "Stop aria2c:    kill ${ARIA_PID:-N/A}"
log "=========================================="
