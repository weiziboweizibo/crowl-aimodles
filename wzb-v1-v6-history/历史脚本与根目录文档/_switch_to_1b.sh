#!/bin/bash
# Stop 0.4B training and start 1B training
set -e

echo "=== Step 1: Stopping 0.4B training ==="
# Send SIGINT for graceful shutdown (saves checkpoint)
kill -SIGINT 2051112 2>/dev/null || echo "Process may already be stopped"
echo "SIGINT sent, waiting 30s for graceful save..."
sleep 30

# Check if still running
if pgrep -f "launch_v2_04b_textonly" > /dev/null; then
    echo "Still running, force killing..."
    pkill -9 -f "launch_v2_04b_textonly"
    sleep 5
fi

# Verify stopped
REMAINING=$(pgrep -f "launch_v2_04b_textonly" | wc -l)
if [ "$REMAINING" -gt 0 ]; then
    echo "WARNING: $REMAINING processes still running!"
else
    echo "0.4B training fully stopped."
fi

echo ""
echo "=== Step 2: Starting 1B training ==="
cd /REDACTED_HOME/minimind-o-master

# Clean up any old 1B checkpoints if needed
mkdir -p checkpoints_v52_1b_textonly

# Launch 1B training in background
nohup bash -c 'python launch_v52_1b_textonly.py 2>&1 | tee training_output_1b.log' > /dev/null 2>&1 &
LAUNCH_PID=$!
echo "1B training launched! PID=$LAUNCH_PID"
sleep 3

# Verify it started
if ps -p $LAUNCH_PID > /dev/null; then
    echo "SUCCESS: 1B training is running!"
else
    echo "ERROR: Failed to start 1B training!"
    exit 1
fi

echo ""
echo "=== Done! Monitor with: tail -f /REDACTED_HOME/minimind-o-master/training_output_1b.log ==="
