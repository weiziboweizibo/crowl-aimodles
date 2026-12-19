#!/bin/bash
pkill -9 -f launch_v52_1b 2>/dev/null
sleep 2
cd /REDACTED_HOME/minimind-o-master
rm -f training_output_1b.log
rm -rf checkpoints_v52_1b_textonly/
nohup bash -c 'python launch_v52_1b_textonly.py 2>&1 | tee training_output_1b.log' > /dev/null 2>&1 &
sleep 15
ps aux | grep launch_v52_1b | grep python | grep -v grep | head -2
echo "---LOG---"
tail -30 training_output_1b.log 2>/dev/null
