#!/bin/bash
# ============================================================
# 服务器完整硬件检测脚本 v1.0
# 用法: bash check_server_hardware.sh
# 目标: 全面检测双路1TB内存服务器的硬件配置
# ============================================================

set -euo pipefail

SERVER="REDACTED_USER@REDACTED_REMOTE_HOST"
OUTPUT_FILE="server_hardware_report_$(date +%Y%m%d_%H%M%S).txt"

echo "=========================================="
echo "  🖥️  服务器完整硬件检测"
echo "  目标: ${SERVER}"
echo "  时间: $(date)"
echo "=========================================="
echo ""

# 创建输出文件
exec > >(tee "${OUTPUT_FILE}") 2>&1

echo "=========================================="
echo "📋 1. 操作系统信息"
echo "=========================================="
ssh "${SERVER}" "
echo '--- OS 基本信息 ---'
cat /etc/os-release | head -5
echo ''
echo '--- 内核版本 ---'
uname -r
echo ''
echo '--- 系统架构 ---'
uname -m
echo ''
echo '--- 运行时间与负载 ---'
uptime
echo ''
echo '--- 主机名 ---'
hostname
echo ''
echo '--- 当前用户 ---'
whoami
echo ''
echo '--- 登录用户 ---'
who
"

echo ""
echo "=========================================="
echo "💻 2. CPU 详细配置 (重点: 双路验证)"
echo "=========================================="
ssh "${SERVER} "
echo '--- CPU 型号 (所有物理CPU) ---'
lscpu | grep -E '(Model name|Socket|Core|Thread|CPU\(s\)|Architecture)'
echo ''
echo '--- 物理CPU数量 (Sockets) ---'
lscpu | grep 'Socket(s):'
echo ''
echo '--- 每个Socket的物理核心数 ---'
lscpu | grep 'Core(s) per socket:'
echo ''
echo '--- 每个核心的线程数 ---'
lscpu | grep 'Thread(s) per core:'
echo ''
echo '--- 总逻辑CPU数 ---'
lscpu | grep 'CPU(s):' | head -1
echo ''
echo '--- CPU 频率信息 ---'
lscpu | grep -E '(CPU max MHz|CPU min MHz|CPU MHz|BogoMIPS)'
echo ''
echo '--- CPU 缓存信息 ---'
lscpu | grep -E '(L1d|L1i|L2|L3|cache)'
echo ''
echo '--- CPU 特性标志 ---'
lscpu | grep 'Flags:' | head -c 500
echo '...'
echo ''
echo '--- 各CPU详细信息 (/proc/cpuinfo 前20行) ---'
head -20 /proc/cpuinfo
echo ''
echo '--- CPU 使用率实时状态 (top -bn1) ---'
top -bn1 | head -10
echo ''
echo '--- CPU 调度器和 governor ---'
for cpu in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [ -f \"\$cpu\" ]; then
        echo \"\$(basename \$(dirname \$cpu))): \$(cat \$cpu)\"
    fi
done | head -5
echo '...'
echo ''
echo '--- NUMA拓扑 (关键!) ---'
numactl --hardware 2>/dev/null || echo 'numactl未安装'
echo ''
echo '--- CPU拓扑详情 ---'
lscpu | grep -E '(NUMA node|On-line|Off-line)'
"

echo ""
echo "=========================================="
echo "🧠 3. 内存详细配置 (重点: 1TB验证)"
echo "=========================================="
ssh "${SERVER} "
echo '--- 内存总量 (GB) ---'
free -h | grep Mem:
echo ''
echo '--- 详细内存信息 (MB) ---'
free -m
echo ''
echo '--- Swap使用情况 ---'
free -h | grep Swap:
echo ''
echo '--- 内存条详细信息 (dmidecode) ---'
sudo dmidecode -t memory 2>/dev/null | head -100 || echo '需要sudo权限或未安装dmidecode'
echo ''
echo '--- /proc/meminfo 关键指标 ---'
grep -E '(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapTotal|SwapFree|HugePages|Hugepagesize)' /proc/meminfo
echo ''
echo '--- NUMA内存分布 ---'
numactl --hardware 2>/dev/null | grep -E '(node|size)' || echo '无法获取NUMA信息'
echo ''
echo '--- 内存带宽测试 (估算) ---'
echo '正在运行内存带宽基准测试...'
if command -v mbw &> /dev/null; then
    mbw 1024 2>/dev/null || echo 'mbw执行失败'
elif command -v stream &> /dev/null; then
    stream 2>/dev/null || echo 'stream执行失败'
else
    echo '未安装mbw/stream, 尝试手动估算...'
    # 基于DDR4/DDR5规格估算
    cat /sys/devices/system/node/node*/meminfo 2>/dev/null | head -20
fi
echo ''
echo '--- 内存速度和类型 ---'
sudo dmidecode -t memory 2>/dev/null | grep -E '(Type:|Speed:|Configured Clock Speed:|Size:|Locator:)' | head -40 || echo '无法获取详细内存规格'
"

echo ""
echo "=========================================="
echo "🎮 4. GPU/NPU 加速器检测"
echo "=========================================="
ssh "${SERVER} "
echo '--- NVIDIA GPU (nvidia-smi) ---'
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
    echo ''
    echo '--- NVIDIA驱动版本 ---'
    nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader
    echo ''
    echo '--- CUDA版本 ---'
    nvcc --version 2>/dev/null || echo 'nvcc未安装'
    echo ''
    echo '--- GPU详细信息 ---'
    nvidia-smi -q -d MEMORY,CLOCK,POWER,TEMPERATURE,ECC 2>/dev/null | head -80
else
    echo '❌ 未检测到NVIDIA GPU或nvidia-smi不可用'
fi
echo ''
echo '--- AMD GPU ---'
if command -v rocm-smi &> /dev/null; then
    rocm-smi
else
    echo '❌ 未检测到AMD ROCm'
fi
echo ''
echo '--- 华为NPU (昇腾) ---'
if [ -d /usr/local/Ascend ] || [ -d /usr/local/dtk ]; then
    echo '✅ 检测到华为昇腾NPU环境'
    npu-smi info 2>/dev/null || echo 'npu-smi不可用'
else
    echo '❌ 未检测到华为NPU'
fi
echo ''
echo '--- 寒武纪MLU ---'
if [ -d /opt/cambricon ]; then
    echo '✅ 检测到寒武纪MLU'
    cnmon 2>/dev/null || echo 'cnmon不可用'
else
    echo '❌ 未检测到寒武纪MLU'
fi
echo ''
echo '--- 其他PCIe设备 (可能包含加速器) ---'
lspci | grep -iE '(vga|3d|display|nvidia|amd|ati|accelerator|npu|xilinx|intel)'
"

echo ""
echo "=========================================="
echo "💾 5. 存储系统配置"
echo "=========================================="
ssh "${SERVER} "
echo '--- 磁盘使用概况 ---'
df -hT
echo ''
echo '--- 块设备列表 ---'
lsblk
echo ''
echo '--- SSD/HDD类型识别 ---'
lsblk -d -o name,size,rota,type,mountpoint
echo ''
echo '--- 文件系统类型 ---'
mount | grep -E '(ext4|xfs|btrfs|zfs|nfs|overlay)'
echo ''
echo '--- I/O调度器 ---'
for disk in /sys/block/sd*/queue/scheduler; do
    if [ -f \"\$disk\" ]; then
        echo \"\$(basename \$(dirname \$(dirname \$disk))): \$(cat \$disk)\"
    fi
done
echo ''
echo '--- 磁盘性能测试 (简易) ---'
if [ -w /tmp ]; then
    echo '写入测试 (1GB)...'
    dd if=/dev/zero of=/tmp/test_speed bs=1M count=1024 conv=fdatasync 2>&1 | tail -1
    rm -f /tmp/test_speed
    echo ''
    echo '读取测试...'
    dd if=/dev/zero of=/tmp/test_speed bs=1M count=1024 conv=fdatasync >/dev/null 2>&1
    dd if=/tmp/test_speed of=/dev/null bs=1M 2>&1 | tail -1
    rm -f /tmp/test_speed
fi
echo ''
echo '--- NVMe/SSD详细信息 ---'
sudo smartctl -H /dev/sda 2>/dev/null | head -10 || echo 'smartctl不可用'
sudo hdparm -I /dev/sda 2>/dev/null | head -30 || echo 'hdparm不可用'
"

echo ""
echo "==========================================
echo "🌐 6. 网络配置"
echo "=========================================="
ssh "${SERVER} "
echo '--- 网络接口 ---'
ip addr show
echo ''
echo '--- 网络速率 ---'
for iface in $(ip -o link show | awk -F': ' '{print $2}' | grep -v lo); do
    ethtool \"\$iface\" 2>/dev/null | grep -E '(Speed|Duplex|Link detected)' || true
done
echo ''
echo '--- 网络带宽测试 (iperf3) ---'
if command -v iperf3 &> /dev/null; then
    echo 'iperf3可用但需要另一端运行server端'
else
    echo 'iperf3未安装'
fi
echo ''
echo '--- DNS解析 ---'
ping -c 1 baidu.com 2>/dev/null | head -2 || echo '网络不通或DNS问题'
echo ''
echo '--- 连接数统计 ---'
ss -s
"

echo ""
echo "=========================================="
echo "🔧 7. 系统软件环境"
echo "=========================================="
ssh "${SERVER} "
echo '--- Python环境 ---'
python3 --version 2>/dev/null || python --version 2>/dev/null
echo ''
echo '--- PyTorch版本及CUDA支持 ---'
python3 -c \"import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else None}')\" 2>/dev/null || echo 'PyTorch未安装或导入失败'
echo ''
echo '--- CUDA Toolkit ---'
nvcc --version 2>/dev/null | tail -1 || echo 'CUDA Toolkit未安装'
echo ''
echo '--- cuDNN版本 ---'
cat /usr/local/cuda/include/cudnn_version.h 2>/dev/null | grep CUDNN_MAJOR -A 2 || echo 'cuDNN未安装或路径不同'
echo ''
echo '--- DeepSpeed ---'
python3 -c \"import deepspeed; print(f'DeepSpeed: {deepspeed.__version__}')\" 2>/dev/null || echo 'DeepSpeed未安装'
echo ''
echo '--- 重要库版本 ---'
pip3 list 2>/dev/null | grep -iE '(torch|cuda|deepspeed|transformers|datasets)' || echo 'pip3不可用'
echo ''
echo '--- 编译器 ---'
gcc --version | head -1 2>/dev/null || echo 'gcc未安装'
echo ''
g++ --version | head -1 2>/dev/null || echo 'g++未安装'
echo ''
echo '--- OpenMP/MKL/BLAS ---'
echo 'OpenMP: ' \$(echo | cpp -fopenmp -dM 2>/dev/null | grep _OPENMP | wc -l)
echo 'MKL: ' \$(ldconfig -p 2>/dev/null | grep -i mkl | wc -l)
echo 'BLAS: ' $(ldconfig -p 2>/dev/null | grep -iE '(blas|lapack|openblas)' | wc -l)
"

echo ""
echo "=========================================="
echo "⚡ 8. 性能基准测试 (快速版)"
echo "=========================================="
ssh "${SERVER} "
echo '--- CPU性能测试 (sysbench) ---'
if command -v sysbench &> /dev/null; then
    sysbench cpu --cpu-max-prime=20000 run 2>/dev/null | grep -E '(events per second|total time|total number of events)'
else
    echo 'sysbench未安装, 使用简易测试...'
    # 简易CPU测试
    time (echo \"scale=1000; 4*a(1)\" | bc -l > /dev/null) 2>&1 | grep real
fi
echo ''
echo '--- 内存延迟测试 ---'
if command -v mlc &> /dev/null; then
    mlc --loaded_latency -d0 2>/dev/null | head -10
else
    echo 'mlc (Intel Memory Latency Checker)未安装'
fi
echo ''
echo '--- FLOPS估算 (基于CPU型号) ---'
cpu_model=\$(lscpu | grep 'Model name:' | awk -F: '{print \$2}' | xargs)
echo \"CPU型号: \$cpu_model\"
case \"\$cpu_model\" in
    *Xeon*Gold*6248*)
        echo '理论FP64: ~928 GFLOPS (双路~1856 GFLOPS)'
        ;;
    *Xeon*Platinum*8280*)
        echo '理论FP64: ~1126 GFLOPS (双路~2252 GFLOPS)'
        ;;
    *EPYC*7742*)
        echo '理论FP64: ~1792 GFLOPS (单路, 双路~3584 GFLOPS)'
        ;;
    *)
        echo '请查阅CPU规格手册获取准确FLOPS数据'
        ;;
esac
"

echo ""
echo "=========================================="
echo "📊 9. v5.2训练相关资源检查"
echo "=========================================="
ssh "${SERVER} "
echo '--- 当前训练进程 ---'
ps aux | grep -E '(train_v52|torchrun|python.*train)' | grep -v grep || echo '无训练进程运行'
echo ''
echo '--- 数据集文件 ---'
ls -lh DATA_ROOT/minimind-o/*/dataset/*.parquet 2>/dev/null || ls -lh ./dataset/*.parquet 2>/dev/null || echo '未找到parquet文件'
echo ''
echo '--- Checkpoints ---'
find DATA_ROOT/minimind-o -name '*.pth' -o -name '*.pt' 2>/dev/null | head -10 || find . -name '*.pth' -o -name '*.pt' 2>/dev/null | head -10 || echo '无checkpoint文件'
echo ''
echo '--- 日志文件 ---'
ls -lh DATA_ROOT/minimind-o/*/*.log 2>/dev/null || ls -lh ./*.log 2>/dev/null || echo '无日志文件'
echo ''
echo '--- 系统负载 (训练期间) ---'
cat /proc/loadavg
echo ''
echo '--- 内存占用TOP5 ---'
ps aux --sort=-%mem | head -6
echo ''
echo '--- CPU占用TOP5 ---'
ps aux --sort=-%cpu | head -6
"

echo ""
echo "=========================================="
echo "🎯 10. 综合评估和建议"
echo "=========================================="
ssh "${SERVER} "
echo '生成综合评估报告...'

# 收集关键数据
TOTAL_MEM_GB=\$(free -g | awk '/Mem:/ {print \$2}')
TOTAL_CPU_CORES=\$(nproc)
TOTAL_CPUS=\$(lscpu | grep 'Socket(s):' | awk '{print \$2}')
CORES_PER_SOCKET=\$(lscpu | grep 'Core(s) per socket:' | awk '{print \$4}')

echo ''
echo '╔══════════════════════════════════════════════════════════╗'
echo '║           📊 服务器硬件配置总结                           ║'
echo '╠══════════════════════════════════════════════════════════╣'
printf '║  CPU:          %2d Socket × %2d Core = %3d 逻辑核     \\\n' \"\$TOTAL_CPUS\" \"\$CORES_PER_SOCKET\" \"\$TOTAL_CPU_CORES\"
printf '║  内存:         %4d GB                                   \\\n' \"\$TOTAL_MEM_GB\"
printf '║  GPU:          %s                                       \\\n' \"\$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits 2>/dev/null | tr '\\\\n' ',' | sed 's/,$//' || echo '无')\"
echo '╠══════════════════════════════════════════════════════════╣'
echo '║                                                        ║'

# 内存评估
if [ \"\$TOTAL_MEM_GB\" -ge 900 ]; then
    echo '║  ✅ 内存充足 (>900GB), 可运行大型模型                  ║'
elif [ \"\$TOTAL_MEM_GB\" -ge 500 ]; then
    echo '║  ⚠️  内存中等 (500-900GB), 需优化batch size            ║'
else
    echo '║  ❌ 内存不足 (<500GB), 无法运行23B模型                 ║'
fi

# CPU评估
if [ \"\$TOTAL_CPU_CORES\" -ge 100 ]; then
    echo '║  ✅ CPU核数充足 (>100核), 支持高并行训练              ║'
elif [ \"\$TOTAL_CPU_CORES\" -ge 50 ]; then
    echo '║  ⚠️  CPU核数中等 (50-100核), 训练速度一般             ║'
else
    echo '║  ❌ CPU核数不足 (<50核), 训练会很慢                   ║'
fi

# GPU评估
if nvidia-smi &> /dev/null; then
    GPU_COUNT=\$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits)
    GPU_MEM_TOTAL=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{sum+=\$1} END {print sum}')
    printf '║  ✅ GPU: %d卡 × %d GB = %d GB 显存               \\\n' \"\$GPU_COUNT\" \"\$((GPU_MEM_TOTAL/GPU_COUNT))\" \"\$GPU_MEM_TOTAL\"
else
    echo '║  ⚠️  无GPU, 只能CPU训练 (速度慢50-100x)              ║'
fi

echo '╠══════════════════════════════════════════════════════════╣'
echo '║  💡 建议:                                              ║'

if ! nvidia-smi &> /dev/null; then
    echo '║  1. 强烈建议添加GPU以加速训练 (50-100x提升)          ║'
fi

if [ \"\$TOTAL_MEM_GB\" -lt 512 ]; then
    echo '║  2. 建议增加内存至512GB+ 以支持大batch训练           ║'
fi

echo '║  3. 启用DeepSpeed ZeRO进行分布式训练                    ║'
echo '║  4. 使用BF16混合精度减少显存/内存占用                   ║'
echo '║  5. 配置多线程和数据加载优化                             ║'
echo '╚══════════════════════════════════════════════════════════╝'
"

echo ""
echo "=========================================="
echo "✅ 检测完成!"
echo "=========================================="
echo ""
echo "📄 完整报告已保存到: ${OUTPUT_FILE}"
echo ""
echo "🔍 快速查看命令:"
echo "   cat ${OUTPUT_FILE}"
echo ""
echo "📤 如需上传报告:"
echo "   scp ${OUTPUT_FILE} ."
echo ""
echo "⏰ 检测耗时: $(date +%s)秒"
echo "=========================================="