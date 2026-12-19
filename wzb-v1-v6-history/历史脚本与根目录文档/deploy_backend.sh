#!/bin/bash
# 服务器后端部署脚本

echo "=========================================="
echo "  部署 MiniMind-O 监控后端"
echo "=========================================="

# 激活环境
source /REDACTED_HOME/anaconda3/bin/activate
conda activate minimind-o

# 安装依赖
echo "[1/3] 安装 Flask 依赖..."
pip install flask flask-cors -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

# 创建服务目录
echo "[2/3] 创建服务目录..."
mkdir -p DATA_ROOT/minimind-o/backend
cp /tmp/server_backend.py DATA_ROOT/minimind-o/backend/

# 创建 systemd 服务
echo "[3/3] 创建 systemd 服务..."
cat > /etc/systemd/system/minimind-monitor.service << 'EOF'
[Unit]
Description=MiniMind-O Monitor Backend
After=network.target

[Service]
Type=simple
User=REDACTED_USER
WorkingDirectory=DATA_ROOT/minimind-o/backend
ExecStart=/REDACTED_HOME/anaconda3/envs/minimind-o/bin/python DATA_ROOT/minimind-o/backend/server_backend.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# 重新加载并启动服务
systemctl daemon-reload
systemctl enable minimind-monitor
systemctl restart minimind-monitor

echo ""
echo "=========================================="
echo "  部署完成！"
echo "=========================================="
echo ""
echo "服务状态: systemctl status minimind-monitor"
echo "查看日志: journalctl -u minimind-monitor -f"
echo "API 测试: curl http://localhost:5000/api/health"
echo ""
