#!/bin/bash
set -e

echo "=========================================="
echo "  NVIDIA Driver Installation Script"
echo "  Target: RTX 5070 (GB205)"
echo "  OS: Rocky Linux 9.7"
echo "=========================================="
echo ""

# Step 1: Import ELRepo GPG key
echo "[Step 1] Importing ELRepo GPG key..."
rpm --import https://www.elrepo.org/RPM-GPG-KEY-elrepo.org

# Step 2: Install ELRepo for EL9
echo "[Step 2] Installing ELRepo repository..."
dnf install -y https://www.elrepo.org/elrepo-release-9.el9.elrepo.noarch.rpm

# Step 3: Enable nvidia-driver repo
echo "[Step 3] Enabling NVIDIA driver repository..."
dnf config-manager --set-enabled elrepo-kernel

# Step 4: Install NVIDIA driver
echo "[Step 4] Installing NVIDIA driver..."
dnf install -y kmod-nvidia nvidia-x11-drv

# Step 5: Load the module
echo "[Step 5] Loading NVIDIA kernel module..."
modprobe nvidia || echo "Module load failed, will check after reboot"

# Step 6: Verify
echo "[Step 6] Verifying installation..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
    echo ""
    echo "=========================================="
    echo "  SUCCESS: NVIDIA driver installed!"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "  DRIVER INSTALLED (requires reboot)"
    echo "  Please run: sudo reboot"
    echo "=========================================="
fi
