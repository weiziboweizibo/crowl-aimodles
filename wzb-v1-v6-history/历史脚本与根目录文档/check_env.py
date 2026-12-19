#!/usr/bin/env python3
"""检查环境并安装HuggingFace Accelerate"""
import subprocess
import sys

def run_cmd(cmd):
    print(f"\n🔄 执行命令: {cmd}")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("⚠️  stderr:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"❌ 命令失败: {e}")
        return False

print("=" * 70)
print("🛠️ 检查HuggingFace Accelerate环境")
print("=" * 70)

# 1. 检查是否已安装
print("\n📦 检查Accelerate是否已安装...")
try:
    import accelerate
    print(f"✅ Accelerate已安装! 版本: {accelerate.__version__}")
except ImportError:
    print("❌ Accelerate未安装，开始安装...")
    
    # 2. 安装Accelerate
    if run_cmd("pip install accelerate==0.31.0"):
        print("\n✅ Accelerate安装成功!")
    else:
        print("\n⚠️ 安装可能部分成功，再次尝试...")
        run_cmd("pip install accelerate")

# 3. 验证安装
print("\n🔍 验证安装...")
try:
    import accelerate
    print(f"✅ Accelerate已确认可用: v{accelerate.__version__}")
    
    # 4. 检查其他依赖
    from accelerate.utils import get_max_memory
    print("\n📊 检测到的设备内存:")
    try:
        max_memory = get_max_memory()
        for device, mem in max_memory.items():
            if isinstance(mem, int):
                mem_mb = mem / 1024 / 1024
                print(f"   {device}: {mem_mb:.1f} MB")
    except Exception as e:
        print(f"⚠️ 无法获取内存信息: {e}")
    
    print("\n🎉 环境检查完成!")
    
except Exception as e:
    print(f"❌ 验证失败: {e}")
    import traceback
    traceback.print_exc()
