import paramiko
import sys

def monitor_nas():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
        print("✅ NAS连接成功\n")
        print("=" * 70)
        
        # 命令1: 总体大小
        print("\n📦 [1/5] 总体目录大小")
        print("-" * 50)
        stdin, stdout, stderr = ssh.exec_command("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ 2>/dev/null || echo 'PATH_NOT_FOUND'", timeout=20)
        print(stdout.read().decode().strip())
        
        # 命令2: 各子目录大小
        print("\n📂 [2/5] 各数据集大小排行")
        print("-" * 50)
        cmd = "du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh"
        stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
        lines = stdout.read().decode().strip().split('\n')
        for i, line in enumerate(lines[:25], 1):
            if line.strip():
                print(f"  {i:2}. {line}")
        if len(lines) > 25:
            print(f"  ... 还有 {len(lines)-25} 个目录")
        
        # 命令3: 活跃进程
        print("\n⚡ [3/5] 活跃下载进程")
        print("-" * 50)
        cmd = "ps aux | grep -E 'hf |python.*download' | grep -v grep"
        stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
        procs = stdout.read().decode().strip().split('\n')
        if procs and procs[0].strip():
            for p in procs[:15]:
                if p.strip():
                    print(f"  {p}")
            if len(procs) > 15:
                print(f"  ... 还有 {len(procs)-15} 个进程")
        else:
            print("  ⚠️ 未发现活跃的下载进程!")
        
        # 命令4: 磁盘空间
        print("\n💾 [4/5] 磁盘使用情况")
        print("-" * 50)
        stdin, stdout, stderr = ssh.exec_command("df -h NAS_VOLUME/", timeout=10)
        print(stdout.read().decode().strip())
        
        # 命令5: 最近修改
        print("\n🕐 [5/5] 最近修改的目录 (下载活跃度)")
        print("-" * 50)
        stdin, stdout, stderr = ssh.exec_command("ls -lt NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ | head -20", timeout=10)
        print(stdout.read().decode().strip())
        
        print("\n" + "=" * 70)
        print("✅ 监控完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
    finally:
        ssh.close()

if __name__ == "__main__":
    monitor_nas()
