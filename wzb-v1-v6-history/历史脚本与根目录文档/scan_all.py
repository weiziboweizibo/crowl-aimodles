import subprocess
import concurrent.futures
import socket
import re

print("=== 本机网络接口 ===\n")
result = subprocess.run(['ipconfig'], capture_output=True)
output = result.stdout.decode('gbk', errors='ignore')
print(output)

subnets = set()
for line in output.splitlines():
    m = re.match(r'.*IPv4.*:\s*(\d+\.\d+\.\d+\.\d+)', line, re.IGNORECASE)
    if m:
        ip = m.group(1)
        parts = ip.split('.')
        subnets.add(f"{parts[0]}.{parts[1]}.{parts[2]}")

print(f"发现网段: {subnets}\n")

def ping_ip(ip):
    try:
        r = subprocess.run(['ping', '-n', '1', '-w', '300', ip], capture_output=True, timeout=3)
        if r.returncode == 0:
            return ip
    except:
        pass
    return None

def get_mac(ip):
    try:
        r = subprocess.run(['arp', '-a', ip], capture_output=True, timeout=2)
        out = r.stdout.decode('gbk', errors='ignore')
        for line in out.splitlines():
            if ip in line:
                parts = line.split()
                if len(parts) >= 2:
                    return parts[1]
    except:
        pass
    return None

def resolve_hostname(ip):
    try:
        return socket.gethostbyaddr(ip)[0]
    except:
        return None

all_ips = []
for subnet in subnets:
    print(f"扫描 {subnet}.0/24 ...")
    online = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=80) as executor:
        futures = {executor.submit(ping_ip, f'{subnet}.{i}'): i for i in range(1, 255)}
        for future in concurrent.futures.as_completed(futures):
            ip = future.result()
            if ip:
                online.append(ip)
    online.sort(key=lambda x: int(x.split('.')[-1]))
    all_ips.extend(online)
    print(f"  发现 {len(online)} 台设备\n")

print(f"{'='*70}")
print(f"全部在线设备 (共 {len(all_ips)} 台)")
print(f"{'='*70}\n")
print(f"{'IP地址':<18} {'主机名':<28} {'MAC地址'}")
print("-" * 70)

for ip in all_ips:
    mac = get_mac(ip)
    hostname = resolve_hostname(ip)
    print(f"{ip:<18} {(hostname or ''):<28} {(mac or '')}")
