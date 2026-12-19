#!/usr/bin/env python3
"""
MiniMind-O 服务器监控后端
部署在服务器上，提供 RESTful API 供客户端调用
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import subprocess
import threading
import time
import json
from datetime import datetime
import os

app = Flask(__name__)
CORS(app)

# 全局缓存
cache = {
    'gpu': {'data': None, 'timestamp': None},
    'log': {'data': None, 'timestamp': None},
    'progress': {'data': None, 'timestamp': None},
    'processes': {'data': None, 'timestamp': None},
    'checkpoints': {'data': None, 'timestamp': None},
    'server_status': {'data': None, 'timestamp': None},
    'files': {'data': {}, 'timestamp': {}}
}

# 缓存有效期 (秒)
CACHE_TTL = {
    'gpu': 5,
    'log': 2,
    'progress': 3,
    'processes': 5,
    'checkpoints': 10,
    'server_status': 10,
    'files': 10
}

# 项目配置
PROJECT_DIR = "DATA_ROOT/minimind-o/minimind-o-master"
LOG_FILE = "DATA_ROOT/minimind-o/training_t2a.log"

def run_command(cmd, timeout=10):
    """执行 shell 命令"""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding='utf-8',
            errors='ignore'
        )
        return result.stdout.strip(), result.returncode
    except subprocess.TimeoutExpired:
        return "命令超时", -1
    except Exception as e:
        return str(e), -1

def is_cache_valid(cache_key):
    """检查缓存是否有效"""
    if cache[cache_key]['timestamp'] is None:
        return False
    age = time.time() - cache[cache_key]['timestamp']
    return age < CACHE_TTL[cache_key]

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/api/gpu', methods=['GET'])
def get_gpu_info():
    """获取 GPU 信息"""
    if is_cache_valid('gpu'):
        return jsonify({
            'success': True,
            'data': cache['gpu']['data'],
            'cached': True,
            'timestamp': cache['gpu']['timestamp']
        })
    
    cmd = "nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,power.limit --format=csv,noheader"
    stdout, code = run_command(cmd)
    
    if code == 0:
        data = {
            'raw': stdout,
            'parsed': parse_gpu_info(stdout)
        }
        cache['gpu'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    else:
        return jsonify({'success': False, 'error': stdout}), 500

def parse_gpu_info(raw):
    """解析 GPU 信息"""
    try:
        lines = raw.strip().split('\n')
        if not lines:
            return None
        
        parts = [p.strip() for p in lines[0].split(',')]
        if len(parts) >= 7:
            return {
                'name': parts[0],
                'temperature': int(parts[1].split()[0]),
                'utilization': int(parts[2].split()[0]),
                'memory_used': int(parts[3].split()[0]),
                'memory_total': int(parts[4].split()[0]),
                'power_draw': float(parts[5].split()[0]),
                'power_limit': float(parts[6].split()[0])
            }
    except:
        pass
    return None

@app.route('/api/log', methods=['GET'])
def get_training_log():
    """获取训练日志"""
    lines = request.args.get('lines', 100, type=int)
    
    if is_cache_valid('log'):
        cached_data = cache['log']['data']
        # 检查是否有新内容
        cmd = f"wc -l {LOG_FILE} 2>/dev/null | awk '{{print $1}}'"
        current_lines, _ = run_command(cmd)
        if current_lines == cached_data.get('total_lines'):
            return jsonify({
                'success': True,
                'data': cached_data,
                'cached': True
            })
    
    cmd = f"tail -{lines} {LOG_FILE} 2>/dev/null || echo '日志文件不存在'"
    stdout, code = run_command(cmd)
    
    # 获取总行数
    cmd_total = f"wc -l {LOG_FILE} 2>/dev/null | awk '{{print $1}}'"
    total_lines, _ = run_command(cmd_total)
    
    if code == 0:
        data = {
            'content': stdout,
            'lines': stdout.split('\n'),
            'total_lines': total_lines.strip() if total_lines else '0',
            'latest': parse_latest_log(stdout)
        }
        cache['log'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    else:
        return jsonify({'success': False, 'error': stdout}), 500

def parse_latest_log(log_content):
    """解析最新一条日志"""
    try:
        lines = log_content.strip().split('\n')
        for line in reversed(lines):
            if 'Epoch:' in line:
                return parse_log_line(line)
    except:
        pass
    return None

def parse_log_line(log_line):
    """解析日志行"""
    try:
        parts = log_line.split(',')
        epoch_part = parts[0]
        epoch = epoch_part.split('[')[1].split(']')[0]
        step_info = epoch_part.split('(')[1].split(')')[0]
        current_step = step_info.split('/')[0]
        total_steps = step_info.split('/')[1]
        
        metrics = {
            'epoch': epoch,
            'current_step': int(current_step),
            'total_steps': int(total_steps),
            'progress': int(current_step) / int(total_steps) * 100
        }
        
        for part in parts[1:]:
            part = part.strip()
            if 'loss:' in part:
                metrics['loss'] = float(part.split(':')[1].strip())
            elif 'text:' in part:
                metrics['text_loss'] = float(part.split(':')[1].strip())
            elif 'audio:' in part:
                metrics['audio_loss'] = float(part.split(':')[1].strip())
            elif 'lr:' in part:
                metrics['lr'] = float(part.split(':')[1].strip())
            elif 'epoch_time:' in part:
                metrics['eta'] = part.split(':')[1].strip()
        
        return metrics
    except:
        return None

@app.route('/api/progress', methods=['GET'])
def get_progress():
    """获取训练进度"""
    if is_cache_valid('progress'):
        return jsonify({
            'success': True,
            'data': cache['progress']['data'],
            'cached': True
        })
    
    cmd = f"tail -50 {LOG_FILE} 2>/dev/null | grep 'Epoch:' | tail -1"
    stdout, code = run_command(cmd)
    
    if code == 0 and 'Epoch:' in stdout:
        data = parse_log_line(stdout)
        cache['progress'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    else:
        return jsonify({'success': False, 'error': 'No progress data'}), 404

@app.route('/api/processes', methods=['GET'])
def get_processes():
    """获取训练进程"""
    if is_cache_valid('processes'):
        return jsonify({
            'success': True,
            'data': cache['processes']['data'],
            'cached': True
        })
    
    cmd = "ps aux | grep -E 'torchrun|train_sft' | grep -v grep"
    stdout, code = run_command(cmd)
    
    if code == 0:
        processes = []
        for line in stdout.strip().split('\n'):
            if line:
                parts = line.split()
                if len(parts) >= 11:
                    processes.append({
                        'pid': parts[1],
                        'cpu': parts[2],
                        'memory': parts[3],
                        'time': parts[9],
                        'command': ' '.join(parts[10:])
                    })
        
        data = {
            'running': len(processes) > 0,
            'count': len(processes),
            'processes': processes
        }
        cache['processes'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    else:
        return jsonify({'success': True, 'data': {'running': False, 'count': 0}})

@app.route('/api/checkpoints', methods=['GET'])
def get_checkpoints():
    """获取 checkpoint 文件列表"""
    if is_cache_valid('checkpoints'):
        return jsonify({
            'success': True,
            'data': cache['checkpoints']['data'],
            'cached': True
        })
    
    out_dir = os.path.join(PROJECT_DIR, 'out')
    cmd = f"ls -lh {out_dir}/*.pth 2>/dev/null"
    stdout, code = run_command(cmd)
    
    if code == 0 and stdout:
        files = []
        for line in stdout.strip().split('\n'):
            if line and '.pth' in line:
                parts = line.split()
                if len(parts) >= 9:
                    files.append({
                        'name': parts[8],
                        'size': parts[4],
                        'date': parts[5],
                        'time': parts[6]
                    })
        
        data = {'files': files, 'count': len(files)}
        cache['checkpoints'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    else:
        return jsonify({'success': True, 'data': {'files': [], 'count': 0}})

@app.route('/api/server_status', methods=['GET'])
def get_server_status():
    """获取服务器状态"""
    if is_cache_valid('server_status'):
        return jsonify({
            'success': True,
            'data': cache['server_status']['data'],
            'cached': True
        })
    
    # CPU
    cpu_cmd = "top -bn1 | grep 'Cpu(s)' | awk '{print $2}'"
    cpu, _ = run_command(cpu_cmd)
    
    # 内存
    mem_cmd = "free -h | grep Mem | awk '{print $3\"/\"$2}'"
    mem, _ = run_command(mem_cmd)
    
    # 磁盘
    disk_cmd = "df -h / | tail -1 | awk '{print $5}'"
    disk, _ = run_command(disk_cmd)
    
    # 运行时间
    uptime_cmd = "uptime -p"
    uptime, _ = run_command(uptime_cmd)
    
    data = {
        'cpu_usage': cpu.strip() + '%' if cpu else 'N/A',
        'memory': mem.strip() if mem else 'N/A',
        'disk_usage': disk.strip() if disk else 'N/A',
        'uptime': uptime.strip() if uptime else 'N/A'
    }
    
    cache['server_status'] = {'data': data, 'timestamp': time.time()}
    return jsonify({'success': True, 'data': data, 'cached': False})

@app.route('/api/files/list', methods=['POST'])
def list_files():
    """列出目录文件"""
    data = request.json
    directory = data.get('directory', os.path.join(PROJECT_DIR, 'out'))
    
    cache_key = f'files_{directory}'
    if cache_key in cache['files'] and is_cache_valid('files'):
        return jsonify({
            'success': True,
            'data': cache['files'][cache_key],
            'cached': True
        })
    
    cmd = f"ls -lh {directory} 2>/dev/null"
    stdout, code = run_command(cmd)
    
    if code == 0 and stdout:
        files = []
        for line in stdout.strip().split('\n')[1:]:
            if line:
                parts = line.split()
                if len(parts) >= 9:
                    files.append({
                        'name': parts[8],
                        'size': parts[4],
                        'date': parts[5],
                        'time': parts[6]
                    })
        
        result = {'files': files, 'count': len(files)}
        cache['files'][cache_key] = result
        cache['files']['timestamp'] = time.time()
        return jsonify({'success': True, 'data': result, 'cached': False})
    else:
        return jsonify({'success': False, 'error': 'Directory not found'}), 404

@app.route('/api/files/download', methods=['GET'])
def download_file():
    """获取文件下载信息"""
    filepath = request.args.get('path', '')
    if not filepath:
        return jsonify({'success': False, 'error': 'No path specified'}), 400
    
    # 返回文件信息，客户端使用 scp 下载
    cmd = f"ls -lh {filepath} 2>/dev/null"
    stdout, code = run_command(cmd)
    
    if code == 0:
        return jsonify({'success': True, 'info': stdout})
    else:
        return jsonify({'success': False, 'error': 'File not found'}), 404

@app.route('/api/training/start', methods=['POST'])
def start_training():
    """开始训练"""
    data = request.json
    training_type = data.get('type', 't2a')
    
    if training_type == 't2a':
        cmd = f"cd {PROJECT_DIR}/trainer && nohup bash start_training.sh > DATA_ROOT/minimind-o/training_t2a.log 2>&1 &"
        stdout, code = run_command(cmd)
        return jsonify({'success': code == 0, 'message': 'Training started'})
    else:
        return jsonify({'success': False, 'error': 'Unknown training type'})

@app.route('/api/training/stop', methods=['POST'])
def stop_training():
    """停止训练"""
    cmd = "pkill -f 'train_sft_omni' || true"
    run_command(cmd)
    return jsonify({'success': True, 'message': 'Training stopped'})

@app.route('/api/clear_cache', methods=['POST'])
def clear_cache():
    """清理缓存"""
    global cache
    for key in cache:
        if isinstance(cache[key], dict) and 'data' in cache[key]:
            cache[key]['data'] = None
            cache[key]['timestamp'] = None
    return jsonify({'success': True, 'message': 'Cache cleared'})

if __name__ == '__main__':
    print("=" * 50)
    print("MiniMind-O 监控后端启动")
    print("=" * 50)
    print(f"监听地址: http://0.0.0.0:5000")
    print(f"API 文档: http://<server_ip>:5000/api/health")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
