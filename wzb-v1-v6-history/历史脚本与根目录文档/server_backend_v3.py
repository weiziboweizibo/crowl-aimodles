#!/usr/bin/env python3
"""
MiniMind-O 服务器监控后端 (v3 - 数据持久化版)
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import subprocess
import threading
import time
import json
from datetime import datetime
import os
from concurrent.futures import ThreadPoolExecutor

app = Flask(__name__)
CORS(app)

# 数据持久化文件
DATA_FILE = "DATA_ROOT/minimind-o/backend/chart_history.json"
MAX_HISTORY = 500

# 全局缓存
cache = {
    'gpu': {'data': None, 'timestamp': None},
    'log': {'data': None, 'timestamp': None},
    'progress': {'data': None, 'timestamp': None},
    'processes': {'data': None, 'timestamp': None},
    'checkpoints': {'data': None, 'timestamp': None},
    'server_status': {'data': None, 'timestamp': None},
    'files': {'data': {}, 'timestamp': {}},
    'chart_history': None  # 图表历史数据
}

CACHE_TTL = {
    'gpu': 0.5,
    'log': 0.3,
    'progress': 0.5,
    'processes': 0.5,
    'checkpoints': 2,
    'server_status': 0.5,
    'files': 2
}

PROJECT_DIR = "DATA_ROOT/minimind-o/minimind-o-master"
LOG_FILE = "DATA_ROOT/minimind-o/training_t2a.log"

executor = ThreadPoolExecutor(max_workers=4)

def load_chart_history():
    """加载图表历史数据"""
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'r') as f:
                data = json.load(f)
                cache['chart_history'] = data
                return data
    except:
        pass
    cache['chart_history'] = {
        'time': [],
        'loss': [],
        'text_loss': [],
        'audio_loss': [],
        'lr': [],
        'gpu_util': [],
        'gpu_mem': [],
        'gpu_temp': []
    }
    return cache['chart_history']

def save_chart_history():
    """保存图表历史数据"""
    try:
        with open(DATA_FILE, 'w') as f:
            json.dump(cache['chart_history'], f)
    except Exception as e:
        print(f"Save chart history error: {e}")

def run_command(cmd, timeout=5):
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, encoding='utf-8', errors='ignore')
        return result.stdout.strip(), result.returncode
    except subprocess.TimeoutExpired:
        return "命令超时", -1
    except Exception as e:
        return str(e), -1

def is_cache_valid(cache_key):
    if cache[cache_key]['timestamp'] is None:
        return False
    return (time.time() - cache[cache_key]['timestamp']) < CACHE_TTL[cache_key]

def fetch_gpu():
    cmd = "nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,power.limit --format=csv,noheader"
    stdout, code = run_command(cmd)
    if code == 0:
        return {'raw': stdout, 'parsed': parse_gpu_info(stdout)}
    return None

def fetch_server_status():
    futures = {
        'cpu': executor.submit(run_command, "top -bn1 | grep 'Cpu(s)' | awk '{print $2}'"),
        'mem': executor.submit(run_command, "free -h | grep Mem | awk '{print $3\"/\"$2}'"),
        'disk': executor.submit(run_command, "df -h / | tail -1 | awk '{print $5}'"),
        'uptime': executor.submit(run_command, "uptime -p")
    }
    results = {k: v.result()[0] for k, v in futures.items()}
    return {
        'cpu_usage': results['cpu'].strip() + '%' if results['cpu'] else 'N/A',
        'memory': results['mem'].strip() if results['mem'] else 'N/A',
        'disk_usage': results['disk'].strip() if results['disk'] else 'N/A',
        'uptime': results['uptime'].strip() if results['uptime'] else 'N/A'
    }

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat(), 'version': '3.0.0'})

@app.route('/api/gpu', methods=['GET'])
def get_gpu_info():
    if is_cache_valid('gpu'):
        return jsonify({'success': True, 'data': cache['gpu']['data'], 'cached': True})
    data = fetch_gpu()
    if data:
        cache['gpu'] = {'data': data, 'timestamp': time.time()}
        # 更新图表历史 - GPU 数据
        if data.get('parsed'):
            history = load_chart_history()
            now = datetime.now().strftime('%H:%M:%S')
            history['time'].append(now)
            history['gpu_util'].append(data['parsed'].get('utilization', 0))
            history['gpu_mem'].append(data['parsed'].get('memory_used', 0))
            history['gpu_temp'].append(data['parsed'].get('temperature', 0))
            # 补齐训练指标
            if not history['loss']:
                history['loss'].append(0)
                history['text_loss'].append(0)
                history['audio_loss'].append(0)
                history['lr'].append(0)
            # 限制长度
            for k in history:
                if isinstance(history[k], list) and len(history[k]) > MAX_HISTORY:
                    history[k] = history[k][-MAX_HISTORY:]
            save_chart_history()
        return jsonify({'success': True, 'data': data, 'cached': False})
    return jsonify({'success': False, 'error': 'GPU info fetch failed'}), 500

@app.route('/api/log', methods=['GET'])
def get_training_log():
    lines = request.args.get('lines', 100, type=int)
    if is_cache_valid('log'):
        cached_data = cache['log']['data']
        cmd = f"wc -l {LOG_FILE} 2>/dev/null | awk '{{print $1}}'"
        current_lines, _ = run_command(cmd)
        if current_lines == cached_data.get('total_lines'):
            return jsonify({'success': True, 'data': cached_data, 'cached': True})
    
    cmd = f"tail -{lines} {LOG_FILE} 2>/dev/null || echo '日志文件不存在'"
    stdout, code = run_command(cmd)
    cmd_total = f"wc -l {LOG_FILE} 2>/dev/null | awk '{{print $1}}'"
    total_lines, _ = run_command(cmd_total)
    
    if code == 0:
        data = {'content': stdout, 'lines': stdout.split('\n'), 'total_lines': total_lines.strip() if total_lines else '0', 'latest': parse_latest_log(stdout)}
        cache['log'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    return jsonify({'success': False, 'error': stdout}), 500

@app.route('/api/progress', methods=['GET'])
def get_progress():
    if is_cache_valid('progress'):
        return jsonify({'success': True, 'data': cache['progress']['data'], 'cached': True})
    cmd = f"tail -50 {LOG_FILE} 2>/dev/null | grep 'Epoch:' | tail -1"
    stdout, code = run_command(cmd)
    if code == 0 and 'Epoch:' in stdout:
        data = parse_log_line(stdout)
        cache['progress'] = {'data': data, 'timestamp': time.time()}
        # 更新图表历史 - 训练指标
        if data:
            history = load_chart_history()
            now = datetime.now().strftime('%H:%M:%S')
            # 只在时间列表为空或不同时追加
            if not history['time'] or history['time'][-1] != now:
                history['time'].append(now)
            history['loss'].append(data.get('loss', 0))
            history['text_loss'].append(data.get('text_loss', 0))
            history['audio_loss'].append(data.get('audio_loss', 0))
            history['lr'].append(data.get('lr', 0))
            # 补齐 GPU 数据
            if not history['gpu_util']:
                history['gpu_util'].append(0)
                history['gpu_mem'].append(0)
                history['gpu_temp'].append(0)
            # 限制长度
            for k in history:
                if isinstance(history[k], list) and len(history[k]) > MAX_HISTORY:
                    history[k] = history[k][-MAX_HISTORY:]
            save_chart_history()
        return jsonify({'success': True, 'data': data, 'cached': False})
    return jsonify({'success': False, 'error': 'No progress data'}), 404

@app.route('/api/processes', methods=['GET'])
def get_processes():
    if is_cache_valid('processes'):
        return jsonify({'success': True, 'data': cache['processes']['data'], 'cached': True})
    cmd = "ps aux | grep -E 'torchrun|train_sft' | grep -v grep"
    stdout, code = run_command(cmd)
    if code == 0:
        processes = []
        for line in stdout.strip().split('\n'):
            if line:
                parts = line.split()
                if len(parts) >= 11:
                    processes.append({'pid': parts[1], 'cpu': parts[2], 'memory': parts[3]})
        data = {'running': len(processes) > 0, 'count': len(processes)}
        cache['processes'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    return jsonify({'success': True, 'data': {'running': False, 'count': 0}})

@app.route('/api/checkpoints', methods=['GET'])
def get_checkpoints():
    if is_cache_valid('checkpoints'):
        return jsonify({'success': True, 'data': cache['checkpoints']['data'], 'cached': True})
    cmd = f"ls -lh {PROJECT_DIR}/out/*.pth 2>/dev/null"
    stdout, code = run_command(cmd)
    if code == 0 and stdout:
        files = []
        for line in stdout.strip().split('\n'):
            if '.pth' in line:
                parts = line.split()
                if len(parts) >= 9:
                    files.append({'name': parts[8], 'size': parts[4], 'date': parts[5], 'time': parts[6]})
        data = {'files': files, 'count': len(files)}
        cache['checkpoints'] = {'data': data, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': data, 'cached': False})
    return jsonify({'success': True, 'data': {'files': [], 'count': 0}})

@app.route('/api/server_status', methods=['GET'])
def get_server_status():
    if is_cache_valid('server_status'):
        return jsonify({'success': True, 'data': cache['server_status']['data'], 'cached': True})
    data = fetch_server_status()
    cache['server_status'] = {'data': data, 'timestamp': time.time()}
    return jsonify({'success': True, 'data': data, 'cached': False})

@app.route('/api/files/list', methods=['POST'])
def list_files():
    data = request.json
    directory = data.get('directory', f'{PROJECT_DIR}/out')
    cache_key = f'files_{directory}'
    if cache_key in cache['files'] and is_cache_valid('files'):
        return jsonify({'success': True, 'data': cache['files'][cache_key], 'cached': True})
    cmd = f"ls -lh {directory} 2>/dev/null"
    stdout, code = run_command(cmd)
    if code == 0 and stdout:
        files = []
        for line in stdout.strip().split('\n')[1:]:
            if line:
                parts = line.split()
                if len(parts) >= 9:
                    files.append({'name': parts[8], 'size': parts[4], 'date': parts[5], 'time': parts[6]})
        result = {'files': files, 'count': len(files)}
        cache['files'][cache_key] = result
        cache['files']['timestamp'] = time.time()
        return jsonify({'success': True, 'data': result, 'cached': False})
    return jsonify({'success': False, 'error': 'Directory not found'}), 404

@app.route('/api/chart/history', methods=['GET'])
def get_chart_history():
    """获取图表历史数据"""
    history = load_chart_history()
    return jsonify({'success': True, 'data': history})

@app.route('/api/chart/clear', methods=['POST'])
def clear_chart_history():
    """清空图表历史"""
    cache['chart_history'] = {'time': [], 'loss': [], 'text_loss': [], 'audio_loss': [], 'lr': [], 'gpu_util': [], 'gpu_mem': [], 'gpu_temp': []}
    save_chart_history()
    return jsonify({'success': True})

@app.route('/api/training/start', methods=['POST'])
def start_training():
    data = request.json
    training_type = data.get('type', 't2a')
    if training_type == 't2a':
        cmd = f"cd {PROJECT_DIR}/trainer && nohup bash start_training.sh > DATA_ROOT/minimind-o/training_t2a.log 2>&1 &"
        run_command(cmd)
        return jsonify({'success': True, 'message': 'Training started'})
    return jsonify({'success': False, 'error': 'Unknown type'})

@app.route('/api/training/stop', methods=['POST'])
def stop_training():
    run_command("pkill -f 'train_sft_omni' || true")
    return jsonify({'success': True, 'message': 'Training stopped'})

def parse_gpu_info(raw):
    try:
        lines = raw.strip().split('\n')
        if not lines: return None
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
    except: pass
    return None

def parse_latest_log(log_content):
    try:
        lines = log_content.strip().split('\n')
        for line in reversed(lines):
            if 'Epoch:' in line:
                return parse_log_line(line)
    except: pass
    return None

def parse_log_line(log_line):
    try:
        parts = log_line.split(',')
        epoch_part = parts[0]
        epoch = epoch_part.split('[')[1].split(']')[0]
        step_info = epoch_part.split('(')[1].split(')')[0]
        current_step = step_info.split('/')[0]
        total_steps = step_info.split('/')[1]
        metrics = {
            'epoch': epoch, 'current_step': int(current_step),
            'total_steps': int(total_steps), 'progress': int(current_step) / int(total_steps) * 100
        }
        for part in parts[1:]:
            part = part.strip()
            if 'loss:' in part: metrics['loss'] = float(part.split(':')[1].strip())
            elif 'text:' in part: metrics['text_loss'] = float(part.split(':')[1].strip())
            elif 'audio:' in part: metrics['audio_loss'] = float(part.split(':')[1].strip())
            elif 'lr:' in part: metrics['lr'] = float(part.split(':')[1].strip())
            elif 'epoch_time:' in part: metrics['eta'] = part.split(':')[1].strip()
        return metrics
    except: return None

if __name__ == '__main__':
    load_chart_history()
    print("=" * 50)
    print("MiniMind-O 监控后端 (v3 数据持久化版) 启动")
    print(f"监听地址: http://0.0.0.0:5000")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
