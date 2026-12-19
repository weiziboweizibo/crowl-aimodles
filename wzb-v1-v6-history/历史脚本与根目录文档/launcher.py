"""
BriLLM Chat - 一键启动器
双击此exe即可启动Web聊天界面
"""

import os
import sys
import time
import subprocess
import threading
import webbrowser

# ============================================================
# 路径配置（相对于exe所在位置）
# ============================================================
def _get_base_dir():
    """获取项目根目录（兼容PyInstaller --onefile模式）"""
    if getattr(sys, 'frozen', False):
        # --onefile 模式: 用 sys.argv[0] 获取真实exe路径
        exe_path = sys.argv[0] if hasattr(sys, '_MEIPASS') else sys.executable
        exe_dir = os.path.dirname(os.path.abspath(exe_path))

        # 如果exe在 dist/ 子目录中，自动向上找项目根目录（含 chat_app/ 的目录）
        candidate = exe_dir
        for _ in range(3):  # 最多向上找3级
            if os.path.isdir(os.path.join(candidate, 'chat_app')):
                return candidate
            parent = os.path.dirname(candidate)
            if parent == candidate:
                break
            candidate = parent

        return exe_dir  # 找不到就返回exe所在目录
    else:
        return os.path.dirname(os.path.abspath(__file__))

_BASE_DIR = _get_BASE_DIR = _get_base_dir()
_CHAT_APP_DIR = os.path.join(_BASE_DIR, 'chat_app')
_MODEL_DIR = os.path.join(_BASE_DIR, 'minimind-o-master')
_HOST = '0.0.0.0'
_PORT = 8800
_URL = f'http://localhost:{_PORT}'
_LOG_FILE = os.path.join(_BASE_DIR, 'launcher_error.log')

# 错误日志（windowed模式下看不到控制台输出时有用）
def _log(msg):
    """写日志到文件 + 控制台"""
    print(msg, flush=True)
    try:
        with open(_LOG_FILE, 'a', encoding='utf-8') as f:
            ts = time.strftime('%Y-%m-%d %H:%M:%S')
            f.write(f'[{ts}] {msg}\n')
    except Exception:
        pass

# 找到Python解释器
def find_python():
    """查找可用的Python解释器"""
    candidates = [
        sys.executable,
        r'C:\Users\REDACTED_USER\AppData\Local\Programs\Python\Python312\python.exe',
        r'D:\anaconda2025\python.exe',
        r'D:\anaconda\python.exe',
        'python',
        'python3',
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return 'python'

# 全局进程引用
_server_process = None

def start_server():
    """启动uvicorn服务器"""
    global _server_process
    python = find_python()

    # 确保模型路径在sys.path中
    env = os.environ.copy()
    env['PYTHONPATH'] = _MODEL_DIR + os.pathsep + env.get('PYTHONPATH', '')

    _log(f'[BriLLM] Python: {python}')
    _log(f'[BriLLM] 工作目录: {_CHAT_APP_DIR}')
    _log(f'[BriLLM] 启动服务器 {_HOST}:{_PORT} ...')

    _server_process = subprocess.Popen(
        [python, '-m', 'uvicorn', 'main_local:app',
         '--host', _HOST, '--port', str(_PORT)],
        cwd=_CHAT_APP_DIR,
        env=env,
        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == 'win32' else 0,
    )
    return _server_process

def wait_and_open_browser(url, delay=2.0):
    """等待服务就绪后打开浏览器"""
    import urllib.request
    for i in range(int(delay * 10)):
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except Exception:
            time.sleep(0.1)
    else:
        pass
    _log(f'\n[BriLLM] 正在打开浏览器: {url}')
    webbrowser.open(url)

def wait_exit(msg="\n按回车退出..."):
    """安全等待用户操作"""
    try:
        input(msg)
    except (EOFError, RuntimeError):
        time.sleep(8)

def main():
    # 清空旧日志
    try:
        open(_LOG_FILE, 'w', encoding='utf-8').close()
    except Exception:
        pass

    os.system('title BriLLM Chat - 本地推理服务') if sys.platform == 'win32' else None

    _log('=' * 50)
    _log('   BriLLM Chat v5.2 - 本地推理版')
    _log('   一键启动器')
    _log('=' * 50)
    _log(f'[DEBUG] frozen={getattr(sys, "frozen", False)}')
    _log(f'[DEBUG] sys.executable={sys.executable}')
    _log(f'[DEBUG] sys.argv[0]={sys.argv[0]}')
    _log(f'[DEBUG] _BASE_DIR={_BASE_DIR}')
    _log(f'[DEBUG] _CHAT_APP_DIR={_CHAT_APP_DIR}')

    # 检查必要文件
    main_py = os.path.join(_CHAT_APP_DIR, 'main_local.py')
    if not os.path.isfile(main_py):
        _log(f'[错误] 找不到主程序: {main_py}')
        _log(f'[ERROR] chat_app 目录不存在或为空！请确保 chat_app/main_local.py 存在')
        _log(f'[DEBUG] _BASE_DIR 下内容:')
        try:
            for item in os.listdir(_BASE_DIR):
                _log(f'       - {item}')
        except Exception as e:
            _log(f'[DEBUG] 列目录失败: {e}')
        wait_exit()
        return

    # 启动服务器
    proc = start_server()
    if proc is None:
        _log('[错误] 无法启动服务器')
        wait_exit()
        return

    _log('')
    _log('=' * 50)
    _log(f'  服务地址: {_URL}')
    _log(f'  按 Ctrl+C 停止服务并退出')
    _log('=' * 50)

    # 后台线程：等待就绪后打开浏览器
    t = threading.Thread(target=wait_and_open_browser, args=(_URL,), daemon=True)
    t.start()

    # 主循环：等待进程结束或用户中断
    try:
        while proc.poll() is None:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        _log('\n\n[BriLLM] 正在停止服务...')
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        _log('[BriLLM] 服务已停止.')

    rc = proc.returncode
    if rc is not None and rc != 0:
        _log(f'\n[BriLLM] 服务异常退出，返回码: {rc}')
        wait_exit()

if __name__ == '__main__':
    main()
