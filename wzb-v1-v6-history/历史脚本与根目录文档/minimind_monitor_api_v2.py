import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
import os
import json
import requests
from requests.adapters import HTTPAdapter
from datetime import datetime
import time
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from collections import deque

class MiniMindMonitorAppV4:
    """使用 HTTP API 的监控面板 - 多线程后端 + 实时折线图"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("MiniMind-O 监控面板 (API加速版 + 实时图表)")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 700)
        self.root.configure(bg='#1e1e1e')
        
        self.server_ip = "REDACTED_REMOTE_HOST"
        self.api_port = 5000
        self.project_dir = "DATA_ROOT/minimind-o/minimind-o-master"
        self.is_connected = False
        
        # 配置 requests 会话和连接池
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=2)
        self.session.mount('http://', adapter)
        
        # 默认 0.5 秒刷新间隔
        self.refresh_intervals = {
            'log': 1,
            'gpu': 1,
            'progress': 1,
            'status': 1
        }
        
        # 图表数据队列 - 训练指标和GPU指标分开记录
        self.chart_data = {
            'train_count': 0,  # 训练数据点计数
            'gpu_count': 0,    # GPU数据点计数
            'loss': deque(maxlen=100),
            'text_loss': deque(maxlen=100),
            'audio_loss': deque(maxlen=100),
            'lr': deque(maxlen=100),
            'gpu_util': deque(maxlen=100),
            'gpu_mem': deque(maxlen=100),
            'time_labels': deque(maxlen=100)
        }
        
        self.load_config()
        self.create_widgets()
        self.root.after(500, self.auto_test_connection)
        
    def load_config(self):
        config_file = "monitor_config.json"
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    self.server_ip = config.get('server_ip', 'REDACTED_REMOTE_HOST')
                    self.project_dir = config.get('project_dir', 'DATA_ROOT/minimind-o/minimind-o-master')
            except:
                pass
    
    def save_config(self):
        config_file = "monitor_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump({'server_ip': self.server_ip, 'project_dir': self.project_dir}, f, indent=2)
    
    def api_request(self, endpoint, timeout=15, **kwargs):
        try:
            url = f"http://{self.server_ip}:{self.api_port}/api/{endpoint}"
            response = self.session.get(url, timeout=timeout, **kwargs)
            if response.status_code == 200:
                return response.json()
            return {'success': False, 'error': f'HTTP {response.status_code}'}
        except requests.exceptions.ConnectionError:
            return {'success': False, 'error': '连接失败，请检查后端服务是否运行'}
        except requests.exceptions.Timeout:
            return {'success': False, 'error': '请求超时'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def api_post(self, endpoint, data=None, timeout=15):
        try:
            url = f"http://{self.server_ip}:{self.api_port}/api/{endpoint}"
            response = self.session.post(url, json=data, timeout=timeout)
            return response.json()
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def create_widgets(self):
        # 顶部标题栏
        title_frame = tk.Frame(self.root, bg='#2d2d2d', height=50)
        title_frame.pack(fill='x')
        title_frame.pack_propagate(False)
        
        tk.Label(title_frame, text="🤖 MiniMind-O 监控面板 (API加速版 + 实时图表)",
                font=('微软雅黑', 14, 'bold'), bg='#2d2d2d', fg='#00ff00').pack(side='left', padx=20, pady=10)
        
        tk.Label(title_frame, text="⚡ HTTP API 模式", font=('微软雅黑', 10, 'bold'),
                bg='#2d2d2d', fg='#ff8c00').pack(side='right', padx=20)
        
        self.connection_indicator = tk.Label(title_frame, text="●", font=('Arial', 16, 'bold'),
                                            bg='#2d2d2d', fg='#e74c3c')
        self.connection_indicator.pack(side='right', padx=5)
        
        tk.Label(title_frame, text="未连接", font=('微软雅黑', 9),
                bg='#2d2d2d', fg='#cccccc').pack(side='right', padx=5)
        
        # 主内容区域
        paned = ttk.PanedWindow(self.root, orient='horizontal')
        paned.pack(fill='both', expand=True, padx=5, pady=5)
        
        left_frame = tk.Frame(paned, bg='#252526', width=380)
        paned.add(left_frame, weight=1)
        
        right_frame = tk.Frame(paned, bg='#1e1e1e')
        paned.add(right_frame, weight=3)
        
        self.create_left_panel(left_frame)
        self.create_right_panel(right_frame)
        
        # 底部状态栏
        status_frame = tk.Frame(self.root, bg='#007acc', height=25)
        status_frame.pack(fill='x', side='bottom')
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(status_frame, text="就绪 - 使用 HTTP API 通信", font=('微软雅黑', 9),
                                    bg='#007acc', fg='white', anchor='w')
        self.status_label.pack(fill='x', padx=10)
        
    def create_left_panel(self, parent):
        canvas = tk.Canvas(parent, bg='#252526', highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#252526')
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        self.create_server_config(scrollable_frame)
        self.create_server_status(scrollable_frame)
        self.create_training_controls(scrollable_frame)
        self.create_quick_actions(scrollable_frame)
        self.create_refresh_settings(scrollable_frame)
        
    def create_server_config(self, parent):
        frame = tk.LabelFrame(parent, text="⚙️ 服务器配置", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        input_frame = tk.Frame(frame, bg='#2d2d30')
        input_frame.pack(fill='x', pady=3)
        
        tk.Label(input_frame, text="IP:", bg='#2d2d30', fg='#cccccc', font=('微软雅黑', 8), width=6, anchor='w').pack(side='left')
        self.ip_entry = tk.Entry(input_frame, font=('Consolas', 9), bg='#3c3c3c', fg='#ffffff',
                                insertbackground='white', width=18)
        self.ip_entry.insert(0, self.server_ip)
        self.ip_entry.pack(side='left', padx=3)
        
        tk.Label(input_frame, text="端口:", bg='#2d2d30', fg='#cccccc', font=('微软雅黑', 8), width=6, anchor='w').pack(side='left', padx=(10, 0))
        self.port_entry = tk.Entry(input_frame, font=('Consolas', 9), bg='#3c3c3c', fg='#ffffff',
                                  insertbackground='white', width=8)
        self.port_entry.insert(0, str(self.api_port))
        self.port_entry.pack(side='left', padx=3)
        
        btn_frame = tk.Frame(frame, bg='#2d2d30')
        btn_frame.pack(fill='x', pady=5)
        
        tk.Button(btn_frame, text="🔗 连接", bg='#0078d4', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.test_connection, width=14, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        tk.Button(btn_frame, text="💾 保存", bg='#107c10', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.save_settings, width=14, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
    
    def create_server_status(self, parent):
        frame = tk.LabelFrame(parent, text="🖥️ 服务器状态", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        self.server_status_label = tk.Label(frame, text="● 未连接", font=('微软雅黑', 10, 'bold'),
                                           bg='#2d2d30', fg='#e74c3c')
        self.server_status_label.pack(pady=3)
        
        info_grid = tk.Frame(frame, bg='#2d2d30')
        info_grid.pack(fill='x', pady=3)
        
        self.server_info_labels = {}
        infos = [("CPU:", "--"), ("内存:", "--"), ("磁盘:", "--"), ("运行时间:", "--")]
        
        for i, (label, value) in enumerate(infos):
            row, col = i // 2, i % 2
            lbl_frame = tk.Frame(info_grid, bg='#2d2d30')
            lbl_frame.grid(row=row, column=col, sticky='w', padx=5, pady=2)
            tk.Label(lbl_frame, text=label, bg='#2d2d30', fg='#999999', font=('微软雅黑', 8)).pack(side='left')
            val_label = tk.Label(lbl_frame, text=value, bg='#2d2d30', fg='#00ff00', font=('Consolas', 8, 'bold'))
            val_label.pack(side='left')
            self.server_info_labels[label] = val_label
    
    def create_training_controls(self, parent):
        frame = tk.LabelFrame(parent, text="🚀 训练控制", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        tk.Label(frame, text="训练类型:", bg='#2d2d30', fg='#cccccc', font=('微软雅黑', 8)).pack(anchor='w')
        self.training_type = ttk.Combobox(frame, values=["T2A Mini (文本→语音)", "A2A Mini Audio Proj", "A2A Mini 全参数"],
                                         font=('微软雅黑', 8), width=28, state='readonly')
        self.training_type.current(0)
        self.training_type.pack(fill='x', pady=5)
        
        btn_frame = tk.Frame(frame, bg='#2d2d30')
        btn_frame.pack(fill='x', pady=5)
        
        tk.Button(btn_frame, text="▶ 开始", bg='#107c10', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.start_training, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        tk.Button(btn_frame, text="⏹ 停止", bg='#d13438', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.stop_training, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        tk.Button(btn_frame, text="🔄 重启", bg='#ff8c00', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.restart_training, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        
        self.training_status = tk.Label(frame, text="训练状态: 未运行", font=('微软雅黑', 8),
                                       bg='#2d2d30', fg='#888888')
        self.training_status.pack(pady=3, anchor='w')
    
    def create_quick_actions(self, parent):
        frame = tk.LabelFrame(parent, text="⚡ 快捷操作", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        actions = [
            (" 查看 GPU", self.check_gpu, '#0078d4'),
            ("📊 查看进程", self.check_processes, '#886ce4'),
            ("💾 查看 Checkpoints", self.check_checkpoints, '#00b294'),
            ("📈 更新全部", self.update_all, '#107c10'),
            ("📝 导出日志", self.export_log, '#3b3b3b'),
        ]
        
        for i, (text, cmd, color) in enumerate(actions):
            row, col = divmod(i, 2)
            tk.Button(frame, text=text, bg=color, fg='white', font=('微软雅黑', 8),
                     command=cmd, cursor='hand2').grid(row=row, column=col, padx=3, pady=3, sticky='ew')
            frame.grid_columnconfigure(col, weight=1)
    
    def create_refresh_settings(self, parent):
        frame = tk.LabelFrame(parent, text="⏱️ 刷新设置", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        settings = [("日志刷新:", 'log', 1), ("GPU刷新:", 'gpu', 1), ("进度刷新:", 'progress', 1)]
        
        for label, key, default in settings:
            row_frame = tk.Frame(frame, bg='#2d2d30')
            row_frame.pack(fill='x', pady=2)
            tk.Label(row_frame, text=label, bg='#2d2d30', fg='#999999', font=('微软雅黑', 8)).pack(side='left')
            interval_var = tk.IntVar(value=default)
            tk.Spinbox(row_frame, from_=1, to=60, textvariable=interval_var, width=6,
                      font=('Consolas', 8), bg='#3c3c3c', fg='#ffffff').pack(side='left', padx=5)
            tk.Label(row_frame, text="秒", bg='#2d2d30', fg='#999999', font=('微软雅黑', 8)).pack(side='left')
            self.refresh_intervals[key] = interval_var
    
    def create_right_panel(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # GPU 状态页
        self.gpu_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.gpu_frame, text='🎮 GPU 状态')
        self.create_gpu_status(self.gpu_frame)
        
        # 训练日志页
        self.log_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.log_frame, text='📋 训练日志')
        self.create_training_log(self.log_frame)
        
        # 训练进度页
        self.progress_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.progress_frame, text='📊 训练进度')
        self.create_training_progress(self.progress_frame)
        
        # 实时折线图页
        self.chart_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.chart_frame, text=' 实时图表')
        self.create_chart(self.chart_frame)
        
        # 文件管理页
        self.files_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.files_frame, text='📁 文件管理')
        self.create_file_manager(self.files_frame)
    
    def create_gpu_status(self, parent):
        self.gpu_info_text = scrolledtext.ScrolledText(
            parent, font=('Consolas', 10), bg='#1e1e1e', fg='#d4d4d4',
            wrap=tk.WORD, height=20, borderwidth=0, highlightthickness=0, insertbackground='white'
        )
        self.gpu_info_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        ctrl_frame = tk.Frame(parent, bg='#1e1e1e')
        ctrl_frame.pack(fill='x', padx=10, pady=5)
        tk.Button(ctrl_frame, text="🔄 刷新 GPU", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.check_gpu, width=15, cursor='hand2').pack(side='left')
        self.gpu_last_update = tk.Label(ctrl_frame, text="上次更新: --", font=('微软雅黑', 8),
                                       bg='#1e1e1e', fg='#888888')
        self.gpu_last_update.pack(side='right')
    
    def create_training_log(self, parent):
        self.log_text = scrolledtext.ScrolledText(
            parent, font=('Consolas', 9), bg='#1e1e1e', fg='#d4d4d4',
            wrap=tk.WORD, height=30, borderwidth=0, highlightthickness=0, insertbackground='white'
        )
        self.log_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        ctrl_frame = tk.Frame(parent, bg='#1e1e1e')
        ctrl_frame.pack(fill='x', padx=10, pady=5)
        
        self.auto_refresh_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl_frame, text="自动刷新", variable=self.auto_refresh_var,
                      bg='#1e1e1e', fg='#cccccc', font=('微软雅黑', 8), selectcolor='#3c3c3c').pack(side='left')
        
        tk.Button(ctrl_frame, text=" 刷新", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.refresh_log, width=12, cursor='hand2').pack(side='right', padx=3)
        tk.Button(ctrl_frame, text="清空", bg='#d13438', fg='white', font=('微软雅黑', 8),
                 command=lambda: self.log_text.delete('1.0', tk.END), width=12, cursor='hand2').pack(side='right', padx=3)
        
        self.log_last_update = tk.Label(ctrl_frame, text="上次更新: --", font=('微软雅黑', 8),
                                       bg='#1e1e1e', fg='#888888')
        self.log_last_update.pack(side='right', padx=10)
        
        self.auto_refresh_log()
    
    def create_training_progress(self, parent):
        metrics_frame = tk.LabelFrame(parent, text="📊 训练指标", font=('微软雅黑', 9, 'bold'),
                                     bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        metrics_frame.pack(fill='x', padx=10, pady=10)
        
        self.metric_labels = {}
        metrics = [
            ("当前 Epoch:", "--"), ("当前 Step:", "--"), ("总 Steps:", "--"), ("进度:", "--"),
            ("当前 Loss:", "--"), ("Text Loss:", "--"), ("Audio Loss:", "--"),
            ("学习率:", "--"), ("预计剩余:", "--"), ("已用时间:", "--"),
        ]
        
        for i, (label, value) in enumerate(metrics):
            row, col = i // 2, i % 2
            lbl_frame = tk.Frame(metrics_frame, bg='#2d2d30')
            lbl_frame.grid(row=row, column=col, sticky='w', padx=10, pady=3)
            tk.Label(lbl_frame, text=label, bg='#2d2d30', fg='#999999', font=('微软雅黑', 8), width=10, anchor='w').pack(side='left')
            val_label = tk.Label(lbl_frame, text=value, bg='#2d2d30', fg='#00ff00', font=('Consolas', 9, 'bold'))
            val_label.pack(side='left')
            self.metric_labels[label] = val_label
        
        progress_frame = tk.LabelFrame(parent, text=" 训练进度", font=('微软雅黑', 9, 'bold'),
                                      bg='#2d2d30', fg='#ffffff', padx=10, pady=10)
        progress_frame.pack(fill='x', padx=10, pady=10)
        
        self.progress_bar = ttk.Progressbar(progress_frame, orient='horizontal', length=600, mode='determinate')
        self.progress_bar.pack(fill='x', pady=8)
        
        self.progress_label = tk.Label(progress_frame, text="0.00%", font=('Consolas', 16, 'bold'),
                                      bg='#2d2d30', fg='#0078d4')
        self.progress_label.pack(pady=3)
        
        self.progress_last_update = tk.Label(progress_frame, text="上次更新: --", font=('微软雅黑', 8),
                                            bg='#2d2d30', fg='#888888')
        self.progress_last_update.pack(pady=3)
    
    def create_chart(self, parent):
        # 创建 matplotlib 图表
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor='#1e1e1e')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#1e1e1e')
        self.ax.tick_params(colors='#cccccc')
        self.ax.xaxis.label.set_color('#cccccc')
        self.ax.yaxis.label.set_color('#cccccc')
        
        # 初始化图表
        self.ax.set_xlabel('Time', color='#cccccc', fontsize=12)
        self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
        self.ax.set_title('Real-time Training Metrics', color='#ffffff', fontsize=14)
        
        # 创建 Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)
        
        # 控制按钮
        ctrl_frame = tk.Frame(parent, bg='#1e1e1e')
        ctrl_frame.pack(fill='x', padx=10, pady=5)
        
        self.show_loss_var = tk.BooleanVar(value=True)
        self.show_text_loss_var = tk.BooleanVar(value=True)
        self.show_audio_loss_var = tk.BooleanVar(value=True)
        self.show_gpu_var = tk.BooleanVar(value=True)
        self.show_lr_var = tk.BooleanVar(value=False)
        
        tk.Checkbutton(ctrl_frame, text="Loss", variable=self.show_loss_var,
                      bg='#1e1e1e', fg='#ff4444', font=('微软雅黑', 8), selectcolor='#3c3c3c', activebackground='#1e1e1e').pack(side='left', padx=5)
        tk.Checkbutton(ctrl_frame, text="Text Loss", variable=self.show_text_loss_var,
                      bg='#1e1e1e', fg='#44ff44', font=('微软雅黑', 8), selectcolor='#3c3c3c', activebackground='#1e1e1e').pack(side='left', padx=5)
        tk.Checkbutton(ctrl_frame, text="Audio Loss", variable=self.show_audio_loss_var,
                      bg='#1e1e1e', fg='#4444ff', font=('微软雅黑', 8), selectcolor='#3c3c3c', activebackground='#1e1e1e').pack(side='left', padx=5)
        tk.Checkbutton(ctrl_frame, text="GPU Util", variable=self.show_gpu_var,
                      bg='#1e1e1e', fg='#ffff44', font=('微软雅黑', 8), selectcolor='#3c3c3c', activebackground='#1e1e1e').pack(side='left', padx=5)
        tk.Checkbutton(ctrl_frame, text="Learning Rate", variable=self.show_lr_var,
                      bg='#1e1e1e', fg='#ff44ff', font=('微软雅黑', 8), selectcolor='#3c3c3c', activebackground='#1e1e1e').pack(side='left', padx=5)
        
        tk.Button(ctrl_frame, text="清空数据", bg='#d13438', fg='white', font=('微软雅黑', 8),
                 command=self.clear_chart_data, width=12, cursor='hand2').pack(side='right', padx=5)
        
        # 初始绘制
        self.canvas.draw()
    
    def update_chart(self, new_data):
        """更新训练指标图表数据"""
        try:
            if 'loss' in new_data:
                self.chart_data['train_count'] += 1
                now = datetime.now().strftime('%H:%M:%S')
                self.chart_data['time_labels'].append(now)
                self.chart_data['loss'].append(new_data['loss'])
                self.chart_data['text_loss'].append(new_data.get('text_loss', 0))
                self.chart_data['audio_loss'].append(new_data.get('audio_loss', 0))
                self.chart_data['lr'].append(new_data.get('lr', 0))
            self._draw_chart()
        except Exception as e:
            print(f"Chart update error: {e}")
    
    def _draw_chart(self):
        """绘制图表"""
        try:
            self.ax.clear()
            self.ax.set_facecolor('#1e1e1e')
            self.ax.tick_params(colors='#cccccc')
            
            # 使用 max 长度确保所有数据对齐
            n_train = len(self.chart_data['loss'])
            n_gpu = len(self.chart_data['gpu_util'])
            n = max(n_train, n_gpu)
            
            if n == 0:
                self.ax.set_xlabel('Time', color='#cccccc', fontsize=12)
                self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
                self.ax.set_title('Real-time Training Metrics', color='#ffffff', fontsize=14)
                self.canvas.draw()
                return
            
            x_train = list(range(n_train))
            x_gpu = list(range(n_gpu))
            time_labels = list(self.chart_data['time_labels'])
            
            # 绘制训练指标
            if self.show_loss_var.get() and self.chart_data['loss']:
                self.ax.plot(x_train, list(self.chart_data['loss']), color='#ff4444', linewidth=2, label='Loss', marker='o', markersize=3)
            if self.show_text_loss_var.get() and self.chart_data['text_loss']:
                self.ax.plot(x_train, list(self.chart_data['text_loss']), color='#44ff44', linewidth=2, label='Text Loss', marker='s', markersize=3)
            if self.show_audio_loss_var.get() and self.chart_data['audio_loss']:
                self.ax.plot(x_train, list(self.chart_data['audio_loss']), color='#4444ff', linewidth=2, label='Audio Loss', marker='^', markersize=3)
            
            # 绘制 GPU 指标 (使用不同的 x 轴)
            if self.show_gpu_var.get() and self.chart_data['gpu_util']:
                self.ax.plot(x_gpu, list(self.chart_data['gpu_util']), color='#ffff44', linewidth=2, label='GPU Util %', marker='d', markersize=3)
            if self.show_lr_var.get() and self.chart_data['lr']:
                self.ax.plot(x_train, list(self.chart_data['lr']), color='#ff44ff', linewidth=2, label='Learning Rate', marker='x', markersize=3)
            
            self.ax.set_xlabel('Data Point', color='#cccccc', fontsize=12)
            self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
            self.ax.set_title('Real-time Training Metrics', color='#ffffff', fontsize=14)
            self.ax.legend(loc='upper right', facecolor='#2d2d30', labelcolor='#cccccc', fontsize=8)
            self.ax.grid(True, alpha=0.3, color='#666666')
            
            self.canvas.draw()
        except Exception as e:
            print(f"Draw chart error: {e}")
    
    def clear_chart_data(self):
        for key in self.chart_data:
            self.chart_data[key].clear()
        self.ax.clear()
        self.ax.set_facecolor('#1e1e1e')
        self.ax.tick_params(colors='#cccccc')
        self.ax.set_xlabel('Time', color='#cccccc', fontsize=12)
        self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
        self.ax.set_title('Real-time Training Metrics', color='#ffffff', fontsize=14)
        self.canvas.draw()
    
    def create_file_manager(self, parent):
        file_frame = tk.LabelFrame(parent, text=" 模型文件和 Checkpoints", font=('微软雅黑', 9, 'bold'),
                                  bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        file_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        dir_frame = tk.Frame(file_frame, bg='#2d2d30')
        dir_frame.pack(fill='x', pady=5)
        
        tk.Label(dir_frame, text="路径:", bg='#2d2d30', fg='#999999', font=('微软雅黑', 8)).pack(side='left')
        self.file_path_var = tk.StringVar(value=f"{self.project_dir}/out")
        tk.Entry(dir_frame, textvariable=self.file_path_var, font=('Consolas', 8),
                bg='#3c3c3c', fg='#ffffff', width=50).pack(side='left', padx=5, fill='x', expand=True)
        
        tk.Button(dir_frame, text="浏览", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.browse_files, width=8, cursor='hand2').pack(side='left', padx=3)
        tk.Button(dir_frame, text="刷新", bg='#107c10', fg='white', font=('微软雅黑', 8),
                 command=self.browse_files, width=8, cursor='hand2').pack(side='left', padx=3)
        
        columns = ('文件名', '大小', '修改时间')
        self.file_tree = ttk.Treeview(file_frame, columns=columns, show='headings', height=12)
        for col in columns:
            self.file_tree.heading(col, text=col)
            self.file_tree.column(col, width=150, anchor='center')
        self.file_tree.pack(fill='both', expand=True, pady=5)
        
        dl_frame = tk.Frame(file_frame, bg='#2d2d30')
        dl_frame.pack(fill='x', pady=5)
        tk.Button(dl_frame, text="📥 下载", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.download_selected_file, width=15, cursor='hand2').pack(side='left', padx=5)
    
    def auto_test_connection(self):
        self.test_connection(silent=True)
    
    def test_connection(self, silent=False):
        self.update_status("正在连接 API 服务器...")
        self.server_ip = self.ip_entry.get()
        try:
            self.api_port = int(self.port_entry.get())
        except:
            self.api_port = 5000
        
        def test():
            result = self.api_request('health', timeout=3)
            if result.get('success') or result.get('status') == 'ok':
                self.root.after(0, lambda: self.connection_success(silent))
            else:
                if not silent:
                    self.root.after(0, lambda: self.connection_failed(result.get('error', '未知错误')))
                else:
                    self.root.after(0, lambda: self.update_status("连接失败"))
        
        threading.Thread(target=test, daemon=True).start()
    
    def connection_success(self, silent=False):
        self.is_connected = True
        self.server_status_label.config(text="● 已连接 (API)", fg='#00ff00')
        self.connection_indicator.config(fg='#00ff00')
        self.update_status(f"已连接到 {self.server_ip}:{self.api_port} (API模式)")
        
        if not silent:
            messagebox.showinfo("连接成功", f"成功连接到服务器 API\n{self.server_ip}:{self.api_port}")
        
        # 分批更新数据
        self.root.after(500, self.check_gpu)
        self.root.after(1000, self.check_processes)
        self.root.after(1500, self.update_server_status)
        self.root.after(2000, self.check_checkpoints)
        self.root.after(2500, self.parse_training_progress)
    
    def connection_failed(self, error):
        self.is_connected = False
        self.server_status_label.config(text="● 未连接", fg='#e74c3c')
        self.connection_indicator.config(fg='#e74c3c')
        self.update_status(f"连接失败: {error}")
        if not self.is_connected:
            messagebox.showerror("连接失败", f"无法连接到 API 服务器\n\n错误: {error}")
    
    def save_settings(self):
        self.server_ip = self.ip_entry.get()
        self.save_config()
        self.update_status("配置已保存")
        messagebox.showinfo("保存成功", "配置已保存")
    
    def check_gpu(self):
        self.update_status("正在获取 GPU 信息...")
        def fetch():
            result = self.api_request('gpu')
            if result.get('success'):
                data = result['data']
                # 更新 GPU 利用率到图表
                if data.get('parsed'):
                    util = data['parsed'].get('utilization', 0)
                    self.chart_data['gpu_util'].append(util)
                info = f"GPU 状态信息\n{'='*50}\n\n"
                info += f"查询时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                info += f"数据来源: {'缓存' if result.get('cached') else '实时'}\n\n"
                if data.get('parsed'):
                    p = data['parsed']
                    info += f"GPU: {p.get('name', 'N/A')}\n"
                    info += f"温度: {p.get('temperature', 'N/A')}°C\n"
                    info += f"利用率: {p.get('utilization', 'N/A')}%\n"
                    info += f"显存: {p.get('memory_used', 'N/A')}MB / {p.get('memory_total', 'N/A')}MB\n"
                    info += f"功耗: {p.get('power_draw', 'N/A')}W / {p.get('power_limit', 'N/A')}W\n"
                else:
                    info += data.get('raw', '无数据')
                self.root.after(0, lambda: self.update_gpu_info(info))
            else:
                self.root.after(0, lambda: self.update_gpu_info(f"获取失败: {result.get('error')}"))
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_gpu_info(self, info):
        self.gpu_info_text.delete('1.0', tk.END)
        self.gpu_info_text.insert(tk.END, info)
        self.gpu_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
        self.update_status("GPU 信息已更新")
    
    def refresh_log(self):
        def fetch():
            result = self.api_request('log', params={'lines': 100})
            if result.get('success'):
                data = result['data']
                self.root.after(0, lambda: self.update_log(data.get('content', '')))
            else:
                self.root.after(0, lambda: self.update_log(f"获取失败: {result.get('error')}"))
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_log(self, log_text):
        current = self.log_text.get('1.0', tk.END)
        if current != log_text:
            self.log_text.delete('1.0', tk.END)
            self.log_text.insert(tk.END, log_text)
            self.log_text.see(tk.END)
        self.log_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
    
    def auto_refresh_log(self):
        if hasattr(self, 'auto_refresh_var') and self.auto_refresh_var.get() and self.is_connected:
            self.refresh_log()
            self.parse_training_progress()
        
        try:
            interval = self.refresh_intervals['log'].get() * 1000 if hasattr(self.refresh_intervals['log'], 'get') else 1000
        except:
            interval = 1000
        self.root.after(interval, self.auto_refresh_log)
    
    def update_all(self):
        self.update_status("正在更新所有信息...")
        self.check_gpu()
        self.check_processes()
        self.check_checkpoints()
        self.parse_training_progress()
        self.update_server_status()
    
    def parse_training_progress(self):
        def fetch():
            result = self.api_request('progress')
            if result.get('success') and result.get('data'):
                data = result['data']
                self.root.after(0, lambda: self.update_metrics(data))
                # 更新图表
                self.root.after(0, lambda: self.update_chart(data))
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_metrics(self, data):
        try:
            if not data:
                return
            self.metric_labels["当前 Epoch:"].config(text=str(data.get('epoch', '--')))
            self.metric_labels["当前 Step:"].config(text=str(data.get('current_step', '--')))
            self.metric_labels["总 Steps:"].config(text=str(data.get('total_steps', '--')))
            
            progress = data.get('progress', 0)
            self.metric_labels["进度:"].config(text=f"{progress:.2f}%")
            
            if 'loss' in data:
                self.metric_labels["当前 Loss:"].config(text=f"{data['loss']:.4f}")
            if 'text_loss' in data:
                self.metric_labels["Text Loss:"].config(text=f"{data['text_loss']:.4f}")
            if 'audio_loss' in data:
                self.metric_labels["Audio Loss:"].config(text=f"{data['audio_loss']:.4f}")
            if 'lr' in data:
                self.metric_labels["学习率:"].config(text=f"{data['lr']:.8f}")
            if 'eta' in data:
                self.metric_labels["预计剩余:"].config(text=data['eta'])
            
            self.progress_bar['value'] = progress
            self.progress_label.config(text=f"{progress:.2f}%")
            self.progress_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
        except:
            pass
    
    def check_processes(self):
        def fetch():
            result = self.api_request('processes')
            if result.get('success'):
                data = result.get('data', {})
                if data.get('running'):
                    self.root.after(0, self.update_training_status_running)
                else:
                    self.root.after(0, self.update_training_status_idle)
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_training_status_running(self):
        self.training_status.config(text="训练状态: ✅ 运行中", fg='#00ff00')
    
    def update_training_status_idle(self):
        self.training_status.config(text="训练状态: 未运行", fg='#888888')
    
    def check_checkpoints(self):
        def fetch():
            result = self.api_request('checkpoints')
            if result.get('success'):
                data = result.get('data', {})
                self.root.after(0, lambda: self.update_checkpoint_info(data))
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_checkpoint_info(self, data):
        self.file_tree.delete(*self.file_tree.get_children())
        for f in data.get('files', []):
            self.file_tree.insert('', 'end', values=(f['name'], f['size'], f"{f['date']} {f['time']}"))
    
    def update_server_status(self):
        def fetch():
            result = self.api_request('server_status')
            if result.get('success'):
                data = result.get('data', {})
                self.root.after(0, lambda: self.update_server_info(data))
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_server_info(self, data):
        try:
            self.server_info_labels["CPU:"].config(text=data.get('cpu_usage', '--'))
            self.server_info_labels["内存:"].config(text=data.get('memory', '--'))
            self.server_info_labels["磁盘:"].config(text=data.get('disk_usage', '--'))
            self.server_info_labels["运行时间:"].config(text=data.get('uptime', '--'))
        except:
            pass
    
    def start_training(self):
        if not messagebox.askyesno("确认开始训练", "确定要通过 API 启动训练吗？"):
            return
        training_map = {"T2A Mini (文本→语音)": "t2a", "A2A Mini Audio Proj": "a2a_proj", "A2A Mini 全参数": "a2a_full"}
        training_type = training_map[self.training_type.get()]
        def train():
            result = self.api_post('training/start', {'type': training_type})
            if result.get('success'):
                self.root.after(0, lambda: messagebox.showinfo("成功", "训练已通过 API 启动！"))
            else:
                self.root.after(0, lambda: messagebox.showerror("失败", result.get('error')))
        threading.Thread(target=train, daemon=True).start()
    
    def stop_training(self):
        if not messagebox.askyesno("确认停止训练", "确定要停止训练吗？"):
            return
        def stop():
            self.api_post('training/stop')
            self.root.after(0, lambda: messagebox.showinfo("成功", "训练已停止"))
        threading.Thread(target=stop, daemon=True).start()
    
    def restart_training(self):
        if not messagebox.askyesno("确认重启", "确定要重启训练吗？"):
            return
        self.stop_training()
        self.root.after(3000, self.start_training)
    
    def export_log(self):
        def export():
            result = self.api_request('log', params={'lines': 10000})
            if result.get('success'):
                filename = f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(result['data'].get('content', ''))
                self.root.after(0, lambda: messagebox.showinfo("成功", f"日志已导出: {filename}"))
        threading.Thread(target=export, daemon=True).start()
    
    def browse_files(self):
        def fetch():
            result = self.api_post('files/list', {'directory': self.file_path_var.get()})
            if result.get('success'):
                self.root.after(0, lambda: self.update_file_list(result['data']))
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_file_list(self, data):
        self.file_tree.delete(*self.file_tree.get_children())
        for f in data.get('files', []):
            self.file_tree.insert('', 'end', values=(f['name'], f['size'], f"{f['date']} {f['time']}"))
    
    def download_selected_file(self):
        selected = self.file_tree.selection()
        if not selected:
            messagebox.showwarning("警告", "请先选择文件")
            return
        item = self.file_tree.item(selected[0])
        filename = item['values'][0]
        dir_path = self.file_path_var.get()
        def download():
            download_path = os.path.join(os.getcwd(), filename)
            cmd = f"scp REDACTED_USER@{self.server_ip}:{dir_path}/{filename} {download_path}"
            result = os.system(cmd)
            if result == 0:
                self.root.after(0, lambda: messagebox.showinfo("成功", f"已下载: {download_path}"))
            else:
                self.root.after(0, lambda: messagebox.showerror("失败", "下载失败"))
        threading.Thread(target=download, daemon=True).start()
        messagebox.showinfo("提示", "正在下载...")
    
    def update_status(self, message):
        self.status_label.config(text=f"{datetime.now().strftime('%H:%M:%S')} - {message}")


def main():
    root = tk.Tk()
    app = MiniMindMonitorAppV4(root)
    root.mainloop()

if __name__ == "__main__":
    main()
