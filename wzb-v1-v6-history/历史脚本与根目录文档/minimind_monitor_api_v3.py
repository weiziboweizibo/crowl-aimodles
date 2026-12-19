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

class MiniMindMonitorAppV5:
    """使用 HTTP API 的监控面板 - GPU bug 修复 + 数据持久化"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("MiniMind-O 监控面板 (数据持久化版)")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 700)
        self.root.configure(bg='#1e1e1e')
        
        self.server_ip = "REDACTED_REMOTE_HOST"
        self.api_port = 5000
        self.api_base = f"http://{self.server_ip}:{self.api_port}"  # 修复#1: 添加api_base属性
        self.project_dir = "DATA_ROOT/minimind-o/minimind-o-master"
        self.is_connected = False
        
        # 实时监听状态
        self.realtime_enabled = True  # 是否启用实时模式
        self.realtime_running = False  # 监听线程是否运行中
        self.known_lines = 0  # 已知的日志行数（用于增量检测）
        self.known_step = 0   # 已知的训练步数（用于进度检测）
        self.realtime_stats = {  # 实时监听统计
            'total_updates': 0,
            'last_update_time': None,
            'avg_latency_ms': 0,
            'max_latency_ms': 0
        }
        
        # 修复#11: 训练类型映射表（提取为类属性，避免重复定义）
        self.training_map = {
            "T2A Mini (文本→语音)": "t2a", 
            "T2A Full (完整数据集)": "t2a_full", 
            "A2A Mini Audio Proj": "a2a_proj", 
            "A2A Mini 全参数": "a2a_full", 
            "A2A Full (完整数据集)": "a2a_full_dataset",
            "BriLLM T2A Mini": "brillm_t2a", 
            "BriLLM T2A Full": "brillm_t2a_full", 
            "BriLLM A2A Proj": "brillm_a2a_proj", 
            "BriLLM A2A Full": "brillm_a2a_full",
            # 新增 DeepSpeed ZeRO-Offload 版本
            "BriLLM T2A +DeepSpeed": "brillm_t2a_deepspeed",
            "BriLLM T2A Full+DS": "brillm_t2a_full_deepspeed",
            "BriLLM A2A Full+DS": "brillm_a2a_full_deepspeed",
            # 🚀 PLUS 版 (SiFu Cache + 3Epochs + LR3e-4)
            "BriLLM A2A MOE PLUS": "brillm_a2a_moe_plus",
            # 🚀 CTM v4.1 完整深度融合版 (12Experts + Dual-Stream + Enhanced Shared)
            "Bri CTM PI A2A MOE": "bri_ctm_pi_a2a_moe"
        }
        
        # 配置 requests 会话和连接池
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=2)
        self.session.mount('http://', adapter)
        
        self.refresh_intervals = {'log': 1, 'gpu': 1, 'progress': 1, 'status': 1}
        
        # 图表数据 (从后端加载)
        self.chart_data = {
            'time': [],
            'loss': [],
            'text_loss': [],
            'audio_loss': [],
            'lr': [],
            'gpu_util': [],
            'gpu_mem': [],
            'gpu_temp': []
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
            return {'success': False, 'error': '连接失败'}
        except requests.exceptions.Timeout:
            return {'success': False, 'error': '请求超时'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def api_post(self, endpoint, data=None, timeout=15):
        try:
            url = f"http://{self.server_ip}:{self.api_port}/api/{endpoint}"
            response = self.session.post(url, json=data, timeout=timeout)
            
            # 🔧 修复: 检查响应内容是否为空或非JSON
            content_type = response.headers.get('Content-Type', '')
            
            if not response.content or len(response.content) == 0:
                return {'success': False, 'error': f'服务器返回空响应 (HTTP {response.status_code})'}
            
            if 'application/json' not in content_type and 'text/' not in content_type:
                # 尝试解析，如果失败则返回原始内容
                try:
                    return response.json()
                except:
                    return {'success': False, 'error': f'服务器返回非JSON内容: {response.text[:200]}'}
            
            # 正常JSON解析
            result = response.json()
            return result
            
        except requests.exceptions.Timeout:
            return {'success': False, 'error': f'请求超时 (>{timeout}秒)'}
        except requests.exceptions.ConnectionError as e:
            return {'success': False, 'error': f'连接失败: {str(e)[:100]}'}
        except ValueError as e:  # JSONDecodeError 是 ValueError 的子类
            return {'success': False, 'error': f'JSON解析失败: {str(e)[:100]}'}
        except Exception as e:
            return {'success': False, 'error': f'未知错误: {str(e)[:100]}'}
    
    def create_widgets(self):
        # 顶部标题栏
        title_frame = tk.Frame(self.root, bg='#2d2d2d', height=50)
        title_frame.pack(fill='x')
        title_frame.pack_propagate(False)
        
        tk.Label(title_frame, text="🤖 MiniMind-O 监控面板 (数据持久化版)",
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
        self.training_type = ttk.Combobox(frame, values=[
            "T2A Mini (文本→语音)",
            "T2A Full (完整数据集)",
            "A2A Mini Audio Proj",
            "A2A Mini 全参数",
            "A2A Full (完整数据集)",
            "BriLLM T2A Mini",
            "BriLLM T2A Full",
            "BriLLM A2A Proj",
            "BriLLM A2A Full",
            # 新增 DeepSpeed ZeRO-Offload 版本
            "BriLLM T2A +DeepSpeed",
            "BriLLM T2A Full+DS",
            "BriLLM A2A Full+DS",
            # 🚀 PLUS 版 (SiFu Cache + 推理加速 7-35x)
            "BriLLM A2A MOE PLUS",
            # 🧬 CTM v4.1 完整深度融合版
            "Bri CTM PI A2A MOE"
        ], font=('微软雅黑', 8), width=28, state='readonly')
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
        
        # 新增：模型配置信息显示区域
        config_frame = tk.LabelFrame(parent, text="📋 模型配置信息", font=('微软雅黑', 9, 'bold'),
                                      bg='#2d2d30', fg='#00ff00', padx=10, pady=8)
        config_frame.pack(fill='x', padx=8, pady=5)
        
        self.model_config_labels = {}
        config_items = [
            ("参数量:", "--", '#ff6b35'),
            ("架构:", "--", '#0078d4'),
            ("MoE:", "OFF", '#888888'),
            ("CPU Offload:", "OFF", '#888888'),
            ("DeepSpeed:", "OFF", '#888888'),
            ("有效Batch:", "--", '#9b59b6')
        ]
        
        for i, (label, value, color) in enumerate(config_items):
            row_frame = tk.Frame(config_frame, bg='#2d2d30')
            row_frame.pack(fill='x', pady=1)
            
            tk.Label(row_frame, text=label, bg='#2d2d30', fg='#999999', 
                    font=('微软雅黑', 8), width=12, anchor='w').pack(side='left')
            
            val_label = tk.Label(row_frame, text=value, bg='#2d2d30', fg=color,
                                font=('Consolas', 9, 'bold'))
            val_label.pack(side='left')
            self.model_config_labels[label] = val_label
        
        # 当训练类型改变时，自动更新配置信息
        self.training_type.bind('<<ComboboxSelected>>', lambda e: self.update_model_config_display())
    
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
            ("🚀 实时模式", self.toggle_realtime_mode, '#ff6b35'),  # 新增：实时模式切换
        ]
        
        for i, (text, cmd, color) in enumerate(actions):
            row, col = divmod(i, 3)  # 改为3列布局以容纳新按钮
            tk.Button(frame, text=text, bg=color, fg='white', font=('微软雅黑', 8),
                     command=cmd, cursor='hand2').grid(row=row, column=col, padx=3, pady=3, sticky='ew')
            frame.grid_columnconfigure(col, weight=1)
        
        # 实时模式状态指示器
        self.realtime_indicator = tk.Label(frame, text="🟢 实时: ON", font=('Consolas', 8), 
                                           bg='#2d2d30', fg='#00ff00', anchor='center')
        self.realtime_indicator.grid(row=2, column=0, columnspan=3, sticky='ew', pady=(5, 0))
    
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
        
        # 算力监控页
        self.resource_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.resource_frame, text='⚡ 算力监控')
        self.create_resource_monitor(self.resource_frame)
    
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
        
        self.ax.set_xlabel('Data Point', color='#cccccc', fontsize=12)
        self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
        self.ax.set_title('Real-time Training Metrics (Persistent)', color='#00ff00', fontsize=14)
        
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
        
        self.chart_status = tk.Label(ctrl_frame, text="数据: 加载中...", font=('微软雅黑', 8), bg='#1e1e1e', fg='#888888')
        self.chart_status.pack(side='right', padx=10)
        
        self.canvas.draw()
    
    def load_chart_from_server(self):
        """从后端加载图表历史数据"""
        def fetch():
            result = self.api_request('chart/history')
            if result.get('success'):
                data = result.get('data', {})
                self.chart_data = {
                    'time': data.get('time', []),
                    'loss': data.get('loss', []),
                    'text_loss': data.get('text_loss', []),
                    'audio_loss': data.get('audio_loss', []),
                    'lr': data.get('lr', []),
                    'gpu_util': data.get('gpu_util', []),
                    'gpu_mem': data.get('gpu_mem', []),
                    'gpu_temp': data.get('gpu_temp', [])
                }
                count = len(self.chart_data['time'])
                self.root.after(0, lambda: self.chart_status.config(text=f"已加载 {count} 条历史数据"))
                self.root.after(0, self._draw_chart)
        threading.Thread(target=fetch, daemon=True).start()
    
    def clear_chart_data(self):
        """清空后端和本地图表数据"""
        if not messagebox.askyesno("确认清空", "确定要清空所有图表历史数据吗？\n\n此操作将删除后端保存的数据！"):
            return
        def clear():
            result = self.api_post('chart/clear')
            if result.get('success'):
                self.chart_data = {'time': [], 'loss': [], 'text_loss': [], 'audio_loss': [], 'lr': [], 'gpu_util': [], 'gpu_mem': [], 'gpu_temp': []}
                self.root.after(0, lambda: self.chart_status.config(text="数据已清空"))
                self.root.after(0, self._draw_chart)
        threading.Thread(target=clear, daemon=True).start()
    
    def _draw_chart(self):
        """绘制图表 - 修复 GPU bug，统一数据长度"""
        try:
            self.ax.clear()
            self.ax.set_facecolor('#1e1e1e')
            self.ax.tick_params(colors='#cccccc')
            
            # 找出最大长度作为 x 轴
            max_len = max(len(self.chart_data['loss']), len(self.chart_data['gpu_util']))
            if max_len == 0:
                self.ax.set_xlabel('Data Point', color='#cccccc', fontsize=12)
                self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
                self.ax.set_title('Real-time Training Metrics (Persistent)', color='#00ff00', fontsize=14)
                self.ax.text(0.5, 0.5, 'No Data', ha='center', va='center', color='#666666', fontsize=20, transform=self.ax.transAxes)
                self.canvas.draw()
                return
            
            # 使用相同的 x 轴
            x = list(range(max_len))
            
            # 补齐数据长度 (防止数组长度不一致)
            def pad(data, length):
                result = list(data)
                if len(result) < length:
                    if result:
                        result.extend([result[-1]] * (length - len(result)))
                    else:
                        result.extend([0] * length)
                return result
            
            loss_data = pad(self.chart_data['loss'], max_len)
            text_data = pad(self.chart_data['text_loss'], max_len)
            audio_data = pad(self.chart_data['audio_loss'], max_len)
            gpu_data = pad(self.chart_data['gpu_util'], max_len)
            lr_data = pad(self.chart_data['lr'], max_len)
            
            # 绘制折线
            if self.show_loss_var.get():
                self.ax.plot(x, loss_data, color='#ff4444', linewidth=2, label='Loss', marker='o', markersize=2, alpha=0.8)
            if self.show_text_loss_var.get():
                self.ax.plot(x, text_data, color='#44ff44', linewidth=2, label='Text Loss', marker='s', markersize=2, alpha=0.8)
            if self.show_audio_loss_var.get():
                self.ax.plot(x, audio_data, color='#4444ff', linewidth=2, label='Audio Loss', marker='^', markersize=2, alpha=0.8)
            if self.show_gpu_var.get():
                self.ax.plot(x, gpu_data, color='#ffff44', linewidth=2, label='GPU Util %', marker='d', markersize=2, alpha=0.8)
            if self.show_lr_var.get():
                self.ax.plot(x, lr_data, color='#ff44ff', linewidth=2, label='Learning Rate', marker='x', markersize=2, alpha=0.8)
            
            self.ax.set_xlabel('Data Point', color='#cccccc', fontsize=12)
            self.ax.set_ylabel('Value', color='#cccccc', fontsize=12)
            self.ax.set_title('Real-time Training Metrics (Persistent)', color='#00ff00', fontsize=14)
            self.ax.legend(loc='upper right', facecolor='#2d2d30', labelcolor='#cccccc', fontsize=8)
            self.ax.grid(True, alpha=0.3, color='#666666')
            
            # x 轴标签
            if max_len > 10:
                step = max_len // 10
                self.ax.set_xticks(x[::step])
                time_labels = self.chart_data['time']
                if time_labels:
                    labels = [time_labels[i] if i < len(time_labels) else '' for i in range(0, max_len, step)]
                    self.ax.set_xticklabels(labels, rotation=45, fontsize=7)
            
            self.canvas.draw()
        except Exception as e:
            print(f"Draw chart error: {e}")
    
    def create_resource_monitor(self, parent):
        """创建算力监控界面"""
        # 主容器
        main_container = tk.Frame(parent, bg='#1e1e1e')
        main_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 顶部：总览卡片
        summary_frame = tk.LabelFrame(main_container, text=" 📊 算力消耗总览 ", font=('微软雅黑', 10, 'bold'),
                                       bg='#2d2d30', fg='#00ff00', padx=10, pady=8)
        summary_frame.pack(fill='x', pady=(0, 10))
        
        # 创建4个指标卡片
        cards_frame = tk.Frame(summary_frame, bg='#2d2d30')
        cards_frame.pack(fill='x', padx=5)
        
        # CPU卡片
        cpu_card = self._create_stat_card(cards_frame, '🖥️ CPU', '#0078d4', 'cpu_total_label', '0%', 'cpu_detail_label', '核时: 0h')
        cpu_card.pack(side='left', fill='both', expand=True, padx=3)
        
        # 内存卡片
        mem_card = self._create_stat_card(cards_frame, '💾 内存', '#9b59b6', 'mem_total_label', '0 GB', 'mem_detail_label', 'RSS: 0 GB')
        mem_card.pack(side='left', fill='both', expand=True, padx=3)
        
        # GPU卡片
        gpu_card = self._create_stat_card(cards_frame, '🎮 GPU', '#27ae60', 'gpu_total_label', '0 MB', 'gpu_detail_label', '利用: 0%')
        gpu_card.pack(side='left', fill='both', expand=True, padx=3)
        
        # 能耗卡片 (新版 - 多硬件功耗 + RMB)
        energy_card = self._create_stat_card(cards_frame, '⚡ 能耗', '#f39c12', 'energy_total_label', '0 kWh', 'energy_detail_label', '成本: ¥0.00')
        energy_card.pack(side='left', fill='both', expand=True, padx=3)
        
        # 中部：详细信息区域（左右分栏）
        detail_frame = tk.Frame(main_container, bg='#1e1e1e')
        detail_frame.pack(fill='both', expand=True, pady=5)
        
        # 左侧：进程列表
        left_panel = tk.LabelFrame(detail_frame, text=" 🔧 训练进程详情 ", font=('微软雅黑', 9, 'bold'),
                                     bg='#2d2d30', fg='#ffffff', padx=8, pady=6)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        # 进程列表Treeview
        columns = ('pid', 'cpu_pct', 'rss_mb', 'threads', 'cpu_time')
        self.process_tree = ttk.Treeview(left_panel, columns=columns, show='headings', height=8,
                                         style='Resource.Treeview')
        
        self.process_tree.heading('pid', text='PID')
        self.process_tree.heading('cpu_pct', text='CPU%')
        self.process_tree.heading('rss_mb', text='内存(MB)')
        self.process_tree.heading('threads', text='线程')
        self.process_tree.heading('cpu_time', text='CPU时间')
        
        self.process_tree.column('pid', width=80, anchor='center')
        self.process_tree.column('cpu_pct', width=70, anchor='center')
        self.process_tree.column('rss_mb', width=100, anchor='center')
        self.process_tree.column('threads', width=60, anchor='center')
        self.process_tree.column('cpu_time', width=90, anchor='center')
        
        tree_scroll = ttk.Scrollbar(left_panel, orient='vertical', command=self.process_tree.yview)
        self.process_tree.configure(yscrollcommand=tree_scroll.set)
        
        self.process_tree.pack(side='left', fill='both', expand=True, padx=(5, 0), pady=5)
        tree_scroll.pack(side='right', fill='y', pady=5)
        
        # 右侧：GPU和系统信息
        right_panel = tk.Frame(detail_frame, bg='#1e1e1e')
        right_panel.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        # GPU信息框
        gpu_info_frame = tk.LabelFrame(right_panel, text=" 🎮 GPU 状态 ", font=('微软雅黑', 9, 'bold'),
                                        bg='#2d2d30', fg='#ffffff', padx=8, pady=6)
        gpu_info_frame.pack(fill='x', pady=(0, 5))
        
        self.gpu_detail_text = scrolledtext.ScrolledText(gpu_info_frame, font=('Consolas', 9), 
                                                          bg='#1a1a2e', fg='#00ff00',
                                                          wrap=tk.WORD, height=8, borderwidth=0,
                                                          highlightthickness=0, state='disabled')
        self.gpu_detail_text.pack(fill='x', padx=5, pady=5)
        
        # 运行时间框
        runtime_frame = tk.LabelFrame(right_panel, text=" ⏱️ 运行统计 ", font=('微软雅黑', 9, 'bold'),
                                      bg='#2d2d30', fg='#ffffff', padx=8, pady=6)
        runtime_frame.pack(fill='both', expand=True)
        
        self.runtime_text = scrolledtext.ScrolledText(runtime_frame, font=('Consolas', 9),
                                                       bg='#1a1a2e', fg='#ffd700',
                                                       wrap=tk.WORD, height=6, borderwidth=0,
                                                       highlightthickness=0, state='disabled')
        self.runtime_text.pack(fill='both', expand=True, padx=5, pady=5)
        
        # 底部控制栏
        ctrl_frame = tk.Frame(main_container, bg='#1e1e1e')
        ctrl_frame.pack(fill='x', pady=(10, 0))
        
        tk.Button(ctrl_frame, text="⚡ 刷新算力", bg='#ff6b35', fg='white', 
                 font=('微软雅黑', 9, 'bold'), command=self.refresh_resources,
                 width=15, cursor='hand2').pack(side='left')
        
        self.resource_auto_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl_frame, text="自动刷新(10s)", variable=self.resource_auto_var,
                      bg='#1e1e1e', fg='#cccccc', font=('微软雅黑', 9),
                      selectcolor='#3c3c3c').pack(side='left', padx=20)
        
        self.resource_last_update = tk.Label(ctrl_frame, text="上次更新: --", 
                                           font=('Consolas', 9), bg='#1e1e1e', fg='#888888')
        self.resource_last_update.pack(side='right')
        
        # 启动自动刷新
        self.auto_refresh_resources()
    
    def _create_stat_card(self, parent, title, color, value_var_name, default_value, detail_var_name, default_detail):
        """创建统计卡片"""
        card = tk.Frame(parent, bg='#252526', relief='flat', bd=1)
        
        header = tk.Label(card, text=title, font=('微软雅黑', 9, 'bold'), 
                          bg='#252526', fg=color)
        header.pack(pady=(8, 2))
        
        value_label = tk.Label(card, text=default_value, font=('Consolas', 16, 'bold'),
                                bg='#252526', fg='#ffffff')
        value_label.pack()
        setattr(self, value_var_name, value_label)
        
        detail_label = tk.Label(card, text=default_detail, font=('Consolas', 8),
                                 bg='#252526', fg='#888888')
        detail_label.pack(pady=(2, 8))
        setattr(self, detail_var_name, detail_label)
        
        return card
    
    def refresh_resources(self):
        """刷新算力数据"""
        def fetch():
            result = self.api_request('resources')
            if result.get('success'):
                data = result['data']
                self.root.after(0, lambda: self.update_resources_display(data))
            else:
                self.root.after(0, lambda: self.update_resources_display(None))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_resources_display(self, data):
        """更新算力显示"""
        if not data:
            return
        
        try:
            # 更新总览卡片
            cpu_data = data.get('cpu', {})
            mem_data = data.get('memory', {})
            gpu_data = data.get('gpu', {})
            summary = data.get('summary', {})
            
            # CPU卡片
            self.cpu_total_label.config(text=f"{cpu_data.get('total_cpu_pct', 0)}%")
            self.cpu_detail_label.config(text=f"核时: {cpu_data.get('cpu_core_hours', 0):.2f}h | {cpu_data.get('formatted_cpu_time', 'N/A')}")
            
            # 内存卡片
            self.mem_total_label.config(text=f"{mem_data.get('total_rss_gb', 0):.1f} GB")
            self.mem_detail_label.config(text=f"RSS: {mem_data.get('total_rss_gb', 0):.1f}G | VSZ: {mem_data.get('total_vsz_gb', 0):.1f}G")
            
            # GPU卡片
            gpu_mem_gb = gpu_data.get('training_gpu_memory_gb', 0)
            gpu_util = gpu_data.get('gpu_util_pct', 0)
            self.gpu_total_label.config(text=f"{gpu_mem_gb:.1f} GB")
            self.gpu_detail_label.config(text=f"利用: {gpu_util}% | 温度: {gpu_data.get('temperature_c', 0)}°C")
            
            # 能耗卡片 (新版 - RMB + 多硬件)
            energy_data = data.get('energy_cost', {})
            power_data = data.get('power_breakdown', {}).get('summary', {})
            energy_kwh = energy_data.get('energy_kwh', summary.get('energy_kwh', 0))
            cost_rmb = energy_data.get('cost_rmb', summary.get('estimated_cost_rmb', 0))
            total_power_w = summary.get('total_power_w', power_data.get('wall_power_w', 0))
            
            self.energy_total_label.config(text=f"{energy_kwh:.3f} kWh")
            self.energy_detail_label.config(text=f"¥{cost_rmb:.2f} | {total_power_w:.0f}W | {summary.get('runtime_formatted', 'N/A')}")
            
            # 更新进程列表
            for item in self.process_tree.get_children():
                self.process_tree.delete(item)
            
            for proc in data.get('processes', []):
                self.process_tree.insert('', 'end', values=(
                    proc['pid'],
                    f"{proc['cpu_pct']:.1f}",
                    f"{proc['rss_mb']:.1f}",
                    proc['threads'],
                    f"{proc['cpu_seconds']:.0f}s"
                ))
            
            # 更新GPU详情文本
            self.gpu_detail_text.config(state='normal')
            self.gpu_detail_text.delete('1.0', tk.END)
            
            gpu_lines = [
                f"GPU型号:       {gpu_data.get('name', 'N/A')}",
                f"显存总量:      {gpu_data.get('memory_total_mb', 0):,} MB ({gpu_data.get('memory_total_mb', 0)/1024:.1f} GB)",
                f"训练程序占用:  {gpu_data.get('training_gpu_memory_mb', 0):,} MB ({gpu_mem_gb:.2f} GB)",
                f"显存利用率:    {gpu_data.get('mem_util_pct', 0)}%",
                f"GPU利用率(SM): {gpu_data.get('gpu_util_pct', 0)}%",
                f"温度:          {gpu_data.get('temperature_c', 0)}°C",
                f"功耗:          {gpu_data.get('power_w', 0):.1f} W / {gpu_data.get('power_limit_w', 0):.0f} W",
                f"进程数:        {data.get('process_count', 0)} 个"
            ]
            self.gpu_detail_text.insert(tk.END, '\n'.join(gpu_lines))
            self.gpu_detail_text.config(state='disabled')
            
            # 更新运行时间文本 (新版 - 多硬件功耗详情)
            self.runtime_text.config(state='normal')
            self.runtime_text.delete('1.0', tk.END)
            
            # 获取功耗明细
            power_breakdown = data.get('power_breakdown', {})
            energy_cost = data.get('energy_cost', {})
            power_cpu = power_breakdown.get('cpu', {})
            power_gpu = power_breakdown.get('gpu', {})
            power_mem = power_breakdown.get('memory', {})
            power_storage = power_breakdown.get('storage', {})
            power_other = power_breakdown.get('other', {})
            power_summary = power_breakdown.get('summary', {})
            
            # 能耗占比
            pct = energy_cost.get('percentage', {})
            
            runtime_lines = [
                f"{'='*45}",
                f"⚡ 多硬件功耗实时监控 (v2)",
                f"{'='*45}",
                f"",
                f"📊 总览:",
                f"  运行时长:       {summary.get('runtime_formatted', 'N/A')}",
                f"  累计CPU时间:   {cpu_data.get('formatted_cpu_time', 'N/A')}",
                f"  CPU核心·小时:  {cpu_data.get('cpu_core_hours', 0):.2f} 核心小时",
                f"",
                f"💡 实时功耗分布 (墙插总功率: {power_summary.get('wall_power_w', 0):.1f} W):",
                f"  ┌─ CPU:         {power_cpu.get('power_w', 0):>7.1f} W ({pct.get('cpu_pct', 0):>5.1f}%)",
                f"  ├─ GPU:         {power_gpu.get('power_w', 0):>7.1f} W ({pct.get('gpu_pct', 0):>5.1f}%) [nvidia-smi实测]",
                f"  ├─ 内存:        {power_mem.get('power_w', 0):>7.1f} W ({pct.get('memory_pct', 0):>5.1f}%) [{power_mem.get('used_gb', 0):.1f} GB]",
                f"  ├─ 存储:        {power_storage.get('power_w', 0):>7.1f} W  [{power_storage.get('type', 'SSD')}]",
                f"  ├─ 其他:        {power_other.get('power_w', 0):>7.1f} W  [主板/风扇/网络]",
                f"  └─ 电源损耗:    {power_summary.get('psu_loss_w', 0):>7.1f} W  [效率{power_summary.get('efficiency_pct', 0)}%]",
                f"",
                f"🔋 能耗统计 (电价: ¥{energy_cost.get('price_per_kwh', 0.5)}/kWh):",
                f"  总能耗:        {energy_kwh:.4f} kWh",
                f"  总成本:        ¥{cost_rmb:.3f} RMB",
                f"",
                f"  各组件能耗明细:",
                f"    CPU能耗:     {energy_cost.get('breakdown_by_component', {}).get('cpu_kwh', 0):.4f} kWh",
                f"    GPU能耗:     {energy_cost.get('breakdown_by_component', {}).get('gpu_kwh', 0):.4f} kWh",
                f"    内存能耗:    {energy_cost.get('breakdown_by_component', {}).get('memory_kwh', 0):.4f} kWh",
                f"    存储能耗:    {energy_cost.get('breakdown_by_component', {}).get('storage_kwh', 0):.4f} kWh",
                f"    其他+损耗:   {(energy_cost.get('breakdown_by_component', {}).get('other_hw_kwh', 0) + energy_cost.get('breakdown_by_component', {}).get('psu_loss_kwh', 0)):.4f} kWh",
                f"",
                f"💾 内存使用:",
                f"  RSS总内存:     {mem_data.get('total_rss_gb', 0):.2f} GB",
                f"  VSZ虚拟内存:   {mem_data.get('total_vsz_gb', 0):.2f} GB",
                f"  最大进程内存:  {mem_data.get('max_rss_mb', 0)/1024:.2f} GB",
                f"  内存·时间积分:{mem_data.get('mem_gb_hour', 0):.2f} GB·小时",
                f"",
                f"⚙️ 其他信息:",
                f"  总线程数:       {cpu_data.get('total_threads', 0)} 个",
                f"  训练进程数:     {data.get('process_count', 0)} 个"
            ]
            self.runtime_text.insert(tk.END, '\n'.join(runtime_lines))
            self.runtime_text.config(state='disabled')
            
            # 更新时间戳
            self.resource_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
            
        except Exception as e:
            print(f"Update resources display error: {e}")
    
    def auto_refresh_resources(self):
        """自动刷新资源监控"""
        if hasattr(self, 'resource_auto_var') and self.resource_auto_var.get():
            self.refresh_resources()
        self.root.after(10000, self.auto_refresh_resources)
    
    # ========== 实时数据推送 (Long Polling) ==========
    def start_realtime_listener(self):
        """
        启动实时监听线程 - 使用长轮询实现零延迟数据更新
        
        工作原理:
        1. 持续调用后端 /api/realtime 长轮询API
        2. 后端在有新数据时立即返回（通常<1秒延迟）
        3. 前端收到数据后立即更新UI
        4. 无新数据时后端阻塞等待（节省资源）
        
        优势:
        - 零延迟：日志产生即显示
        - 低开销：无数据时不返回
        - 可靠性：有超时机制防止死锁
        """
        if not self.is_connected or self.realtime_running:
            return
        
        self.realtime_running = True
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 启动实时监听模式")
        
        def listener_loop():
            """实时监听主循环"""
            while self.realtime_enabled and self.is_connected:
                try:
                    # 调用长轮询API
                    training_type = self.get_current_training_type()
                    
                    start_time = time.time()
                    result = self.session.get(
                        f'{self.api_base}/api/realtime',
                        params={
                            'type': training_type,
                            'known_lines': self.known_lines,
                            'known_step': self.known_step,
                            'timeout': 30  # 后端最长等待30秒
                        },
                        timeout=35  # 前端超时比后端多5秒
                    )
                    
                    latency_ms = (time.time() - start_time) * 1000
                    
                    if result.status_code == 200:
                        data = result.json()
                        
                        if data.get('has_new_data'):
                            # 有新数据！立即更新UI
                            self.root.after(0, lambda d=data: self.handle_realtime_update(d))
                            
                            # 更新统计
                            self.realtime_stats['total_updates'] += 1
                            self.realtime_stats['last_update_time'] = datetime.now()
                            
                            if latency_ms > self.realtime_stats['max_latency_ms']:
                                self.realtime_stats['max_latency_ms'] = latency_ms
                            
                            # 更新移动平均延迟
                            # ✅ 优化 B13: alpha=0.3 (原0.1需要~10次才能反映真实值, 现在~3次即可)
                            alpha = 0.3
                            self.realtime_stats['avg_latency_ms'] = (
                                alpha * latency_ms + 
                                (1 - alpha) * self.realtime_stats['avg_latency_ms']
                            )
                        # else: 无新数据，继续监听（不更新UI）
                    
                except requests.exceptions.Timeout:
                    # 超时是正常的，继续监听
                    pass
                except requests.exceptions.ConnectionError:
                    # 连接断开，停止监听
                    if self.realtime_running:
                        self.root.after(0, lambda: self.update_status("⚠️ 实时连接断开，回退到定时刷新"))
                        self.realtime_running = False
                    break
                except Exception as e:
                    if self.realtime_running:
                        print(f"⚠️ 实时监听异常: {e}")
                        # ✅ 优化 B8: 指数退避: 1s → 2s → 4s → 8s (最大8s)
                        self._retry_count = getattr(self, '_retry_count', 0) + 1
                        backoff = min(2 ** self._retry_count, 8)
                        time.sleep(backoff)
            
            self.realtime_running = False
        
        # 启动监听线程
        listener_thread = threading.Thread(target=listener_loop, daemon=True, name='RealtimeListener')
        listener_thread.start()
    
    def handle_realtime_update(self, data):
        """
        处理实时更新的数据
        
        参数:
            data: 后端返回的新数据 {
                'log': {...},
                'progress': {...},
                'new_lines_count': N,
                'timestamp': '...'
            }
        """
        try:
            # 更新已知状态
            total_lines = int(data.get('total_lines', 0))
            if total_lines > self.known_lines:
                self.known_lines = total_lines
            
            # 处理日志更新
            log_data = data.get('log')
            if log_data and log_data.get('content'):
                self.update_log(log_data['content'], log_data.get('log_file', ''))
            
            # 处理进度更新
            progress_data = data.get('progress')
            if progress_data and progress_data.get('is_new'):
                current_step = progress_data.get('current_step', 0)
                if current_step > self.known_step:
                    self.known_step = current_step
                    
                    # 更新指标面板
                    metrics = {}
                    if progress_data.get('loss') is not None:
                        metrics['loss'] = progress_data['loss']
                    if progress_data.get('text_loss') is not None:
                        metrics['text_loss'] = progress_data['text_loss']
                    if progress_data.get('audio_loss') is not None:
                        metrics['audio_loss'] = progress_data['audio_loss']
                    if progress_data.get('lr') is not None:
                        metrics['lr'] = float(progress_data['lr'])
                    
                    if metrics:
                        self.update_metrics(metrics)
                    
                    # ✅ 优化 B3: 本地增量追加到 chart_data (无需额外HTTP请求)
                    if progress_data and progress_data.get('loss') is not None:
                        now = datetime.now().strftime('%H:%M:%S')
                        self.chart_data['time'].append(now)
                        self.chart_data['loss'].append(float(progress_data.get('loss', 0)))
                        self.chart_data['text_loss'].append(float(progress_data.get('text_loss', 0)))
                        self.chart_data['audio_loss'].append(float(progress_data.get('audio_loss', 0)))
                        self.chart_data['lr'].append(metrics.get('lr', 0))
                        
                        # 限制本地数据长度 (防止内存无限增长)
                        MAX_LOCAL_CHART = 200
                        for key in self.chart_data:
                            if len(self.chart_data[key]) > MAX_LOCAL_CHART:
                                self.chart_data[key] = self.chart_data[key][-MAX_LOCAL_CHART:]
                    
                    # ✅ 优化: 每5次更新重绘图表 (从10降为5, 且使用本地数据)
                    if self.realtime_stats['total_updates'] % 5 == 0:
                        self._draw_chart()
            
            # 更新状态栏（显示实时统计）
            stats = self.realtime_stats
            status_text = (f"📡 实时 | "
                          f"更新#{stats['total_updates']} | "
                          f"延迟:{stats['avg_latency_ms']:.0f}ms | "
                          f"{data.get('timestamp', '')}")
            self.status_label.config(text=status_text)
            
        except Exception as e:
            print(f"处理实时更新失败: {e}")
    
    def stop_realtime_listener(self):
        """停止实时监听"""
        self.realtime_enabled = False
        self.realtime_running = False
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ⏹️ 已停止实时监听")
    
    def toggle_realtime_mode(self):
        """切换实时模式开关"""
        self.realtime_enabled = not self.realtime_enabled
        
        if self.realtime_enabled:
            self.start_realtime_listener()
            self.update_status("🚀 已启用实时模式（零延迟推送）")
            # 更新指示器
            if hasattr(self, 'realtime_indicator'):
                self.realtime_indicator.config(text="🟢 实时: ON  (零延迟)", fg='#00ff00')
        else:
            self.stop_realtime_listener()
            self.update_status("⏸️ 已切换到定时刷新模式")
            # 更新指示器
            if hasattr(self, 'realtime_indicator'):
                self.realtime_indicator.config(text="🔴 实时: OFF (定时刷新)", fg='#ff4444')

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
        
        # 加载历史数据
        self.load_chart_from_server()
        
        # 🔧 修复: 立即加载一次日志 (解决启动时日志空白问题)
        self.refresh_log()
        
        # 分批更新数据
        self.root.after(500, self.check_gpu)
        self.root.after(1000, self.check_processes)
        self.root.after(1500, self.update_server_status)
        self.root.after(2000, self.check_checkpoints)
        self.root.after(2500, self.parse_training_progress)
        self.root.after(3000, self.update_model_config_display)  # 新增：加载模型配置信息
        
        # 启动实时监听（零延迟模式）
        if self.realtime_enabled:
            self.root.after(3000, self.start_realtime_listener)
    
    def connection_failed(self, error):
        self.is_connected = False
        self.server_status_label.config(text="● 未连接", fg='#e74c3c')
        self.connection_indicator.config(fg='#e74c3c')
        self.update_status(f"连接失败: {error}")
    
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
                # 刷新图表以显示最新 GPU 数据
                self.root.after(0, self.load_chart_from_server)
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
            # 获取当前选择的训练类型
            training_type = self.get_current_training_type()
            result = self.api_request('log', params={'lines': 100, 'type': training_type})
            if result.get('success'):
                data = result['data']
                log_content = data.get('content', '')
                log_file = data.get('log_file', '')
                self.root.after(0, lambda: self.update_log(log_content, log_file))
            else:
                self.root.after(0, lambda: self.update_log(f"获取失败: {result.get('error')}", ""))
        threading.Thread(target=fetch, daemon=True).start()

    def get_current_training_type(self):
        """获取当前选择的训练类型ID"""
        # 修复#11: 使用类属性而非局部变量
        selected = self.training_type.get()
        return self.training_map.get(selected, 't2a')
    
    def update_model_config_display(self):
        """
        更新模型配置信息显示（参数量、MoE、CPU Offload、DeepSpeed等）
        
        从后端 /api/model/config 接口获取当前选择训练类型的详细配置
        """
        training_type = self.get_current_training_type()
        
        def fetch():
            result = self.api_request('model/config', params={'type': training_type})
            if result.get('success') and result.get('data'):
                data = result['data']
                self.root.after(0, lambda: self._update_model_config_labels(data))
            else:
                # 如果获取失败，显示默认值
                self.root.after(0, lambda: self._update_model_config_labels(None))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def _update_model_config_labels(self, data):
        """更新配置标签的显示内容"""
        try:
            if not data:
                # 显示默认值
                for label in self.model_config_labels:
                    self.model_config_labels[label].config(text="--", fg='#888888')
                return
            
            # 1. 参数量
            total_params = data.get('total_approx', f"{data.get('total_m', 0)}M")
            self.model_config_labels["参数量:"].config(text=total_params, fg='#ff6b35')
            
            # 2. 架构类型
            model_type = data.get('model_type', '--')
            arch_detail = model_type
            if data.get('architecture', {}).get('use_moe'):
                arch_detail += " + MoE"
            self.model_config_labels["架构:"].config(text=arch_detail, fg='#0078d4')
            
            # 3. MoE 状态
            use_moe = data.get('architecture', {}).get('use_moe', False)
            moe_config = data.get('architecture', {}).get('moe_config', {})
            
            if use_moe and moe_config:
                num_experts = moe_config.get('num_experts', 8)
                num_experts_per_tok = moe_config.get('num_experts_per_tok', 2)
                use_shared = moe_config.get('use_shared_expert', True)
                shared_ratio_raw = moe_config.get('shared_expert_ratio', '0.5')
                
                # 安全转换 shared_expert_ratio（处理字符串或数值）
                try:
                    # 如果是字符串，取第一个有效浮点数
                    if isinstance(shared_ratio_raw, str):
                        import re
                        match = re.search(r'0\.\d+', shared_ratio_raw)
                        shared_ratio = float(match.group()) if match else 0.5
                    else:
                        shared_ratio = float(shared_ratio_raw)
                except (ValueError, TypeError):
                    shared_ratio = 0.5
                
                # 构建 MoE 描述
                moe_parts = [f"{num_experts} Experts"]
                moe_parts.append(f"top-{num_experts_per_tok}")
                
                if use_shared:
                    moe_parts.append(f"Shared({int(shared_ratio*100)}%)")
                
                moe_text = "ON (" + " + ".join(moe_parts) + ")"
                moe_color = '#00ff00'
            else:
                moe_text = "OFF"
                moe_color = '#888888'
            
            self.model_config_labels["MoE:"].config(text=moe_text, fg=moe_color)
            
            # 4. CPU Offloading 状态
            cpu_offload = data.get('optimization', {}).get('cpu_offload', False)
            offload_text = "ON" if cpu_offload else "OFF"
            offload_color = '#00ff00' if cpu_offload else '#888888'
            self.model_config_labels["CPU Offload:"].config(text=offload_text, fg=offload_color)
            
            # 5. DeepSpeed ZeRO-Offload 状态
            use_deepspeed = data.get('optimization', {}).get('use_deepspeed', False)
            ds_text = "ON (ZeRO-2)" if use_deepspeed else "OFF"
            ds_color = '#00ff00' if use_deepspeed else '#888888'
            self.model_config_labels["DeepSpeed:"].config(text=ds_text, fg=ds_color)

            # 6. PLUS 版本特殊配置
            training_type = self.get_current_training_type()
            if 'plus' in training_type.lower() or 'moe_plus' in training_type.lower():
                # 显示PLUS版本特有信息
                plus_features = []
                use_sifu_cache = data.get('inference', {}).get('use_sifu_cache_inference', True)
                warmup_steps = data.get('training_config', {}).get('warmup_steps', 2000)
                epochs = data.get('training_config', {}).get('epochs', 3)
                lr = data.get('training_config', {}).get('learning_rate', '3e-4')

                if use_sifu_cache:
                    plus_features.append("SiFu Cache✨")
                if int(warmup_steps) > 0:
                    plus_features.append(f"Warmup{warmup_steps}")
                plus_features.append(f"{epochs}Ep")
                plus_features.append(f"LR{lr}")

                plus_text = "🚀 " + " | ".join(plus_features)
                plus_color = '#ff9500'  # 橙色突出显示

                # 更新架构标签以包含PLUS标识
                current_arch = self.model_config_labels["架构:"].cget("text")
                if "PLUS" not in current_arch:
                    self.model_config_labels["架构:"].config(
                        text=f"{current_arch} [PLUS]",
                        fg='#ff9500'
                    )
            else:
                # 非PLUS版本，移除PLUS标识
                current_arch = self.model_config_labels["架构:"].cget("text")
                if " [PLUS]" in current_arch:
                    self.model_config_labels["架构:"].config(
                        text=current_arch.replace(" [PLUS]", ""),
                        fg='#0078d4'
                    )

            # 7. 有效 Batch Size
            effective_batch = data.get('training_config', {}).get('effective_batch_size', '--')
            batch_info = str(effective_batch)
            if isinstance(effective_batch, int) and effective_batch > 1:
                batch_info = f"{effective_batch} ({data.get('training_config', {}).get('batch_size', '?')}×{data.get('training_config', {}).get('accumulation_steps', '?')})"
            self.model_config_labels["有效Batch:"].config(text=batch_info, fg='#9b59b6')
            
        except Exception as e:
            print(f"Update model config error: {e}")

    def update_log(self, log_text, log_file=""):
        current = self.log_text.get('1.0', tk.END)
        if current != log_text:
            self.log_text.delete('1.0', tk.END)
            self.log_text.insert(tk.END, log_text)
            self.log_text.see(tk.END)
        self.log_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
        if log_file:
            self.status_label.config(text=f"{datetime.now().strftime('%H:%M:%S')} - 日志文件: {log_file}")
    
    def auto_refresh_log(self):
        """
        定时刷新日志 (非实时模式的备选方案)
        
        注意: 
        - 实时模式下由长轮询驱动更新,此函数仅作为后备
        - 非实时模式下由 root.after 调度周期性执行
        """
        # 检查是否应该继续调度下一次
        should_continue = True
        
        if hasattr(self, 'realtime_running') and self.realtime_running:
            # 实时模式: 降低刷新频率 (每5秒一次, 作为长轮询的后备)
            # 但不完全停止,防止长轮询失败时日志卡死
            if not hasattr(self, '_last_realtime_fallback') or \
               time.time() - getattr(self, '_last_realtime_fallback', 0) > 5:
                self._last_realtime_fallback = time.time()
                should_continue = True  # 允许偶尔刷新
            else:
                should_continue = False  # 太频繁,跳过
        
        if should_continue and hasattr(self, 'auto_refresh_var') and self.auto_refresh_var.get() and self.is_connected:
            # 只调用一次 refresh_log，它内部已经包含了解析逻辑
            self.refresh_log()
        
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
            # 获取当前选择的训练类型
            training_type = self.get_current_training_type()
            result = self.api_request('progress', params={'type': training_type})
            if result.get('success') and result.get('data'):
                data = result['data']
                self.root.after(0, lambda: self.update_metrics(data))
                # 定期刷新图表以同步后端数据
                self.root.after(0, self.load_chart_from_server)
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
        # 修复#11: 使用类属性而非局部变量
        training_type = self.training_map[self.training_type.get()]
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
            # 修复#6: 检查返回值并显示结果
            result = self.api_post('training/stop')
            if result.get('success'):
                self.root.after(0, lambda: messagebox.showinfo("成功", "训练已停止"))
            else:
                self.root.after(0, lambda: messagebox.showerror("失败", result.get('error', '停止训练失败')))
        threading.Thread(target=stop, daemon=True).start()
    
    def restart_training(self):
        if not messagebox.askyesno("确认重启", "确定要重启训练吗？"):
            return
        # 修复#14: 使用回调确保 stop 完成后再 start，避免竞态
        def on_stop_complete():
            self.root.after(2000, self.start_training)
        
        def stop_and_restart():
            result = self.api_post('training/stop')
            if result.get('success'):
                self.root.after(0, on_stop_complete)
            else:
                self.root.after(0, lambda: messagebox.showerror("失败", f"停止训练失败: {result.get('error')}"))
        threading.Thread(target=stop_and_restart, daemon=True).start()
    
    def export_log(self):
        def export():
            # 修复#4: 添加 type 参数
            training_type = self.get_current_training_type()
            result = self.api_request('log', params={'lines': 10000, 'type': training_type})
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
    app = MiniMindMonitorAppV5(root)
    root.mainloop()

if __name__ == "__main__":
    main()
