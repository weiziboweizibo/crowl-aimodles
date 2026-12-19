import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import subprocess
import threading
import os
import json
from datetime import datetime
import time

class MiniMindMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MiniMind-O 服务器训练监控面板")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 700)
        self.root.configure(bg='#1e1e1e')
        
        self.server_ip = "REDACTED_REMOTE_HOST"
        self.server_user = "REDACTED_USER"
        self.project_dir = "DATA_ROOT/minimind-o/minimind-o-master"
        self.is_connected = False
        self.auto_refresh_running = False
        
        # 刷新间隔配置 (秒)
        self.refresh_intervals = {
            'log': 3,        # 日志刷新间隔
            'gpu': 10,       # GPU刷新间隔
            'progress': 5,   # 进度刷新间隔
            'status': 15     # 服务器状态刷新间隔
        }
        
        self.load_config()
        self.create_widgets()
        
        # 启动时自动测试连接
        self.root.after(500, self.auto_test_connection)
        
    def load_config(self):
        config_file = "monitor_config.json"
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    self.server_ip = config.get('server_ip', 'REDACTED_REMOTE_HOST')
                    self.server_user = config.get('server_user', 'REDACTED_USER')
                    self.project_dir = config.get('project_dir', 'DATA_ROOT/minimind-o/minimind-o-master')
            except:
                pass
            
    def save_config(self):
        config_file = "monitor_config.json"
        config = {
            'server_ip': self.server_ip,
            'server_user': self.server_user,
            'project_dir': self.project_dir
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
    
    def run_ssh_command(self, command, timeout=8):
        """优化：减少超时时间，提高响应速度"""
        try:
            ssh_cmd = f'ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=no {self.server_user}@{self.server_ip} "{command}"'
            result = subprocess.run(
                ssh_cmd, 
                shell=True, 
                capture_output=True, 
                text=True, 
                timeout=timeout,
                encoding='utf-8',
                errors='ignore'
            )
            return result.stdout.strip(), result.stderr.strip(), result.returncode
        except subprocess.TimeoutExpired:
            return "", "命令执行超时", -1
        except Exception as e:
            return "", str(e), -1
    
    def create_widgets(self):
        # ===== 顶部标题栏 =====
        title_frame = tk.Frame(self.root, bg='#2d2d2d', height=50)
        title_frame.pack(fill='x')
        title_frame.pack_propagate(False)
        
        tk.Label(title_frame, text="🤖 MiniMind-O 服务器训练监控面板",
                font=('微软雅黑', 16, 'bold'), bg='#2d2d2d', fg='#ffffff').pack(side='left', padx=20, pady=10)
        
        # 连接状态指示灯
        self.connection_indicator = tk.Label(title_frame, text="●", font=('Arial', 16, 'bold'), 
                                            bg='#2d2d2d', fg='#e74c3c')
        self.connection_indicator.pack(side='right', padx=20)
        
        tk.Label(title_frame, text="未连接", font=('微软雅黑', 9), 
                bg='#2d2d2d', fg='#cccccc').pack(side='right', padx=5)
        
        # ===== 主内容区域 - 使用 PanedWindow 实现可调整大小 =====
        paned = ttk.PanedWindow(self.root, orient='horizontal')
        paned.pack(fill='both', expand=True, padx=5, pady=5)
        
        # 左侧面板
        left_frame = tk.Frame(paned, bg='#252526', width=380)
        paned.add(left_frame, weight=1)
        
        # 右侧面板
        right_frame = tk.Frame(paned, bg='#1e1e1e')
        paned.add(right_frame, weight=3)
        
        self.create_left_panel(left_frame)
        self.create_right_panel(right_frame)
        
        # ===== 底部状态栏 =====
        status_frame = tk.Frame(self.root, bg='#007acc', height=25)
        status_frame.pack(fill='x', side='bottom')
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(status_frame, text="就绪", font=('微软雅黑', 9), 
                                    bg='#007acc', fg='white', anchor='w')
        self.status_label.pack(fill='x', padx=10)
        
    def create_left_panel(self, parent):
        # 使用 Canvas + Scrollbar 实现可滚动面板
        canvas = tk.Canvas(parent, bg='#252526', highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
        
        scrollable_frame = tk.Frame(canvas, bg='#252526')
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # 绑定鼠标滚轮
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # 添加各个控制面板
        self.create_server_config(scrollable_frame)
        self.create_server_status(scrollable_frame)
        self.create_training_controls(scrollable_frame)
        self.create_quick_actions(scrollable_frame)
        self.create_refresh_settings(scrollable_frame)
        
    def create_server_config(self, parent):
        frame = tk.LabelFrame(parent, text="⚙️ 服务器配置", font=('微软雅黑', 9, 'bold'), 
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        # IP 和用户名输入
        input_frame = tk.Frame(frame, bg='#2d2d30')
        input_frame.pack(fill='x', pady=3)
        
        tk.Label(input_frame, text="IP:", bg='#2d2d30', fg='#cccccc', font=('微软雅黑', 8), width=6, anchor='w').pack(side='left')
        self.ip_entry = tk.Entry(input_frame, font=('Consolas', 9), bg='#3c3c3c', fg='#ffffff', 
                                insertbackground='white', width=18)
        self.ip_entry.insert(0, self.server_ip)
        self.ip_entry.pack(side='left', padx=3)
        
        tk.Label(input_frame, text="用户:", bg='#2d2d30', fg='#cccccc', font=('微软雅黑', 8), width=6, anchor='w').pack(side='left', padx=(10, 0))
        self.user_entry = tk.Entry(input_frame, font=('Consolas', 9), bg='#3c3c3c', fg='#ffffff',
                                  insertbackground='white', width=12)
        self.user_entry.insert(0, self.server_user)
        self.user_entry.pack(side='left', padx=3)
        
        # 按钮
        btn_frame = tk.Frame(frame, bg='#2d2d30')
        btn_frame.pack(fill='x', pady=5)
        
        tk.Button(btn_frame, text="🔗 测试连接", bg='#0078d4', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.test_connection, width=14, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        tk.Button(btn_frame, text="💾 保存配置", bg='#107c10', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.save_settings, width=14, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
    
    def create_server_status(self, parent):
        frame = tk.LabelFrame(parent, text="🖥️ 服务器状态", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        # 连接状态
        self.server_status_label = tk.Label(frame, text="● 未连接", font=('微软雅黑', 10, 'bold'), 
                                           bg='#2d2d30', fg='#e74c3c')
        self.server_status_label.pack(pady=3)
        
        # 系统信息网格布局
        info_grid = tk.Frame(frame, bg='#2d2d30')
        info_grid.pack(fill='x', pady=3)
        
        self.server_info_labels = {}
        infos = [
            ("CPU:", "--"),
            ("内存:", "--"),
            ("磁盘:", "--"),
            ("运行时间:", "--")
        ]
        
        for i, (label, value) in enumerate(infos):
            row = i // 2
            col = i % 2
            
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
        
        # 训练类型
        tk.Label(frame, text="训练类型:", bg='#2d2d30', fg='#cccccc', font=('微软雅黑', 8)).pack(anchor='w')
        self.training_type = ttk.Combobox(frame, values=[
            "T2A Mini (文本→语音)",
            "A2A Mini Audio Proj",
            "A2A Mini 全参数"
        ], font=('微软雅黑', 8), width=28, state='readonly')
        self.training_type.current(0)
        self.training_type.pack(fill='x', pady=5)
        
        # 控制按钮 - 均匀分布
        btn_frame = tk.Frame(frame, bg='#2d2d30')
        btn_frame.pack(fill='x', pady=5)
        
        tk.Button(btn_frame, text="▶ 开始", bg='#107c10', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.start_training, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        tk.Button(btn_frame, text="⏹ 停止", bg='#d13438', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.stop_training, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        tk.Button(btn_frame, text="🔄 重启", bg='#ff8c00', fg='white', font=('微软雅黑', 8, 'bold'),
                 command=self.restart_training, cursor='hand2').pack(side='left', padx=2, fill='x', expand=True)
        
        # 训练状态
        self.training_status = tk.Label(frame, text="训练状态: 未运行", font=('微软雅黑', 8), 
                                       bg='#2d2d30', fg='#888888')
        self.training_status.pack(pady=3, anchor='w')
    
    def create_quick_actions(self, parent):
        frame = tk.LabelFrame(parent, text="⚡ 快捷操作", font=('微软雅黑', 9, 'bold'),
                             bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        frame.pack(fill='x', padx=8, pady=5)
        
        actions = [
            (" 查看 GPU", self.check_gpu, '#0078d4'),
            (" 查看进程", self.check_processes, '#886ce4'),
            ("💾 查看 Checkpoints", self.check_checkpoints, '#00b294'),
            ("🗑️ 清理缓存", self.clean_cache, '#ff8c00'),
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
        
        # 刷新间隔设置
        settings = [
            ("日志刷新:", 'log', 3),
            ("GPU刷新:", 'gpu', 10),
            ("进度刷新:", 'progress', 5),
        ]
        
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
        # 创建 Notebook 标签页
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
        
        # 文件管理页
        self.files_frame = tk.Frame(self.notebook, bg='#1e1e1e')
        self.notebook.add(self.files_frame, text='📁 文件管理')
        self.create_file_manager(self.files_frame)
    
    def create_gpu_status(self, parent):
        # GPU 信息文本
        self.gpu_info_text = scrolledtext.ScrolledText(
            parent, font=('Consolas', 10), bg='#1e1e1e', fg='#d4d4d4',
            wrap=tk.WORD, height=20, borderwidth=0, highlightthickness=0,
            insertbackground='white'
        )
        self.gpu_info_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 刷新按钮和时间显示
        ctrl_frame = tk.Frame(parent, bg='#1e1e1e')
        ctrl_frame.pack(fill='x', padx=10, pady=5)
        
        tk.Button(ctrl_frame, text="🔄 刷新 GPU", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.check_gpu, width=15, cursor='hand2').pack(side='left')
        
        self.gpu_last_update = tk.Label(ctrl_frame, text="上次更新: --", font=('微软雅黑', 8),
                                       bg='#1e1e1e', fg='#888888')
        self.gpu_last_update.pack(side='right')
    
    def create_training_log(self, parent):
        # 训练日志文本框
        self.log_text = scrolledtext.ScrolledText(
            parent, font=('Consolas', 9), bg='#1e1e1e', fg='#d4d4d4',
            wrap=tk.WORD, height=30, borderwidth=0, highlightthickness=0,
            insertbackground='white'
        )
        self.log_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 控制按钮
        ctrl_frame = tk.Frame(parent, bg='#1e1e1e')
        ctrl_frame.pack(fill='x', padx=10, pady=5)
        
        self.auto_refresh_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl_frame, text="自动刷新", variable=self.auto_refresh_var, 
                      bg='#1e1e1e', fg='#cccccc', font=('微软雅黑', 8),
                      selectcolor='#3c3c3c').pack(side='left')
        
        tk.Button(ctrl_frame, text=" 刷新", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.refresh_log, width=12, cursor='hand2').pack(side='right', padx=3)
        tk.Button(ctrl_frame, text="清空", bg='#d13438', fg='white', font=('微软雅黑', 8),
                 command=lambda: self.log_text.delete('1.0', tk.END), width=12, cursor='hand2').pack(side='right', padx=3)
        
        self.log_last_update = tk.Label(ctrl_frame, text="上次更新: --", font=('微软雅黑', 8),
                                       bg='#1e1e1e', fg='#888888')
        self.log_last_update.pack(side='right', padx=10)
        
        # 启动自动刷新
        self.auto_refresh_log()
    
    def create_training_progress(self, parent):
        # 使用网格布局显示指标
        metrics_frame = tk.LabelFrame(parent, text="📊 训练指标", font=('微软雅黑', 9, 'bold'),
                                     bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        metrics_frame.pack(fill='x', padx=10, pady=10)
        
        # 2列网格布局
        self.metric_labels = {}
        metrics = [
            ("当前 Epoch:", "--"),
            ("当前 Step:", "--"),
            ("总 Steps:", "--"),
            ("进度:", "--"),
            ("当前 Loss:", "--"),
            ("Text Loss:", "--"),
            ("Audio Loss:", "--"),
            ("学习率:", "--"),
            ("预计剩余:", "--"),
            ("已用时间:", "--"),
        ]
        
        for i, (label, value) in enumerate(metrics):
            row = i // 2
            col = i % 2
            
            lbl_frame = tk.Frame(metrics_frame, bg='#2d2d30')
            lbl_frame.grid(row=row, column=col, sticky='w', padx=10, pady=3)
            
            tk.Label(lbl_frame, text=label, bg='#2d2d30', fg='#999999', font=('微软雅黑', 8), width=10, anchor='w').pack(side='left')
            val_label = tk.Label(lbl_frame, text=value, bg='#2d2d30', fg='#00ff00', font=('Consolas', 9, 'bold'))
            val_label.pack(side='left')
            self.metric_labels[label] = val_label
        
        # 进度条
        progress_frame = tk.LabelFrame(parent, text="📈 训练进度", font=('微软雅黑', 9, 'bold'),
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
    
    def create_file_manager(self, parent):
        # 文件列表
        file_frame = tk.LabelFrame(parent, text="📁 模型文件和 Checkpoints", font=('微软雅黑', 9, 'bold'),
                                  bg='#2d2d30', fg='#ffffff', padx=10, pady=8)
        file_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 目录选择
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
        
        # 文件列表
        columns = ('文件名', '大小', '修改时间')
        self.file_tree = ttk.Treeview(file_frame, columns=columns, show='headings', height=12)
        
        for col in columns:
            self.file_tree.heading(col, text=col)
            self.file_tree.column(col, width=150, anchor='center')
        
        self.file_tree.pack(fill='both', expand=True, pady=5)
        
        # 下载/删除按钮
        dl_frame = tk.Frame(file_frame, bg='#2d2d30')
        dl_frame.pack(fill='x', pady=5)
        
        tk.Button(dl_frame, text="📥 下载", bg='#0078d4', fg='white', font=('微软雅黑', 8),
                 command=self.download_selected_file, width=15, cursor='hand2').pack(side='left', padx=5)
        tk.Button(dl_frame, text="🗑️ 删除", bg='#d13438', fg='white', font=('微软雅黑', 8),
                 command=self.delete_selected_file, width=15, cursor='hand2').pack(side='left', padx=5)
    
    def auto_test_connection(self):
        """自动测试连接"""
        self.test_connection(silent=True)
    
    def test_connection(self, silent=False):
        self.update_status("正在测试连接...")
        self.server_ip = self.ip_entry.get()
        self.server_user = self.user_entry.get()
        
        def test():
            stdout, stderr, code = self.run_ssh_command("echo 'OK'")
            if code == 0 and 'OK' in stdout:
                self.root.after(0, lambda: self.connection_success(silent))
            else:
                if not silent:
                    self.root.after(0, lambda: self.connection_failed(stderr))
                else:
                    self.root.after(0, lambda: self.update_status("连接失败"))
        
        threading.Thread(target=test, daemon=True).start()
    
    def connection_success(self, silent=False):
        self.is_connected = True
        self.server_status_label.config(text="● 已连接", fg='#00ff00')
        self.connection_indicator.config(fg='#00ff00')
        self.update_status(f"已连接到 {self.server_user}@{self.server_ip}")
        
        if not silent:
            messagebox.showinfo("连接成功", f"成功连接到服务器 {self.server_ip}")
        
        # 连接成功后自动获取信息
        self.update_all()
    
    def connection_failed(self, error):
        self.is_connected = False
        self.server_status_label.config(text="● 未连接", fg='#e74c3c')
        self.connection_indicator.config(fg='#e74c3c')
        self.update_status("连接失败")
        messagebox.showerror("连接失败", f"无法连接到服务器\n\n错误信息:\n{error}")
    
    def save_settings(self):
        self.server_ip = self.ip_entry.get()
        self.server_user = self.user_entry.get()
        self.save_config()
        self.update_status("配置已保存")
        messagebox.showinfo("保存成功", "配置已保存")
    
    def check_gpu(self):
        self.update_status("正在获取 GPU 信息...")
        
        def fetch():
            cmd = "nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,power.limit --format=csv,noheader"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0:
                info = f"GPU 状态信息\n{'='*50}\n\n"
                info += f"查询时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                info += f"{stdout}\n"
                self.root.after(0, lambda: self.update_gpu_info(info))
            else:
                self.root.after(0, lambda: self.update_gpu_info(f"获取 GPU 信息失败:\n{stderr}"))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_gpu_info(self, info):
        self.gpu_info_text.delete('1.0', tk.END)
        self.gpu_info_text.insert(tk.END, info)
        self.gpu_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
        self.update_status("GPU 信息已更新")
    
    def refresh_log(self):
        def fetch():
            cmd = "tail -100 DATA_ROOT/minimind-o/training_t2a.log 2>/dev/null || echo '日志文件不存在'"
            stdout, stderr, code = self.run_ssh_command(cmd)
            self.root.after(0, lambda: self.update_log(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_log(self, log_text):
        # 只更新变化的部分，提高性能
        current_text = self.log_text.get('1.0', tk.END)
        if current_text != log_text:
            self.log_text.delete('1.0', tk.END)
            self.log_text.insert(tk.END, log_text)
            self.log_text.see(tk.END)
        self.log_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
    
    def auto_refresh_log(self):
        if hasattr(self, 'auto_refresh_var') and self.auto_refresh_var.get() and self.is_connected:
            self.refresh_log()
            self.parse_training_progress()
        
        # 获取刷新间隔
        try:
            interval = self.refresh_intervals['log'].get() * 1000 if hasattr(self.refresh_intervals['log'], 'get') else 3000
        except:
            interval = 3000
        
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
            cmd = "tail -50 DATA_ROOT/minimind-o/training_t2a.log 2>/dev/null | grep 'Epoch:' | tail -1"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0 and 'Epoch:' in stdout:
                self.root.after(0, lambda: self.update_metrics(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_metrics(self, log_line):
        try:
            parts = log_line.split(',')
            
            epoch_part = parts[0]
            epoch = epoch_part.split('[')[1].split(']')[0]
            step_info = epoch_part.split('(')[1].split(')')[0]
            current_step = step_info.split('/')[0]
            total_steps = step_info.split('/')[1]
            
            progress = float(current_step) / float(total_steps) * 100
            
            # 更新指标
            self.metric_labels["当前 Epoch:"].config(text=epoch)
            self.metric_labels["当前 Step:"].config(text=current_step)
            self.metric_labels["总 Steps:"].config(text=total_steps)
            self.metric_labels["进度:"].config(text=f"{progress:.2f}%")
            
            for part in parts[1:]:
                part = part.strip()
                if 'loss:' in part:
                    loss = part.split(':')[1].strip()
                    self.metric_labels["当前 Loss:"].config(text=loss)
                elif 'text:' in part:
                    text_loss = part.split(':')[1].strip()
                    self.metric_labels["Text Loss:"].config(text=text_loss)
                elif 'audio:' in part:
                    audio_loss = part.split(':')[1].strip()
                    self.metric_labels["Audio Loss:"].config(text=audio_loss)
                elif 'lr:' in part:
                    lr = part.split(':')[1].strip()
                    self.metric_labels["学习率:"].config(text=lr)
                elif 'epoch_time:' in part:
                    eta = part.split(':')[1].strip().replace('min', ' 分钟')
                    self.metric_labels["预计剩余:"].config(text=eta)
            
            # 更新进度条
            self.progress_bar['value'] = progress
            self.progress_label.config(text=f"{progress:.2f}%")
            self.progress_last_update.config(text=f"上次更新: {datetime.now().strftime('%H:%M:%S')}")
            
        except Exception as e:
            pass
    
    def check_processes(self):
        def fetch():
            cmd = "ps aux | grep -E 'torchrun|train_sft' | grep -v grep"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0 and stdout:
                self.root.after(0, lambda: self.update_training_status_running())
            else:
                self.root.after(0, lambda: self.update_training_status_idle())
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_training_status_running(self):
        self.training_status.config(text="训练状态: ✅ 运行中", fg='#00ff00')
    
    def update_training_status_idle(self):
        self.training_status.config(text="训练状态: 未运行", fg='#888888')
    
    def check_checkpoints(self):
        def fetch():
            cmd = f"ls -lh {self.project_dir}/out/*.pth 2>/dev/null || echo '暂无 checkpoint 文件'"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0:
                self.root.after(0, lambda: self.update_checkpoint_info(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_checkpoint_info(self, info):
        self.file_tree.delete(*self.file_tree.get_children())
        
        if '暂无' in info:
            return
        
        for line in info.strip().split('\n'):
            if line and '.pth' in line:
                parts = line.split()
                if len(parts) >= 9:
                    size = parts[4]
                    date = parts[5]
                    time = parts[6]
                    filename = parts[8]
                    self.file_tree.insert('', 'end', values=(filename, size, f"{date} {time}"))
    
    def update_server_status(self):
        """更新服务器系统状态"""
        def fetch():
            cmd = "top -bn1 | grep 'Cpu(s)' | awk '{print $2}' && free -h | grep Mem | awk '{print $3\"/\"$2}' && df -h / | tail -1 | awk '{print $5}' && uptime -p"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0 and stdout:
                lines = stdout.strip().split('\n')
                self.root.after(0, lambda: self.update_server_info(lines))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_server_info(self, lines):
        try:
            if len(lines) >= 1:
                self.server_info_labels["CPU:"].config(text=f"{lines[0]}%")
            if len(lines) >= 2:
                self.server_info_labels["内存:"].config(text=lines[1])
            if len(lines) >= 3:
                self.server_info_labels["磁盘:"].config(text=lines[2])
            if len(lines) >= 4:
                self.server_info_labels["运行时间:"].config(text=lines[3])
        except:
            pass
    
    def start_training(self):
        if not messagebox.askyesno("确认开始训练", "确定要在服务器上开始训练吗？\n\n这可能需要几个小时。"):
            return
        
        training_map = {
            "T2A Mini (文本→语音)": "t2a",
            "A2A Mini Audio Proj": "a2a_proj",
            "A2A Mini 全参数": "a2a_full"
        }
        
        training_type = training_map[self.training_type.get()]
        
        def train():
            if training_type == "t2a":
                cmd = f"cd {self.project_dir}/trainer && nohup bash start_training.sh > DATA_ROOT/minimind-o/training_t2a.log 2>&1 &"
            else:
                cmd = f"echo 'Training type {training_type} not implemented yet'"
            
            stdout, stderr, code = self.run_ssh_command(cmd)
            if code == 0:
                self.root.after(0, lambda: messagebox.showinfo("训练已启动", "训练已在服务器后台启动！"))
                self.update_status("训练已启动")
            else:
                self.root.after(0, lambda: messagebox.showerror("启动失败", f"训练启动失败:\n{stderr}"))
        
        threading.Thread(target=train, daemon=True).start()
        self.update_status("正在启动训练...")
    
    def stop_training(self):
        if not messagebox.askyesno("确认停止训练", "确定要停止当前训练吗？\n\n这可能会中断训练进程。"):
            return
        
        def stop():
            cmd = "pkill -f 'train_sft_omni' || true"
            stdout, stderr, code = self.run_ssh_command(cmd)
            if code == 0:
                self.root.after(0, lambda: messagebox.showinfo("训练已停止", "训练进程已被停止。"))
                self.update_status("训练已停止")
        
        threading.Thread(target=stop, daemon=True).start()
        self.update_status("正在停止训练...")
    
    def restart_training(self):
        if not messagebox.askyesno("确认重启训练", "确定要重启训练吗？\n\n这将停止当前训练并重新开始。"):
            return
        
        self.stop_training()
        self.root.after(3000, self.start_training)
    
    def clean_cache(self):
        if not messagebox.askyesno("确认清理缓存", "确定要清理服务器上的缓存吗？\n\n这将删除 pip 和 conda 缓存。"):
            return
        
        def clean():
            cmd = "pip cache purge 2>/dev/null; conda clean --all -y 2>/dev/null; echo '清理完成'"
            stdout, stderr, code = self.run_ssh_command(cmd, timeout=30)
            if code == 0:
                self.root.after(0, lambda: messagebox.showinfo("清理完成", "缓存已清理！"))
        
        threading.Thread(target=clean, daemon=True).start()
        self.update_status("正在清理缓存...")
    
    def export_log(self):
        def export():
            cmd = "cat DATA_ROOT/minimind-o/training_t2a.log 2>/dev/null || echo '日志不存在'"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0:
                filename = f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                filepath = os.path.join(os.getcwd(), filename)
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(stdout)
                self.root.after(0, lambda: messagebox.showinfo("导出成功", f"日志已导出到:\n{filepath}"))
        
        threading.Thread(target=export, daemon=True).start()
    
    def browse_files(self):
        def fetch():
            dir_path = self.file_path_var.get()
            cmd = f"ls -lh {dir_path} 2>/dev/null || echo '目录不存在'"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0:
                self.root.after(0, lambda: self.update_file_list(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_file_list(self, info):
        self.file_tree.delete(*self.file_tree.get_children())
        
        if '不存在' in info:
            return
        
        for line in info.strip().split('\n')[1:]:
            if line and line.strip():
                parts = line.split()
                if len(parts) >= 9:
                    size = parts[4]
                    date = parts[5]
                    time = parts[6]
                    filename = parts[8]
                    self.file_tree.insert('', 'end', values=(filename, size, f"{date} {time}"))
    
    def download_selected_file(self):
        selected = self.file_tree.selection()
        if not selected:
            messagebox.showwarning("警告", "请先选择要下载的文件")
            return
        
        item = self.file_tree.item(selected[0])
        filename = item['values'][0]
        dir_path = self.file_path_var.get()
        
        def download():
            download_path = os.path.join(os.getcwd(), filename)
            cmd = f"scp {self.server_user}@{self.server_ip}:{dir_path}/{filename} {download_path}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
            
            if result.returncode == 0:
                self.root.after(0, lambda: messagebox.showinfo("下载成功", f"文件已下载到:\n{download_path}"))
            else:
                self.root.after(0, lambda: messagebox.showerror("下载失败", result.stderr))
        
        threading.Thread(target=download, daemon=True).start()
        messagebox.showinfo("提示", "文件正在下载，请稍候...")
    
    def delete_selected_file(self):
        selected = self.file_tree.selection()
        if not selected:
            messagebox.showwarning("警告", "请先选择要删除的文件")
            return
        
        item = self.file_tree.item(selected[0])
        filename = item['values'][0]
        dir_path = self.file_path_var.get()
        
        if not messagebox.askyesno("确认删除", f"确定要删除文件 {filename} 吗？\n\n此操作不可恢复！"):
            return
        
        def delete():
            cmd = f"rm {dir_path}/{filename}"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0:
                self.root.after(0, lambda: messagebox.showinfo("删除成功", f"文件 {filename} 已删除"))
                self.browse_files()
            else:
                self.root.after(0, lambda: messagebox.showerror("删除失败", stderr))
        
        threading.Thread(target=delete, daemon=True).start()
    
    def update_status(self, message):
        self.status_label.config(text=f"{datetime.now().strftime('%H:%M:%S')} - {message}")


def main():
    root = tk.Tk()
    app = MiniMindMonitorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
