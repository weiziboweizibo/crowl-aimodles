import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import subprocess
import threading
import os
import json
from datetime import datetime

class MiniMindMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MiniMind-O 服务器训练监控面板")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        self.server_ip = "REDACTED_REMOTE_HOST"
        self.server_user = "REDACTED_USER"
        self.is_monitoring = False
        self.training_history = []
        
        # 加载配置
        self.load_config()
        
        # 创建 UI
        self.create_widgets()
        
    def load_config(self):
        config_file = "monitor_config.json"
        if os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
                self.server_ip = config.get('server_ip', 'REDACTED_REMOTE_HOST')
                self.server_user = config.get('server_user', 'REDACTED_USER')
                self.project_dir = config.get('project_dir', 'DATA_ROOT/minimind-o/minimind-o-master')
        else:
            self.project_dir = "DATA_ROOT/minimind-o/minimind-o-master"
            
    def save_config(self):
        config_file = "monitor_config.json"
        config = {
            'server_ip': self.server_ip,
            'server_user': self.server_user,
            'project_dir': self.project_dir
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
    
    def run_ssh_command(self, command, timeout=10):
        try:
            ssh_cmd = f'ssh {self.server_user}@{self.server_ip} "{command}"'
            result = subprocess.run(
                ssh_cmd, 
                shell=True, 
                capture_output=True, 
                text=True, 
                timeout=timeout,
                encoding='utf-8'
            )
            return result.stdout.strip(), result.stderr.strip(), result.returncode
        except subprocess.TimeoutExpired:
            return "", "命令执行超时", -1
        except Exception as e:
            return "", str(e), -1
    
    def create_widgets(self):
        # 顶部标题
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=60)
        title_frame.pack(fill='x', padx=0, pady=0)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame, 
            text="🤖 MiniMind-O 服务器训练监控面板",
            font=('微软雅黑', 18, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=15)
        
        # 主内容区域
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 左侧控制面板
        left_panel = tk.Frame(main_frame, bg='white', width=350)
        left_panel.pack(side='left', fill='y', padx=(0, 5))
        left_panel.pack_propagate(False)
        
        self.create_server_config(left_panel)
        self.create_server_status(left_panel)
        self.create_training_controls(left_panel)
        self.create_quick_actions(left_panel)
        
        # 右侧信息面板
        right_panel = tk.Frame(main_frame, bg='white')
        right_panel.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        # 创建 Notebook 标签页
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # GPU 状态页
        self.gpu_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.gpu_frame, text='🎮 GPU 状态')
        self.create_gpu_status(self.gpu_frame)
        
        # 训练日志页
        self.log_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.log_frame, text='📋 训练日志')
        self.create_training_log(self.log_frame)
        
        # 训练进度页
        self.progress_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.progress_frame, text='📊 训练进度')
        self.create_training_progress(self.progress_frame)
        
        # 文件管理页
        self.files_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.files_frame, text='📁 文件管理')
        self.create_file_manager(self.files_frame)
        
        # 底部状态栏
        status_frame = tk.Frame(self.root, bg='#34495e', height=30)
        status_frame.pack(fill='x', side='bottom')
        
        self.status_label = tk.Label(
            status_frame,
            text="就绪",
            font=('微软雅黑', 9),
            bg='#34495e',
            fg='white',
            anchor='w'
        )
        self.status_label.pack(fill='x', padx=10)
        
    def create_server_config(self, parent):
        frame = tk.LabelFrame(parent, text="⚙️ 服务器配置", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        frame.pack(fill='x', padx=5, pady=5)
        
        # 服务器 IP
        tk.Label(frame, text="服务器 IP:", bg='white', font=('微软雅黑', 9)).grid(row=0, column=0, sticky='w', pady=3)
        self.ip_entry = tk.Entry(frame, font=('微软雅黑', 9), width=20)
        self.ip_entry.insert(0, self.server_ip)
        self.ip_entry.grid(row=0, column=1, pady=3, padx=5)
        
        # 用户名
        tk.Label(frame, text="用户名:", bg='white', font=('微软雅黑', 9)).grid(row=1, column=0, sticky='w', pady=3)
        self.user_entry = tk.Entry(frame, font=('微软雅黑', 9), width=20)
        self.user_entry.insert(0, self.server_user)
        self.user_entry.grid(row=1, column=1, pady=3, padx=5)
        
        # 连接按钮
        btn_frame = tk.Frame(frame, bg='white')
        btn_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        tk.Button(btn_frame, text="测试连接", bg='#3498db', fg='white', font=('微软雅黑', 9), 
                 command=self.test_connection, width=12).pack(side='left', padx=5)
        tk.Button(btn_frame, text="保存配置", bg='#2ecc71', fg='white', font=('微软雅黑', 9), 
                 command=self.save_settings, width=12).pack(side='left', padx=5)
    
    def create_server_status(self, parent):
        frame = tk.LabelFrame(parent, text="🖥️ 服务器状态", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        frame.pack(fill='x', padx=5, pady=5)
        
        self.server_status_label = tk.Label(frame, text="未连接", font=('微软雅黑', 12, 'bold'), bg='white', fg='#e74c3c')
        self.server_status_label.pack(pady=5)
        
        # 系统信息
        info_texts = [
            ("CPU 使用率:", "--"),
            ("内存使用:", "--"),
            ("磁盘使用:", "--"),
            ("运行时间:", "--")
        ]
        
        self.server_info_labels = {}
        for label, value in info_texts:
            row = tk.Frame(frame, bg='white')
            row.pack(fill='x', pady=2)
            tk.Label(row, text=label, bg='white', font=('微软雅黑', 9), width=12, anchor='w').pack(side='left')
            val_label = tk.Label(row, text=value, bg='white', font=('微软雅黑', 9, 'bold'))
            val_label.pack(side='left')
            self.server_info_labels[label] = val_label
    
    def create_training_controls(self, parent):
        frame = tk.LabelFrame(parent, text="🚀 训练控制", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        frame.pack(fill='x', padx=5, pady=5)
        
        # 训练类型选择
        tk.Label(frame, text="训练类型:", bg='white', font=('微软雅黑', 9)).grid(row=0, column=0, sticky='w', pady=5)
        self.training_type = ttk.Combobox(frame, values=[
            "T2A Mini (文本→语音)",
            "A2A Mini Audio Proj",
            "A2A Mini 全参数",
            "自定义训练"
        ], font=('微软雅黑', 9), width=22, state='readonly')
        self.training_type.current(0)
        self.training_type.grid(row=0, column=1, pady=5, padx=5)
        
        # 控制按钮
        btn_frame = tk.Frame(frame, bg='white')
        btn_frame.grid(row=1, column=0, columnspan=2, pady=10)
        
        tk.Button(btn_frame, text="▶️ 开始训练", bg='#2ecc71', fg='white', font=('微软雅黑', 9, 'bold'),
                 command=self.start_training, width=14).pack(side='left', padx=3, pady=3)
        tk.Button(btn_frame, text="⏹️ 停止训练", bg='#e74c3c', fg='white', font=('微软雅黑', 9, 'bold'),
                 command=self.stop_training, width=14).pack(side='left', padx=3, pady=3)
        
        tk.Button(btn_frame, text="🔄 重启训练", bg='#f39c12', fg='white', font=('微软雅黑', 9),
                 command=self.restart_training, width=28).pack(side='left', padx=3, pady=3, fill='x')
        
        # 训练状态
        self.training_status = tk.Label(frame, text="训练状态: 未运行", font=('微软雅黑', 9), bg='white', fg='#7f8c8d')
        self.training_status.grid(row=2, column=0, columnspan=2, sticky='w', pady=5)
    
    def create_quick_actions(self, parent):
        frame = tk.LabelFrame(parent, text="⚡ 快捷操作", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        frame.pack(fill='x', padx=5, pady=5)
        
        actions = [
            ("🔍 查看 GPU", self.check_gpu, '#3498db'),
            ("📊 查看进程", self.check_processes, '#9b59b6'),
            ("💾 查看 Checkpoints", self.check_checkpoints, '#1abc9c'),
            ("🗑️ 清理缓存", self.clean_cache, '#e67e22'),
            ("📈 更新监控", self.update_all, '#2ecc71'),
            ("📝 导出日志", self.export_log, '#34495e'),
        ]
        
        for i, (text, cmd, color) in enumerate(actions):
            row, col = divmod(i, 2)
            tk.Button(frame, text=text, bg=color, fg='white', font=('微软雅黑', 9),
                     command=cmd, width=16).grid(row=row, column=col, padx=3, pady=3, sticky='ew')
    
    def create_gpu_status(self, parent):
        # GPU 信息文本
        self.gpu_info_text = scrolledtext.ScrolledText(
            parent, font=('Consolas', 10), bg='#f8f9fa', fg='#2c3e50',
            wrap=tk.WORD, height=15
        )
        self.gpu_info_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 刷新按钮
        tk.Button(parent, text="🔄 刷新 GPU 状态", bg='#3498db', fg='white', font=('微软雅黑', 9),
                 command=self.check_gpu, width=20).pack(pady=5)
    
    def create_training_log(self, parent):
        # 训练日志文本框
        self.log_text = scrolledtext.ScrolledText(
            parent, font=('Consolas', 10), bg='#2c3e50', fg='#ecf0f1',
            wrap=tk.WORD, height=25
        )
        self.log_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 控制按钮
        ctrl_frame = tk.Frame(parent, bg='white')
        ctrl_frame.pack(fill='x', padx=10, pady=5)
        
        self.auto_refresh_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl_frame, text="自动刷新", variable=self.auto_refresh_var, 
                      bg='white', font=('微软雅黑', 9)).pack(side='left')
        
        tk.Button(ctrl_frame, text="刷新日志", bg='#3498db', fg='white', font=('微软雅黑', 9),
                 command=self.refresh_log, width=12).pack(side='right', padx=5)
        tk.Button(ctrl_frame, text="清空", bg='#e74c3c', fg='white', font=('微软雅黑', 9),
                 command=lambda: self.log_text.delete('1.0', tk.END), width=12).pack(side='right', padx=5)
        
        # 自动刷新
        self.auto_refresh_log()
    
    def create_training_progress(self, parent):
        # 训练指标
        metrics_frame = tk.LabelFrame(parent, text="📊 训练指标", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        metrics_frame.pack(fill='x', padx=10, pady=10)
        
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
        
        self.metric_labels = {}
        for label, value in metrics:
            row = tk.Frame(metrics_frame, bg='white')
            row.pack(fill='x', pady=3)
            tk.Label(row, text=label, bg='white', font=('微软雅黑', 9, 'bold'), width=12, anchor='w').pack(side='left')
            val_label = tk.Label(row, text=value, bg='white', font=('微软雅黑', 10, 'bold'), fg='#2c3e50')
            val_label.pack(side='left')
            self.metric_labels[label] = val_label
        
        # 进度条
        progress_frame = tk.LabelFrame(parent, text="📈 训练进度条", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        progress_frame.pack(fill='x', padx=10, pady=10)
        
        self.progress_bar = ttk.Progressbar(progress_frame, orient='horizontal', length=500, mode='determinate')
        self.progress_bar.pack(fill='x', pady=10)
        
        self.progress_label = tk.Label(progress_frame, text="0%", font=('微软雅黑', 14, 'bold'), bg='white', fg='#3498db')
        self.progress_label.pack(pady=5)
    
    def create_file_manager(self, parent):
        # 文件列表
        file_frame = tk.LabelFrame(parent, text="📁 模型文件和 Checkpoints", font=('微软雅黑', 10, 'bold'), bg='white', padx=10, pady=10)
        file_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # 目录选择
        dir_frame = tk.Frame(file_frame, bg='white')
        dir_frame.pack(fill='x', pady=5)
        
        tk.Label(dir_frame, text="查看目录:", bg='white', font=('微软雅黑', 9)).pack(side='left')
        self.file_path_var = tk.StringVar(value=f"{self.project_dir}/out")
        tk.Entry(dir_frame, textvariable=self.file_path_var, font=('微软雅黑', 9), width=50).pack(side='left', padx=5)
        tk.Button(dir_frame, text="浏览", bg='#3498db', fg='white', font=('微软雅黑', 9),
                 command=self.browse_files, width=10).pack(side='left', padx=5)
        tk.Button(dir_frame, text="刷新", bg='#2ecc71', fg='white', font=('微软雅黑', 9),
                 command=self.browse_files, width=10).pack(side='left', padx=5)
        
        # 文件列表
        columns = ('文件名', '大小', '修改时间')
        self.file_tree = ttk.Treeview(file_frame, columns=columns, show='headings', height=15)
        
        for col in columns:
            self.file_tree.heading(col, text=col)
            self.file_tree.column(col, width=150)
        
        self.file_tree.pack(fill='both', expand=True, pady=5)
        
        # 下载按钮
        dl_frame = tk.Frame(file_frame, bg='white')
        dl_frame.pack(fill='x', pady=5)
        
        tk.Button(dl_frame, text="📥 下载选中文件", bg='#3498db', fg='white', font=('微软雅黑', 9),
                 command=self.download_selected_file, width=15).pack(side='left', padx=5)
        tk.Button(dl_frame, text="🗑️ 删除选中文件", bg='#e74c3c', fg='white', font=('微软雅黑', 9),
                 command=self.delete_selected_file, width=15).pack(side='left', padx=5)
    
    def test_connection(self):
        self.update_status("正在测试连接...")
        self.server_ip = self.ip_entry.get()
        self.server_user = self.user_entry.get()
        
        def test():
            stdout, stderr, code = self.run_ssh_command("echo 'Connection OK'")
            if code == 0 and 'OK' in stdout:
                self.root.after(0, lambda: self.connection_success())
            else:
                self.root.after(0, lambda: self.connection_failed(stderr))
        
        threading.Thread(target=test, daemon=True).start()
    
    def connection_success(self):
        self.server_status_label.config(text="✅ 已连接", fg='#2ecc71')
        self.update_status(f"已连接到 {self.server_user}@{self.server_ip}")
        messagebox.showinfo("连接成功", f"成功连接到服务器 {self.server_ip}")
    
    def connection_failed(self, error):
        self.server_status_label.config(text="❌ 连接失败", fg='#e74c3c')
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
        self.update_status("GPU 信息已更新")
    
    def refresh_log(self):
        def fetch():
            cmd = "tail -100 DATA_ROOT/minimind-o/training_t2a.log 2>/dev/null || echo '日志文件不存在'"
            stdout, stderr, code = self.run_ssh_command(cmd)
            self.root.after(0, lambda: self.update_log(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_log(self, log_text):
        self.log_text.delete('1.0', tk.END)
        self.log_text.insert(tk.END, log_text)
        self.log_text.see(tk.END)
        self.update_status("日志已刷新")
    
    def auto_refresh_log(self):
        if hasattr(self, 'auto_refresh_var') and self.auto_refresh_var.get():
            self.refresh_log()
        self.root.after(5000, self.auto_refresh_log)
    
    def update_all(self):
        self.update_status("正在更新所有信息...")
        self.check_gpu()
        self.check_processes()
        self.check_checkpoints()
        self.parse_training_progress()
    
    def parse_training_progress(self):
        def fetch():
            cmd = "tail -50 DATA_ROOT/minimind-o/training_t2a.log 2>/dev/null | grep 'Epoch:' | tail -1"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0 and 'Epoch:' in stdout:
                self.root.after(0, lambda: self.update_metrics(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_metrics(self, log_line):
        try:
            # 解析日志: Epoch:[1/1](350/32214), loss: 11.0720, text: 4.6504, audio: 6.4216, lr: 0.00049987, epoch_time: 150.0min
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
            
        except Exception as e:
            pass
    
    def check_processes(self):
        def fetch():
            cmd = "ps aux | grep -E 'torchrun|train_sft' | grep -v grep"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0 and stdout:
                processes = f"运行中的训练进程:\n{'='*50}\n\n{stdout}\n"
                self.root.after(0, lambda: self.update_training_status_running(processes))
            else:
                self.root.after(0, lambda: self.update_training_status_idle())
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_training_status_running(self, processes):
        self.training_status.config(text="训练状态: ✅ 运行中", fg='#2ecc71')
        self.update_status("训练进程正在运行")
        # 可以在日志窗口显示进程信息
    
    def update_training_status_idle(self):
        self.training_status.config(text="训练状态: 未运行", fg='#7f8c8d')
        self.update_status("没有训练进程在运行")
    
    def check_checkpoints(self):
        def fetch():
            cmd = f"ls -lh {self.project_dir}/out/*.pth 2>/dev/null || echo '暂无 checkpoint 文件'"
            stdout, stderr, code = self.run_ssh_command(cmd)
            
            if code == 0:
                self.root.after(0, lambda: self.update_checkpoint_info(stdout))
        
        threading.Thread(target=fetch, daemon=True).start()
    
    def update_checkpoint_info(self, info):
        # 更新文件列表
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
    
    def start_training(self):
        if not messagebox.askyesno("确认开始训练", "确定要在服务器上开始训练吗？\n\n这可能需要几个小时。"):
            return
        
        training_map = {
            "T2A Mini (文本→语音)": "t2a",
            "A2A Mini Audio Proj": "a2a_proj",
            "A2A Mini 全参数": "a2a_full",
            "自定义训练": "custom"
        }
        
        training_type = training_map[self.training_type.get()]
        
        def train():
            if training_type == "t2a":
                cmd = f"cd {self.project_dir}/trainer && nohup bash start_training.sh > DATA_ROOT/minimind-o/training_t2a.log 2>&1 &"
            # 其他训练类型可以添加
            
            stdout, stderr, code = self.run_ssh_command(cmd)
            if code == 0:
                self.root.after(0, lambda: messagebox.showinfo("训练已启动", "T2A Mini 训练已在服务器后台启动！\n\n请查看训练日志监控进度。"))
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
        
        for line in info.strip().split('\n')[1:]:  # 跳过总计行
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
    
    # 设置图标（如果有的话）
    try:
        root.iconbitmap('icon.ico')
    except:
        pass
    
    root.mainloop()


if __name__ == "__main__":
    main()
