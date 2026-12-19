#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测 v5.0 (Bri CTM PI A2A C) 训练情况
服务器: REDACTED_REMOTE_HOST:5000
"""

import requests
import json
from datetime import datetime

class V50TrainingChecker:
    def __init__(self):
        self.server_ip = "REDACTED_REMOTE_HOST"
        self.api_port = 5000
        self.api_base = f"http://{self.server_ip}:{self.api_port}"
        self.training_type = "bri_ctm_pi_a2a_moe"  # v5.0 CTM版本
        
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=2)
        self.session.mount('http://', adapter)
    
    def api_request(self, endpoint, timeout=15, **kwargs):
        """发送API请求"""
        try:
            url = f"{self.api_base}/api/{endpoint}"
            response = self.session.get(url, timeout=timeout, **kwargs)
            if response.status_code == 200:
                return response.json()
            return {'success': False, 'error': f'HTTP {response.status_code}'}
        except requests.exceptions.ConnectionError:
            return {'success': False, 'error': '连接失败 - 无法连接到服务器'}
        except requests.exceptions.Timeout:
            return {'success': False, 'error': '请求超时'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def check_connection(self):
        """测试API连接"""
        print("\n" + "="*70)
        print("🔗 测试服务器连接")
        print("="*70)
        
        result = self.api_request('health', timeout=5)
        
        if result.get('success') or result.get('status') == 'ok':
            print(f"✅ 连接成功!")
            print(f"   服务器: {self.server_ip}:{self.api_port}")
            print(f"   时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            return True
        else:
            print(f"❌ 连接失败: {result.get('error')}")
            return False
    
    def check_training_status(self):
        """检查训练状态"""
        print("\n" + "="*70)
        print(f"🚀 检查 v5.0 (Bri CTM PI A2A MOE) 训练状态")
        print("="*70)
        
        result = self.api_request('progress', params={'type': self.training_type})
        
        if result.get('success') and result.get('data'):
            data = result['data']
            
            print(f"\n📊 训练进度:")
            print(f"   当前 Epoch:    {data.get('epoch', '--')}")
            print(f"   当前 Step:     {data.get('current_step', '--')} / {data.get('total_steps', '--')}")
            print(f"   进度百分比:    {data.get('progress', 0):.2f}%")
            
            if data.get('loss') is not None:
                print(f"\n📉 Loss 指标:")
                print(f"   总体 Loss:     {data['loss']:.6f}")
            
            if data.get('text_loss') is not None:
                print(f"   文本 Loss:     {data['text_loss']:.6f}")
            
            if data.get('audio_loss') is not None:
                print(f"   音频 Loss:     {data['audio_loss']:.6f}")
            
            if data.get('lr'):
                print(f"\n⚙️  训练参数:")
                print(f"   学习率:        {data['lr']:.8f}")
            
            if data.get('eta'):
                print(f"   预计剩余时间:  {data['eta']}")
            
            return data
        else:
            print(f"⚠️  未获取到训练进度数据")
            print(f"   原因: {result.get('error', '未知')}")
            return None
    
    def check_gpu_status(self):
        """检查GPU状态"""
        print("\n" + "="*70)
        print("🎮 GPU 状态")
        print("="*70)
        
        result = self.api_request('gpu')
        
        if result.get('success') and result.get('data'):
            data = result['data']
            cached = "缓存" if result.get('cached') else "实时"
            
            print(f"\n数据来源: {cached}")
            print(f"查询时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            if data.get('parsed'):
                p = data['parsed']
                print(f"GPU 型号:       {p.get('name', 'N/A')}")
                print(f"温度:           {p.get('temperature', 'N/A')}°C")
                print(f"利用率:         {p.get('utilization', 'N/A')}%")
                
                mem_used = p.get('memory_used', 0)
                mem_total = p.get('memory_total', 0)
                if mem_used and mem_total:
                    mem_pct = (mem_used / mem_total) * 100
                    print(f"显存使用:       {mem_used:,} MB / {mem_total:,} MB ({mem_pct:.1f}%)")
                else:
                    print(f"显存使用:       {mem_used} MB / {mem_total} MB")
                
                power_draw = p.get('power_draw', 'N/A')
                power_limit = p.get('power_limit', 'N/A')
                print(f"功耗:           {power_draw}W / {power_limit}W")
            else:
                print(f"原始数据:\n{data.get('raw', '无数据')}")
        else:
            print(f"❌ 获取GPU信息失败: {result.get('error')}")
    
    def check_processes(self):
        """检查训练进程"""
        print("\n" + "="*70)
        print("🔧 训练进程")
        print("="*70)
        
        result = self.api_request('processes')
        
        if result.get('success') and result.get('data'):
            data = result['data']
            
            if data.get('running'):
                print(f"\n✅ 训练进程正在运行!")
                procs = data.get('processes', [])
                if procs:
                    print(f"\n进程详情:")
                    for proc in procs[:5]:  # 只显示前5个进程
                        print(f"  PID: {proc.get('pid', 'N/A'):>6} | "
                              f"CPU: {proc.get('cpu_pct', 0):>5.1f}% | "
                              f"内存: {proc.get('rss_mb', 0):>8.1f} MB | "
                              f"线程: {proc.get('threads', 0):>4}")
            else:
                print(f"\n⚠️  未检测到运行中的训练进程")
        else:
            print(f"❌ 获取进程信息失败: {result.get('error')}")
    
    def get_training_log(self, lines=50):
        """获取训练日志"""
        print("\n" + "="*70)
        print(f"📋 最新训练日志 (最后{lines}行)")
        print("="*70)
        
        result = self.api_request('log', params={'lines': lines, 'type': self.training_type})
        
        if result.get('success') and result.get('data'):
            data = result['data']
            log_content = data.get('content', '')
            log_file = data.get('log_file', '')
            
            if log_file:
                print(f"\n日志文件: {log_file}")
            
            if log_content:
                print(f"\n{'-'*70}")
                print(log_content)
                print(f"{'-'*70}")
            else:
                print(f"\n(日志内容为空)")
        else:
            print(f"❌ 获取日志失败: {result.get('error')}")
    
    def check_server_status(self):
        """检查服务器整体状态"""
        print("\n" + "="*70)
        print("🖥️  服务器系统状态")
        print("="*70)
        
        result = self.api_request('server_status')
        
        if result.get('success') and result.get('data'):
            data = result['data']
            
            print(f"\nCPU 使用率:     {data.get('cpu_usage', '--')}")
            print(f"内存使用:       {data.get('memory', '--')}")
            print(f"磁盘使用:       {data.get('disk_usage', '--')}")
            print(f"系统运行时间:   {data.get('uptime', '--')}")
        else:
            print(f"❌ 获取服务器状态失败: {result.get('error')}")
    
    def run_full_check(self):
        """执行完整检测"""
        print("\n" + "█"*70)
        print("█" + " "*68 + "█")
        print("█" + "  🧠 BriLLM CTM PI A2A C v5.0 训练情况检测报告".center(66) + "█")
        print("█" + " "*68 + "█")
        print("█"*70)
        print(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"目标服务器: {self.server_ip}:{self.api_port}")
        print(f"训练类型: {self.training_type} (v5.0 CTM深度融合版)")
        
        # 1. 测试连接
        if not self.check_connection():
            print("\n❌ 无法连接到服务器，终止检测")
            return
        
        # 2. 检查服务器状态
        self.check_server_status()
        
        # 3. 检查训练状态和进度
        progress_data = self.check_training_status()
        
        # 4. 检查GPU状态
        self.check_gpu_status()
        
        # 5. 检查进程
        self.check_processes()
        
        # 6. 获取最新日志
        self.get_training_log(lines=30)
        
        # 7. 总结
        print("\n" + "="*70)
        print("📊 检测总结")
        print("="*70)
        
        if progress_data:
            progress = progress_data.get('progress', 0)
            loss = progress_data.get('loss')
            epoch = progress_data.get('epoch', '--')
            
            print(f"\n✅ v5.0 训练状态正常")
            print(f"   当前进度: {progress:.2f}% (Epoch {epoch})")
            if loss:
                print(f"   当前Loss: {loss:.6f}")
            
            if progress < 100:
                print(f"\n💡 建议:")
                print(f"   • 训练进行中，请耐心等待")
                if loss and loss > 1.0:
                    print(f"   • 当前Loss较高，模型仍在学习阶段")
            else:
                print(f"\n🎉 训练已完成!")
        else:
            print(f"\n⚠️ 未能获取到有效的训练进度数据")
            print(f"   可能原因:")
            print(f"   • v5.0训练尚未启动")
            print(f"   • 训练进程已停止")
            print(f"   • API接口异常")


if __name__ == "__main__":
    checker = V50TrainingChecker()
    checker.run_full_check()
