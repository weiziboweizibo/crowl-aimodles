#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全模式训练测试脚本

自动测试所有12个训练模式：
1. 启动训练
2. 等待30秒观察
3. 检查日志和参数
4. 停止训练
5. 记录结果

作者: AutoTest v1.0
"""

import sys
import io

# 修复 Windows 编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import requests
import time
import json
from datetime import datetime

class TrainingModeTester:
    def __init__(self, server_ip="REDACTED_REMOTE_HOST", api_port=5000):
        self.server = f"http://{server_ip}:{api_port}"
        self.results = []
        
    def api_request(self, endpoint, method="GET", data=None, params=None):
        """发送API请求"""
        url = f"{self.server}{endpoint}"
        try:
            if method == "GET":
                resp = requests.get(url, params=params, timeout=10)
            else:
                resp = requests.post(url, json=data, timeout=10)
            return resp.json()
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def start_training(self, mode_id):
        """启动指定模式的训练"""
        print(f"\n  [1/4] 启动训练: {mode_id}")
        result = self.api_request("/api/training/start", method="POST", 
                                  data={"type": mode_id})
        if result.get("success"):
            print(f"       ✅ 训练已启动")
            return True
        else:
            print(f"       ❌ 启动失败: {result.get('error', 'Unknown')}")
            return False
    
    def wait_and_monitor(self, duration=35):
        """等待并监控训练状态"""
        print(f"  [2/4] 监控训练 {duration} 秒...")
        
        logs_found = []
        gpu_ok = False
        loss_values = []
        
        for i in range(duration):
            time.sleep(1)
            
            # 每5秒检查一次状态
            if i % 5 == 0:
                # 检查进程
                proc_result = self.api_request("/api/processes")
                if proc_result.get("success") and proc_result.get("data", {}).get("training"):
                    gpu_ok = True
                
                # 获取最新日志
                log_result = self.api_request("/api/logs/training")
                if log_result.get("success") and log_result.get("data"):
                    logs = log_result["data"]
                    if isinstance(logs, list) and len(logs) > 0:
                        latest_log = logs[-1]
                        logs_found.append(latest_log)
                        
                        # 尝试提取loss值
                        if "loss:" in str(latest_log):
                            import re
                            loss_match = re.search(r'loss:\s*([\d.]+)', str(latest_log))
                            if loss_match:
                                loss_values.append(float(loss_match.group(1)))
        
        return {
            "logs_found": len(logs_found) > 0,
            "gpu_detected": gpu_ok,
            "loss_count": len(loss_values),
            "latest_loss": loss_values[-1] if loss_values else None
        }
    
    def stop_training(self):
        """停止训练"""
        print(f"  [3/4] 停止训练...")
        result = self.api_request("/api/training/stop", method="POST")
        if result.get("success"):
            print(f"       ✅ 训练已停止")
            return True
        else:
            print(f"       ⚠️ 停止可能失败: {result.get('error', '')}")
            return False
    
    def check_training_config(self, mode_id):
        """检查训练配置是否正确"""
        print(f"  [4/4] 验证配置参数...")
        
        config_result = self.api_request("/api/model/config", params={"type": mode_id})
        if not config_result.get("success"):
            print(f"       ❌ 无法获取配置: {config_result.get('error', '')}")
            return {"ok": False}
        
        data = config_result["data"]
        
        # 关键检查项
        checks = {
            "has_params": data.get("total_m", 0) > 0,
            "valid_lr": float(data.get("training_config", {}).get("learning_rate", 0)) > 0,
            "valid_batch": int(data.get("training_config", {}).get("batch_size", 0)) > 0,
            "has_mode": bool(data.get("training_config", {}).get("mode"))
        }
        
        all_ok = all(checks.values())
        status = "✅" if all_ok else "❌"
        print(f"       {status} 参数量: ~{data.get('total_approx', '?')}M")
        print(f"       {'✅' if checks['valid_lr'] else '❌'} 学习率: {data.get('training_config', {}).get('learning_rate', '?')}")
        print(f"       {'✅' if checks['valid_batch'] else '❌'} Batch: {data.get('training_config', {}).get('batch_size', '?')} (有效: {data.get('training_config', {}).get('effective_batch_size', '?')})")
        print(f"       {'✅' if checks['has_mode'] else '❌'} 模式: {data.get('training_config', {}).get('mode', '?')}")
        
        # 显示优化选项
        opt = data.get("optimization", {})
        accel_status = "ON (异构)" if opt.get("use_accelerate") else "OFF"
        moe_status = "ON" if data.get("architecture", {}).get("use_moe") else "OFF"
        print(f"       ℹ️ MoE: {moe_status} | Accelerate: {accel_status} | CPU Offload: {'ON' if opt.get('cpu_offload') else 'OFF'}")
        
        return {
            "ok": all_ok,
            **checks,
            "config": data
        }
    
    def test_single_mode(self, mode_id, description):
        """测试单个训练模式"""
        print(f"\n{'='*70}")
        print(f"🧪 测试: {description}")
        print(f"   ID: {mode_id}")
        print(f"{'='*70}")
        
        test_result = {
            "id": mode_id,
            "desc": description,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "start_ok": False,
            "monitoring": {},
            "config_check": {},
            "stop_ok": False,
            "overall": "UNKNOWN",
            "issues": []
        }
        
        # Step 1: 检查配置
        test_result["config_check"] = self.check_training_config(mode_id)
        if not test_result["config_check"]["ok"]:
            test_result["issues"].append("配置验证失败")
        
        # Step 2: 启动训练
        if self.start_training(mode_id):
            test_result["start_ok"] = True
            
            # Step 3: 监控
            test_result["monitoring"] = self.wait_and_monitor(35)
            
            # 检查监控结果
            mon = test_result["monitoring"]
            if not mon["logs_found"]:
                test_result["issues"].append("未检测到训练日志")
            if not mon["gpu_detected"]:
                test_result["issues"].append("未检测到GPU使用")
            
            # Step 4: 停止
            test_result["stop_ok"] = self.stop_training()
        else:
            test_result["issues"].append("无法启动训练")
        
        # 判定总体结果
        if test_result["start_ok"] and test_result["config_check"]["ok"] and len(test_result["issues"]) == 0:
            test_result["overall"] = "PASS ✅"
        elif test_result["start_ok"]:
            test_result["overall"] = "WARN ⚠️"
        else:
            test_result["overall"] = "FAIL ❌"
        
        self.results.append(test_result)
        
        # 打印摘要
        print(f"\n   📊 测试结果: {test_result['overall']}")
        if test_result["issues"]:
            for issue in test_result["issues"]:
                print(f"      ⚠️  {issue}")
        
        # 等待一下再测下一个（增加到8秒，确保端口释放）
        time.sleep(8)
        
        return test_result
    
    def run_all_tests(self):
        """运行所有测试"""
        print("\n" + "=" * 80)
        print("🚀 全模式训练测试开始")
        print("=" * 80)
        print(f"⏰ 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🖥️  目标服务器: {self.server}")
        print("=" * 80)
        
        # 所有训练模式列表
        modes = [
            ("t2a", "T2A Mini (Transformer)"),
            ("t2a_full", "T2A Full (Transformer)"),
            ("a2a_proj", "A2A Proj (Transformer)"),
            ("a2a_full", "A2A Full (Transformer)"),
            ("a2a_full_dataset", "A2A Full Dataset (Transformer)"),
            ("brillm_t2a", "BriLLM T2A Mini (SiFu + MoE)"),
            ("brillm_t2a_accelerate", "BriLLM T2A Mini + Accelerate"),
            ("brillm_t2a_full", "BriLLM T2A Full (SiFu + MoE)"),
            ("brillm_t2a_full_accelerate", "BriLLM T2A Full + Accelerate"),
            ("brillm_a2a_proj", "BriLLM A2A Proj (SiFu + MoE)"),
            ("brillm_a2a_full", "BriLLM A2A Full (SiFu + MoE)"),
            ("brillm_a2a_full_accelerate", "BriLLM A2A Full + Accelerate"),
        ]
        
        total = len(modes)
        for idx, (mode_id, desc) in enumerate(modes, 1):
            print(f"\n\n[{idx}/{total}] ===========================================")
            self.test_single_mode(mode_id, desc)
        
        # 生成最终报告
        self.generate_report()
    
    def generate_report(self):
        """生成测试报告"""
        print("\n\n" + "=" * 80)
        print("📋 最终测试报告")
        print("=" * 80)
        
        passed = sum(1 for r in self.results if r["overall"] == "PASS ✅")
        warned = sum(1 for r in self.results if r["overall"] == "WARN ⚠️")
        failed = sum(1 for r in self.results if r["overall"] == "FAIL ❌")
        
        print(f"\n📊 统计:")
        print(f"   总计: {len(self.results)} 个模式")
        print(f"   ✅ 通过: {passed} 个")
        print(f"   ⚠️  警告: {warned} 个")
        print(f"   ❌ 失败: {failed} 个")
        
        print(f"\n📝 详细结果:")
        print("-" * 80)
        for r in self.results:
            status_icon = "✅" if "PASS" in r["overall"] else ("⚠️" if "WARN" in r["overall"] else "❌")
            print(f"{status_icon} [{r['id']:25s}] {r['overall']:10s} - {r['desc']}")
            if r["issues"]:
                for issue in r["issues"]:
                    print(f"   └─ ⚠️  {issue}")
        
        print("-" * 80)
        print(f"\n⏰ 完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 保存报告到文件
        report_file = "training_test_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "summary": {"total": len(self.results), "passed": passed, "warned": warned, "failed": failed},
                "results": self.results
            }, f, ensure_ascii=False, indent=2)
        print(f"\n💾 报告已保存: {report_file}")


def main():
    tester = TrainingModeTester()
    tester.run_all_tests()


if __name__ == "__main__":
    main()
