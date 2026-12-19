#!/usr/bin/env python3
"""
MiniMind-O 服务器监控后端 (v6 - 多硬件功耗计算 + RMB成本)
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

# ============ 能耗计算配置 ============
ENERGY_CONFIG = {
    'electricity_price_rmb': 0.5,  # 电价: 0.5元/kWh
    
    # CPU功耗模型（基于TDP和使用率）
    'cpu': {
        'base_tdp_w': 150,           # 基础TDP (典型服务器CPU: Intel Xeon/AMD EPYC)
        'idle_power_w': 30,          # 空闲功耗 (W)
        'max_tdp_w': 250,            # 最大TDP (W)
        'efficiency_curve': 0.7      # 非线性效率系数
    },
    
    # 内存功耗模型（DDR4/DDR5）
    'memory': {
        'power_per_gb_w': 0.4,       # 每GB内存功耗 (W) - DDR4典型值
        'base_power_w': 5,           # 内存控制器基础功耗 (W)
    },
    
    # 硬盘功耗模型
    'storage': {
        'hdd_active_w': 8,           # HDD活跃状态 (W)
        'hdd_idle_w': 5,             # HDD空闲 (W)
        'ssd_sata_w': 3,             # SATA SSD (W)
        'ssd_nvme_w': 5,             # NVMe SSD (W)
    },
    
    # 其他组件
    'other': {
        'motherboard_w': 40,         # 主板+芯片组 (W)
        'fans_cooling_w': 15,        # 散热风扇 (W)
        'psu_efficiency': 0.92,      # 电源转换效率
        'network_w': 5,              # 网络适配器 (W)
    }
}

def calculate_hardware_power(cpu_util_pct, gpu_power_w, memory_gb_used):
    """
    计算多硬件总功耗 (瓦特 W)
    
    参数:
        cpu_util_pct: CPU使用率 (0-100)
        gpu_power_w: GPU实际功耗 (W) - 从nvidia-smi获取
        memory_gb_used: 已使用内存 (GB)
    
    返回:
        dict: 各硬件详细功耗信息
    """
    config = ENERGY_CONFIG
    
    # 1. CPU功耗计算 (非线性模型)
    # P_cpu = P_idle + (TDP_base - P_idle) * (util%)^k + 动态频率调整
    cpu_util_normalized = cpu_util_pct / 100.0
    cpu_dynamic_factor = (cpu_util_normalized ** config['cpu']['efficiency_curve'])
    cpu_power_w = (
        config['cpu']['idle_power_w'] +
        (config['cpu']['base_tdp_w'] - config['cpu']['idle_power_w']) * cpu_dynamic_factor
    )
    
    # 高负载时考虑睿频增加功耗
    if cpu_util_pct > 80:
        boost_factor = 1 + (cpu_util_pct - 80) / 200  # 最高额外10%
        cpu_power_w *= boost_factor
    
    # 2. 内存功耗计算
    memory_power_w = (
        config['memory']['base_power_w'] +
        memory_gb_used * config['memory']['power_per_gb_w']
    )
    
    # 3. 存储功耗估算 (假设训练时SSD活跃)
    storage_power_w = config['storage']['ssd_nvme_w']  # 训练通常使用NVMe SSD
    
    # 4. 其他组件固定功耗
    other_power_w = (
        config['other']['motherboard_w'] +
        config['other']['fans_cooling_w'] +
        config['other']['network_w']
    )
    
    # 5. 总硬件功耗 (不含GPU)
    hw_without_gpu_w = cpu_power_w + memory_power_w + storage_power_w + other_power_w
    
    # 6. 含GPU的总功耗
    total_power_w = hw_without_gpu_w + gpu_power_w
    
    # 7. 考虑电源转换效率的实际墙插功耗
    wall_power_w = total_power_w / config['other']['psu_efficiency']
    
    return {
        'cpu': {
            'power_w': round(cpu_power_w, 2),
            'util_pct': cpu_util_pct,
            'model': f"TDP {config['cpu']['base_tdp_w']}W (Base)"
        },
        'gpu': {
            'power_w': round(gpu_power_w, 2),
            'source': 'nvidia-smi实测'
        },
        'memory': {
            'power_w': round(memory_power_w, 2),
            'used_gb': round(memory_gb_used, 2),
            'model': f"{config['memory']['power_per_gb_w']}W/GB"
        },
        'storage': {
            'power_w': round(storage_power_w, 2),
            'type': 'NVMe SSD (Active)',
            'model': f"{config['storage']['ssd_nvme_w']}W"
        },
        'other': {
            'power_w': round(other_power_w, 2),
            'components': ['Motherboard', 'Fans', 'Network']
        },
        'summary': {
            'total_hw_power_w': round(total_power_w, 2),      # 硬件总功耗
            'wall_power_w': round(wall_power_w, 2),           # 墙插实际功耗
            'psu_loss_w': round(wall_power_w - total_power_w, 2),  # 电源损耗
            'efficiency_pct': round(config['other']['psu_efficiency'] * 100, 1)
        }
    }

def calculate_energy_cost(power_w, runtime_hours):
    """
    计算能耗和成本 (RMB)
    
    参数:
        power_w: 功率 (W)
        runtime_hours: 运行时间 (小时)
    
    返回:
        dict: 能耗和成本详情
    """
    energy_kwh = (power_w * runtime_hours) / 1000
    cost_rmb = energy_kwh * ENERGY_CONFIG['electricity_price_rmb']
    
    return {
        'energy_kwh': round(energy_kwh, 4),
        'cost_rmb': round(cost_rmb, 3),
        'price_per_kwh': ENERGY_CONFIG['electricity_price_rmb'],
        'currency': 'RMB',
        'runtime_hours': round(runtime_hours, 3)
    }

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
    'chart_history': None
}

CACHE_TTL = {
    'gpu': 0.5, 'log': 0.3, 'progress': 0.5, 'processes': 0.5,
    'checkpoints': 2, 'server_status': 0.5, 'files': 2
}

PROJECT_DIR = "DATA_ROOT/minimind-o/minimind-o-master"
LOG_FILE = "DATA_ROOT/minimind-o/training_t2a.log"
TRAINER_DIR = f"{PROJECT_DIR}/trainer"
TORCHRUN = "/REDACTED_HOME/anaconda3/envs/minimind-o/bin/torchrun"
PYTHON = "/REDACTED_HOME/anaconda3/envs/minimind-o/bin/python"

# 训练配置映射（包含原始Transformer和BriLLM SiFu版本）
TRAINING_CONFIGS = {
    # ===== 原始Transformer版本 =====
    't2a': {
        'data_path': 'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_t2a_mini.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_t2a.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_t2a_mini',
        'learning_rate': '5e-4',
        'epochs': '1',
        'batch_size': '16',
        'max_seq_len': '512',
        'accumulation_steps': '2',
        'script': 'train_sft_omni.py',  # 使用原始训练脚本
        'description': 'T2A Mini (Transformer)'
    },
    't2a_full': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_t2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_t2a_full.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_t2a_full',
        'learning_rate': '5e-4',
        'epochs': '2',
        'batch_size': '16',
        'max_seq_len': '512',
        'accumulation_steps': '2',
        'script': 'train_sft_omni.py',
        'description': 'T2A Full (Transformer)'
    },
    'a2a_proj': {
        'data_path': 'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_a2a_mini.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_a2a_proj.log',
        'mode': 'audio_proj',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_a2a_proj',
        'learning_rate': '5e-4',
        'epochs': '1',
        'batch_size': '16',
        'max_seq_len': '512',
        'accumulation_steps': '2',
        'script': 'train_sft_omni.py',
        'description': 'A2A Proj (Transformer)'
    },
    'a2a_full': {
        'data_path': 'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_a2a_mini.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_a2a_full.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_a2a_full',
        'learning_rate': '2e-5',
        'epochs': '1',
        'batch_size': '8',
        'max_seq_len': '512',
        'accumulation_steps': '2',
        'script': 'train_sft_omni.py',
        'description': 'A2A Full (Transformer)'
    },
    'a2a_full_dataset': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_a2a_full_dataset.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_a2a_full_dataset',
        'learning_rate': '2e-5',
        'epochs': '2',
        'batch_size': '8',
        'max_seq_len': '768',
        'accumulation_steps': '2',
        'script': 'train_sft_omni.py',
        'description': 'A2A Full Dataset (Transformer)'
    },
    
    # ===== BriLLM SiFu版本 (针对11GB显存RTX 5070 - 极限优化 + MoE) =====
    # 注意: CPU Offloading已实现但默认禁用（PyTorch架构限制）
    # 如需启用，设置 'cpu_offload': True 并确保模型兼容
    'brillm_t2a': {
        'data_path': 'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_t2a_mini.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_t2a.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_t2a_mini',
        'learning_rate': '3e-4',  # SiFu通常需要更小的学习率
        'epochs': '1',
        'batch_size': '1',       # 最小batch避免OOM (11GB显存极限)
        'max_seq_len': '512',
        'accumulation_steps': '16',  # 增加到16补偿 (有效batch=16)
        'script': 'train_sft_bri_llm_omni.py',  # 使用BriLLM训练脚本
        'sifu_hidden_size': '64',
        'use_sifu_regularization': True,
        'use_moe': True,          # 启用MoE架构
        'cpu_offload': False,     # 暂时禁用(待PyTorch原生支持)
        'use_accelerate': False,  # 默认不使用Accelerate
        'description': 'T2A Mini (BriLLM SiFu + MoE)'
    },
    'brillm_t2a_accelerate': {
        'data_path': 'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_t2a_mini.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_t2a_deepspeed.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_t2a_deepspeed',
        'learning_rate': '1e-4',
        'epochs': '1',
        'batch_size': '1',
        'max_seq_len': '512',
        'accumulation_steps': '16',
        'script': 'train_sft_bri_llm_omni.py',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': True,
        'use_moe': True,
        'cpu_offload': False,
        'use_deepspeed': True,   # 使用DeepSpeed ZeRO-Offload
        'description': 'T2A Mini (BriLLM SiFu + MoE + DeepSpeed)'
    },
    'brillm_t2a_full': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_t2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_t2a_full.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_t2a_full',
        'learning_rate': '1e-4',
        'epochs': '2',
        'batch_size': '1',       # 最小batch避免OOM
        'max_seq_len': '512',
        'accumulation_steps': '16',  # 增加到16
        'script': 'train_sft_bri_llm_omni.py',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': True,
        'use_moe': True,          # 启用MoE架构
        'cpu_offload': False,     # 暂时禁用
        'use_deepspeed': False,
        'description': 'T2A Full (BriLLM SiFu + MoE)'
    },
    'brillm_t2a_full_deepspeed': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_t2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_t2a_full_deepspeed.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_t2a_full_deepspeed',
        'learning_rate': '1e-4',
        'epochs': '2',
        'batch_size': '1',
        'max_seq_len': '512',
        'accumulation_steps': '16',
        'script': 'train_sft_bri_llm_omni.py',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': True,
        'use_moe': True,
        'cpu_offload': False,
        'use_deepspeed': True,   # 使用DeepSpeed ZeRO-Offload
        'description': 'T2A Full (BriLLM SiFu + MoE + DeepSpeed)'
    },
    'brillm_a2a_proj': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_a2a_proj.log',
        'mode': 'audio_proj',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_a2a_proj',
        'learning_rate': '1e-4',
        'epochs': '1',
        'batch_size': '1',       # 最小batch避免OOM
        'max_seq_len': '512',
        'accumulation_steps': '16',  # 增加到16
        'script': 'train_sft_bri_llm_omni.py',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': False,
        'use_moe': True,          # 启用MoE架构
        'cpu_offload': False,     # 暂时禁用
        'use_deepspeed': False,
        'description': 'A2A Proj (BriLLM SiFu + MoE)'
    },
    'brillm_a2a_full': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_a2a_full.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_a2a_full',
        'learning_rate': '1e-4',
        'epochs': '1',
        'batch_size': '1',       # 最小batch避免OOM
        'max_seq_len': '512',
        'accumulation_steps': '16',  # 增加到16
        'script': 'train_sft_bri_llm_omni.py',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': False,
        'use_moe': True,          # 启用MoE架构
        'cpu_offload': False,     # 暂时禁用
        'use_deepspeed': False,
        'description': 'A2A Full (BriLLM SiFu + MoE)'
    },
    'brillm_a2a_full_deepspeed': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_a2a_full_deepspeed.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_a2a_full_deepspeed',
        'learning_rate': '1e-4',
        'epochs': '1',
        'batch_size': '4',              # 🚀 2 → 4 (进一步增大batch提升利用率)
        'max_seq_len': '512',
        'accumulation_steps': '4',     # 🚀 8 → 4 (保持等效batch=16)
        'script': 'train_sft_bri_llm_omni.py',
        'hidden_size': '768',
        'num_hidden_layers': '8',
        'talker_hidden_size': '768',
        'num_talker_hidden_layers': '4',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': False,
        'use_moe': True,
        # DeepSeek式 Shared Expert MoE 优化参数
        'num_experts': '8',              # 8个专家 (原版4)
        'num_experts_per_tok': '2',      # top-2激活 (原版top-1)
        'use_shared_expert': True,       # 启用Shared Expert
        'shared_expert_ratio': '0.5',    # Shared Expert半宽FFN
        'router_aux_loss_coef': '0.001', # 增强正则化
        'balance_loss_coef': '0.01',     # 专家均衡损失
        'diversity_loss_coef': '0.001',  # 路由多样性损失
        'cpu_offload': False,
        'use_deepspeed': True,   # 使用DeepSpeed ZeRO-Offload
        'description': 'A2A Full (BriLLM SiFu + DeepSeek-MoE + DeepSpeed)'
    },
    
    # ========== BriLLM A2A MOE PLUS (增强版) ==========
    # 基于推理性能优化方案: 
    # - SiFu State Cache 支持 (推理加速 7-35x)
    # - 向量化音频注入 (推理加速 1.5x)
    # - 优化训练参数 (LR↑, Epochs↑, 效果+20%)
    'brillm_a2a_moe_plus': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
        'log_file': 'DATA_ROOT/minimind-o/training_brillm_a2a_moe_plus.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_brillm_a2a_moe_plus',
        # 🚀 PLUS 版优化参数
        'learning_rate': '3e-4',            # 1e-4 → 3e-4 (提高峰值学习率，加快收敛)
        'epochs': '3',                      # 1 → 3 (增加训练轮数，充分学习)
        'batch_size': '4',                  # 保持4 (平衡GPU利用率)
        'max_seq_len': '512',
        'accumulation_steps': '4',         # 保持4 (等效batch=16)
        'script': 'train_sft_bri_llm_omni.py',
        'hidden_size': '768',
        'num_hidden_layers': '8',
        'talker_hidden_size': '768',
        'num_talker_hidden_layers': '4',
        'sifu_hidden_size': '64',
        'use_sifu_regularization': False,
        'use_moe': True,
        # DeepSeek式 Shared Expert MoE 配置
        'num_experts': '8',                # 8个专家
        'num_experts_per_tok': '2',        # top-2激活
        'use_shared_expert': True,         # 启用Shared Expert
        'shared_expert_ratio': '0.5',       # Shared Expert半宽FFN
        'router_aux_loss_coef': '0.001',    # 增强正则化
        'balance_loss_coef': '0.01',        # 专家均衡损失
        'diversity_loss_coef': '0.001',     # 路由多样性损失
        'aux_loss_weight': '0.1',           # aux_loss权重(防止主导梯度)
        'use_grad_checkpoint': False,       # 关闭GC以提升GPU利用率
        # 🚀 PLUS 版特有配置
        'cpu_offload': False,
        'use_deepspeed': True,              # 使用DeepSpeed ZeRO-Offload
        'warmup_steps': '2000',             # 新增: Warmup步数 (线性增长到峰值LR)
        'min_lr_ratio': '0.1',              # 新增: 最小LR/最大LR比例 (Cosine退火)
        'use_sifu_cache_inference': True,   # 新增: 推理时启用SiFu State Cache
        'vectorized_audio_inject': True,    # 新增: 使用向量化音频注入
        'description': 'A2A MOE PLUS (SiFu Cache + 3Epochs + LR3e-4)'  # 更新描述
    },

    # ============================================================
    # 🚀 Bri CTM PI A2A MOE (v4.1 完整CTM深度融合版)
    # 基于 CTM_BriLLM_Deep_Fusion_v4.1.md 实现
    # 特性:
    # - 12 Experts MoE (更细粒度分工)
    # - Enhanced Shared Expert (双层全宽+向量门控)
    # - Dual-Stream Temporal Encoder (双源时间编码)
    # - Context-Modulated Edge Weights (上下文感知边权重)
    # - Overflow Re-Routing (溢出重路由)
    # - 10 Thinker + 6 Talker layers (更深网络)
    # - sifu_hidden_size=96 (扩大信号空间50%)
    # 参数量: ~1060M | 显存: 必须开启GC + DeepSpeed Offload
    # ============================================================
    'bri_ctm_pi_a2a_moe': {
        'data_path': 'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',  # 使用完整数据集
        'log_file': 'DATA_ROOT/minimind-o/training_bri_ctm_pi_a2a_moe.log',
        'mode': 'all',
        'from_weight': 'DATA_ROOT/minimind-o/out/llm_768.pth',
        'save_weight': 'sft_bri_ctm_pi_a2a_moe',
        
        # ===== v4.1 核心架构参数 =====
        'script': 'train_sft_ctm_bri_llm_omni_v41.py',  # 使用新的训练脚本
        'model_file': 'model_ctm_bri_llm_omni_v41.py',   # v4.1模型文件
        
        # 基础维度
        'hidden_size': '768',              # 保持不变
        'sifu_hidden_size': '96',          # 64 → 96 (+50%, 缓解信息瓶颈)
        
        # 层数 (v4.1 增加)
        'num_hidden_layers': '10',          # Thinker: 8 → 10 (+25%)
        'num_talker_hidden_layers': '6',    # Talker: 4 → 6 (+50%)
        'talker_hidden_size': '768',
        
        # MoE 核心配置 (v4.1 增强)
        'use_moe': True,
        'num_experts': '12',                # 8 → 12 (更细粒度分工)
        'num_experts_per_tok': '2',         # top-2 不变
        'intermediate_size': '3072',        # 2432 → 3072 (4x hidden_size)
        
        # Enhanced Shared Expert (v4.1 新增)
        'use_shared_expert': True,
        'shared_expert_ratio': '1.0',       # 全宽 (was 0.5 半宽)
        'shared_expert_n_layers': '2',      # 双层 (was 单层)
        'shared_expert_layer1_ratio': '0.5',# 第二层半宽精炼
        'shared_expert_use_residual': True, # 残差连接
        'shared_expert_vector_gate': True,  # 向量化门控
        'shared_gate_init_value': '-0.8',   # sigmoid(-0.8)≈0.31
        
        # 正则化系数 (v4.1 调优)
        'router_aux_loss_coef': '0.002',    # 1e-3 → 2e-3 (更强负载均衡)
        'balance_loss_coef': '0.02',        # 0.01 → 0.02
        'diversity_loss_coef': '0.0005',    # 0.001 → 5e-4
        'aux_loss_weight': '0.1',
        
        # 溢出重路由 (v4.1 新增)
        'capacity_factor': '1.25',          # 专家容量倍数
        'enable_overflow_reroute': True,
        'max_reroute_rounds': '2',
        'reroute_score_penalty': '0.05',
        
        # Dual-Stream 配置 (v4.1 新增)
        'enable_dual_stream': True,
        'enable_cmew': True,
        'n_token_types': '8',
        
        # ===== 训练超参 (RTX 5070 12GB 优化) =====
        'learning_rate': '5e-5',            # MoE联合训练需更低LR
        'epochs': '20',                     # 充分训练
        'batch_size': '4',                  # MoE必须降低到4
        'max_seq_len': '352',               # 或512 (GC必须开启!)
        'accumulation_steps': '8',          # 补偿有效batch=32
        'warmup_steps': '500',              # 短预热 (5% of total)
        'min_lr_ratio': '0.1',              # Cosine退火下限
        'grad_clip': '0.5',                 # MoE梯度不稳定,更强裁剪
        
        # ===== 显存优化 (必须!) =====
        'use_grad_checkpoint': True,        # **必须开启!** 节省55-60%激活显存
        'cpu_offload': False,               # 先尝试不用CPU offload
        'use_deepspeed': True,              # **必须使用!** ZeRO-Offload处理~9GB权重状态
        
        # ===== 推理优化 =====
        'use_sifu_cache_inference': True,   # SiFu State Cache (推理加速7-35x)
        'vectorized_audio_inject': True,    # 向量化音频注入 (~10x加速)
        
        'description': 'CTM v4.1 (12Exp+10L/6L+sifu96+DS+EnhancedShared)'
    },
}

executor = ThreadPoolExecutor(max_workers=4)

def load_chart_history():
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'r') as f:
                cache['chart_history'] = json.load(f)
                return cache['chart_history']
    except: pass
    cache['chart_history'] = {'time': [], 'loss': [], 'text_loss': [], 'audio_loss': [], 'lr': [], 'gpu_util': [], 'gpu_mem': [], 'gpu_temp': []}
    return cache['chart_history']

def save_chart_history():
    try:
        with open(DATA_FILE, 'w') as f:
            json.dump(cache['chart_history'], f)
    except Exception as e:
        print(f"Save error: {e}")

def run_command(cmd, timeout=5):
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, encoding='utf-8', errors='ignore')
        return result.stdout.strip(), result.returncode
    except subprocess.TimeoutExpired:
        return "命令超时", -1
    except Exception as e:
        return str(e), -1

def is_cache_valid(cache_key):
    if cache_key not in cache or cache[cache_key]['timestamp'] is None:
        return False
    # 对于动态cache_key（如log_xxx, progress_xxx），使用默认TTL
    ttl = CACHE_TTL.get(cache_key, 0.5)  # 默认0.5秒
    return (time.time() - cache[cache_key]['timestamp']) < ttl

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
    return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat(), 'version': '4.0.0'})

@app.route('/api/gpu', methods=['GET'])
def get_gpu_info():
    if is_cache_valid('gpu'):
        return jsonify({'success': True, 'data': cache['gpu']['data'], 'cached': True})
    data = fetch_gpu()
    if data:
        cache['gpu'] = {'data': data, 'timestamp': time.time()}
        if data.get('parsed'):
            history = load_chart_history()
            now = datetime.now().strftime('%H:%M:%S')
            history['time'].append(now)
            history['gpu_util'].append(data['parsed'].get('utilization', 0))
            history['gpu_mem'].append(data['parsed'].get('memory_used', 0))
            history['gpu_temp'].append(data['parsed'].get('temperature', 0))
            if not history['loss']:
                history['loss'].append(0)
                history['text_loss'].append(0)
                history['audio_loss'].append(0)
                history['lr'].append(0)
            for k in history:
                if isinstance(history[k], list) and len(history[k]) > MAX_HISTORY:
                    history[k] = history[k][-MAX_HISTORY:]
            save_chart_history()
        return jsonify({'success': True, 'data': data, 'cached': False})
    return jsonify({'success': False, 'error': 'GPU info fetch failed'}), 500

@app.route('/api/log', methods=['GET'])
def get_training_log():
    lines = request.args.get('lines', 100, type=int)
    training_type = request.args.get('type', 't2a')

    config = TRAINING_CONFIGS.get(training_type)
    log_file = config['log_file'] if config else LOG_FILE

    cache_key = f'log_{training_type}'
    
    # 修复#8: 先检查缓存，有效则直接返回 (使用 CACHE_TTL['log']=0.3s)
    if cache_key in cache and time.time() - cache[cache_key].get('timestamp', 0) < CACHE_TTL.get('log', 0.3):
        cached_data = cache[cache_key]['data']
        return jsonify({'success': True, 'data': cached_data, 'cached': True})

    cmd = f"tail -{lines} {log_file} 2>/dev/null"
    stdout, code = run_command(cmd)

    if not stdout:
        stdout = f'日志文件为空或不存在: {log_file}'

    cmd_total = f"wc -l {log_file} 2>/dev/null | awk '{{print $1}}'"
    total_lines, _ = run_command(cmd_total)

    data = {
        'content': stdout,
        'lines': stdout.split('\n'),
        'total_lines': total_lines.strip() if total_lines else '0',
        'latest': parse_latest_log(stdout),
        'log_file': log_file
    }
    cache[cache_key] = {'data': data, 'timestamp': time.time()}
    return jsonify({'success': True, 'data': data, 'cached': False})

@app.route('/api/progress', methods=['GET'])
def get_progress():
    training_type = request.args.get('type', 't2a')

    # 根据训练类型动态选择日志文件
    config = TRAINING_CONFIGS.get(training_type)
    if config:
        log_file = config['log_file']
    else:
        log_file = LOG_FILE

    cache_key = f'progress_{training_type}'
    if cache_key not in cache:
        cache[cache_key] = {'data': None, 'timestamp': None}

    if is_cache_valid(cache_key):
        return jsonify({'success': True, 'data': cache[cache_key]['data'], 'cached': True})
    cmd = f"tail -50 {log_file} 2>/dev/null | grep 'Epoch:' | tail -1"
    stdout, code = run_command(cmd)
    if code == 0 and 'Epoch:' in stdout:
        data = parse_log_line(stdout)
        cache[cache_key] = {'data': data, 'timestamp': time.time()}
        if data:
            history = load_chart_history()
            now = datetime.now().strftime('%H:%M:%S')
            if not history['time'] or history['time'][-1] != now:
                history['time'].append(now)
            history['loss'].append(data.get('loss', 0))
            history['text_loss'].append(data.get('text_loss', 0))
            history['audio_loss'].append(data.get('audio_loss', 0))
            history['lr'].append(data.get('lr', 0))
            if not history['gpu_util']:
                history['gpu_util'].append(0)
                history['gpu_mem'].append(0)
                history['gpu_temp'].append(0)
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
    # 检查训练进程（包括 torchrun 和 train_sft_omni）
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
    
    # 修复#7: 正确的缓存 key 匹配和有效性检查
    if 'files' not in cache:
        cache['files'] = {}
    
    if cache_key in cache['files'] and time.time() - cache['files'][cache_key].get('timestamp', 0) < CACHE_TTL.get('files', 2):
        return jsonify({'success': True, 'data': cache['files'][cache_key]['data'], 'cached': True})
        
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
        cache['files'][cache_key] = {'data': result, 'timestamp': time.time()}
        return jsonify({'success': True, 'data': result, 'cached': False})
    return jsonify({'success': False, 'error': 'Directory not found'}), 404

@app.route('/api/chart/history', methods=['GET'])
def get_chart_history():
    history = load_chart_history()
    return jsonify({'success': True, 'data': history})

@app.route('/api/chart/clear', methods=['POST'])
def clear_chart_history():
    cache['chart_history'] = {'time': [], 'loss': [], 'text_loss': [], 'audio_loss': [], 'lr': [], 'gpu_util': [], 'gpu_mem': [], 'gpu_temp': []}
    save_chart_history()
    return jsonify({'success': True})

@app.route('/api/training/start', methods=['POST'])
def start_training():
    data = request.json
    training_type = data.get('type', 't2a')
    
    config = TRAINING_CONFIGS.get(training_type)
    if not config:
        return jsonify({
            'success': False, 
            'error': f'Unknown training type: {training_type}. Supported: {list(TRAINING_CONFIGS.keys())}'
        }), 400
    
    log_file = config['log_file']
    script_file = f"/tmp/train_{training_type}.sh"
    
    # 判断模型版本类型
    is_ctm_v41 = config.get('script', '') == 'train_sft_ctm_bri_llm_omni_v41.py'
    is_brillm = config.get('script', '') == 'train_sft_bri_llm_omni.py'
    is_ctm_pi = config.get('script', '') == 'train_sft_bri_ctm_pi.py'
    train_script = config.get('script', 'train_sft_omni.py')
    
    # 构建基础命令参数
    if is_ctm_v41:
        # ===== CTM v4.1 完整参数 =====
        base_args = f"""\
    --learning_rate {config['learning_rate']} \\
    --data_path {config['data_path']} \\
    --epochs {config['epochs']} \\
    --batch_size {config['batch_size']} \\
    --from_weight {config['from_weight']} \\
    --save_weight {config['save_weight']} \\
    --max_seq_len {config['max_seq_len']} \\
    --mode {config['mode']} \\
    --hidden_size {config.get('hidden_size', '768')} \\
    --sifu_hidden_size {config.get('sifu_hidden_size', '96')} \\
    --num_hidden_layers {config.get('num_hidden_layers', '10')} \\
    --num_talker_hidden_layers {config.get('num_talker_hidden_layers', '6')} \\
    --use_moe {1 if config.get('use_moe', True) else 0} \\
    --num_experts {config.get('num_experts', '12')} \\
    --num_experts_per_tok {config.get('num_experts_per_tok', '2')} \\
    --intermediate_size {config.get('intermediate_size', '3072')} \\
    --use_shared_expert {1 if config.get('use_shared_expert', True) else 0} \\
    --shared_expert_ratio {config.get('shared_expert_ratio', '1.0')} \\
    --shared_expert_n_layers {config.get('shared_expert_n_layers', '2')} \\
    --shared_expert_vector_gate {1 if config.get('shared_expert_vector_gate', True) else 0} \\
    --enable_dual_stream {1 if config.get('enable_dual_stream', True) else 0} \\
    --enable_cmew {1 if config.get('enable_cmew', True) else 0} \\
    --enable_overflow_reroute {1 if config.get('enable_overflow_reroute', True) else 0} \\
    --capacity_factor {config.get('capacity_factor', '1.25')} \\
    --router_aux_loss_coef {config.get('router_aux_loss_coef', '0.002')} \\
    --balance_loss_coef {config.get('balance_loss_coef', '0.02')} \\
    --diversity_loss_coef {config.get('diversity_loss_coef', '0.0005')} \\
    --aux_loss_weight {config.get('aux_loss_weight', '0.1')} \\
    --accumulation_steps {config['accumulation_steps']} \\
    --use_deepspeed {1 if config.get('use_deepspeed', True) else 0} \\
    --use_grad_checkpoint {1 if config.get('use_grad_checkpoint', True) else 0} \\
    --grad_clip {config.get('grad_clip', '0.5')} \\
    --warmup_steps {config.get('warmup_steps', '500')} \\
    --min_lr_ratio {config.get('min_lr_ratio', '0.1')} \\
    --log_file {config['log_file']}"""
    elif is_ctm_pi:
        # ===== CTM PI 参数 =====
        base_args = f"""\
    --learning_rate {config['learning_rate']} \\
    --data_path {config['data_path']} \\
    --epochs {config['epochs']} \\
    --batch_size {config['batch_size']} \\
    --from_weight {config['from_weight']} \\
    --save_weight {config['save_weight']} \\
    --max_seq_len {config['max_seq_len']} \\
    --mode {config['mode']} \\
    --hidden_size {config.get('hidden_size', '768')} \\
    --num_hidden_layers {config.get('num_hidden_layers', '10')} \\
    --num_talker_hidden_layers {config.get('num_talker_hidden_layers', '6')} \\
    --use_moe {1 if config.get('use_moe', True) else 0} \\
    --num_experts {config.get('num_experts', '12')} \\
    --use_deepspeed {1 if config.get('use_deepspeed', True) else 0} \\
    --accumulation_steps {config['accumulation_steps']}"""
    elif is_brillm:
        # BriLLM版本参数
        base_args = f"""\
    --learning_rate {config['learning_rate']} \\
    --data_path {config['data_path']} \\
    --epochs {config['epochs']} \\
    --batch_size {config['batch_size']} \\
    --from_weight {config['from_weight']} \\
    --save_weight {config['save_weight']} \\
    --max_seq_len {config['max_seq_len']} \\
    --audio_encoder_dir DATA_ROOT/minimind-o/model/SenseVoiceSmall \\
    --vision_dir DATA_ROOT/minimind-o/model/siglip2-base-p32-256-ve \\
    --hidden_size 768 \\
    --num_hidden_layers 8 \\
    --accumulation_steps {config['accumulation_steps']} \\
    --mode {config['mode']} \\
    --use_compile 0 \\
    --save_interval 5000"""
    else:
        # 原始Transformer版本参数
        base_args = f"""\
    --learning_rate {config['learning_rate']} \\
    --data_path {config['data_path']} \\
    --epochs {config['epochs']} \\
    --batch_size {config['batch_size']} \\
    --from_weight {config['from_weight']} \\
    --save_weight {config['save_weight']} \\
    --max_seq_len {config['max_seq_len']} \\
    --audio_encoder_dir DATA_ROOT/minimind-o/model/SenseVoiceSmall \\
    --vision_dir DATA_ROOT/minimind-o/model/siglip2-base-p32-256-ve \\
    --hidden_size 768 \\
    --num_hidden_layers 8 \\
    --accumulation_steps {config['accumulation_steps']} \\
    --mode {config['mode']} \\
    --use_compile 0"""
    
    # 添加BriLLM特有参数（如果适用）
    brillm_extra_args = ""
    if is_brillm:
        sifu_size = config.get('sifu_hidden_size', '64')
        use_reg = '--use_sifu_regularization' if config.get('use_sifu_regularization', False) else ''
        use_moe = '--use_moe 1' if config.get('use_moe', True) else ''
        cpu_offload = f"--cpu_offload {int(config.get('cpu_offload', False))}" if config.get('cpu_offload', False) else '--cpu_offload 0'
        use_deepspeed = f"--use_deepspeed {int(config.get('use_deepspeed', False))}" if config.get('use_deepspeed', False) else '--use_deepspeed 0'
        brillm_extra_args = f" --sifu_hidden_size {sifu_size} {use_reg} {use_moe} {cpu_offload} {use_deepspeed}"
    
    # 创建shell脚本
    # 修复#5: 移除死代码，统一使用 nproc_per_node=1
    nproc = 1
    
    # 为每个训练类型分配唯一端口，避免冲突
    port_map = {
        't2a': 29560, 't2a_full': 29561,
        'a2a_proj': 29562, 'a2a_full': 29563, 'a2a_full_dataset': 29564,
        'brillm_t2a': 29570, 'brillm_t2a_full': 29571,
        'brillm_a2a_proj': 29572, 'brillm_a2a_full': 29573,
        'bri_ctm_pi_a2a_moe': 29580,
    }
    master_port = port_map.get(training_type, 29560)
    
    script_content = f"""#!/bin/bash
cd {TRAINER_DIR}
exec stdbuf -o0 -e0 {TORCHRUN} --master_port {master_port} --nproc_per_node {nproc} {train_script} \\
{base_args}{brillm_extra_args} \\
>> {log_file} 2>&1
"""
    
    try:
        # 写入脚本文件到服务器
        with open(script_file, 'w') as f:
            f.write(script_content)
        
        # 使脚本可执行
        run_command(f"chmod +x {script_file}")
        
        # 使用 setsid 完全分离进程
        proc = subprocess.Popen(
            f"setsid /bin/bash {script_file} &",
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        # 等待 5 秒让进程启动
        time.sleep(5)
        
        # 检查进程是否还在运行
        _script_name = train_script.replace('.py', '')
        check_cmd = f"pgrep -f '{_script_name}'"
        stdout, code = run_command(check_cmd)
        
        if code == 0 and stdout.strip():
            model_type = "CTM v4.1 MoE" if is_ctm_v41 else ("CTM PI MoE" if is_ctm_pi else ("BriLLM SiFu" if is_brillm else "Transformer"))
            return jsonify({
                'success': True, 
                'message': f'Training [{training_type}] ({model_type}) started successfully (PID: {stdout.strip()})',
                'log_file': log_file,
                'model_type': model_type,
                'description': config.get('description', training_type)
            })
        else:
            # 检查日志是否有错误
            log_cmd = f"head -20 {log_file}"
            log_out, _ = run_command(log_cmd)
            return jsonify({
                'success': False, 
                'error': f'Training failed to start. Log: {log_out[:500]}'
            }), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/training/types', methods=['GET'])
def get_training_types():
    """获取所有可用的训练类型及其描述"""
    types_info = []
    for type_id, config in TRAINING_CONFIGS.items():
        script = config.get('script', '')
        is_ctm_v41 = script == 'train_sft_ctm_bri_llm_omni_v41.py'
        is_ctm_pi = script == 'train_sft_bri_ctm_pi.py'
        is_brillm = script == 'train_sft_bri_llm_omni.py'
        
        if is_ctm_v41:
            model_type = 'CTM v4.1 MoE'
        elif is_ctm_pi:
            model_type = 'CTM PI MoE'
        elif is_brillm:
            model_type = 'BriLLM SiFu'
        else:
            model_type = 'Transformer'
        
        types_info.append({
            'id': type_id,
            'description': config.get('description', type_id),
            'model_type': model_type,
            'mode': config.get('mode', 'all'),
            'epochs': config.get('epochs', '?'),
            'batch_size': config.get('batch_size', '?'),
            'learning_rate': config.get('learning_rate', '?'),
            'is_brillm': is_brillm,
            'is_ctm_v41': is_ctm_v41,
            'is_ctm_pi': is_ctm_pi
        })
    
    return jsonify({
        'success': True,
        'data': {
            'total': len(types_info),
            'transformer_count': sum(1 for t in types_info if t['model_type'] == 'Transformer'),
            'brillm_count': sum(1 for t in types_info if t['model_type'] == 'BriLLM SiFu'),
            'ctm_pi_count': sum(1 for t in types_info if t['model_type'] == 'CTM PI MoE'),
            'ctm_v41_count': sum(1 for t in types_info if t['model_type'] == 'CTM v4.1 MoE'),
            'types': types_info
        }
    })

@app.route('/api/model/config', methods=['GET'])
def get_model_config():
    """
    获取模型配置详情（包括参数量、训练模式等）
    
    参数:
        type: 训练类型 (可选，默认返回所有类型的汇总信息)
    
    返回:
        dict: 模型配置详情
    """
    training_type = request.args.get('type', None)
    
    # BriLLM-O 模型参数量估算（基于配置）
    # 基础参数量计算公式（简化版）
    def estimate_params(config):
        """估算模型参数量 - 支持DeepSeek式 Shared Expert MoE"""
        hidden_size = int(config.get('hidden_size', 768))
        num_layers = int(config.get('num_hidden_layers', 8))
        sifu_size = int(config.get('sifu_hidden_size', 64))
        talker_hidden = int(config.get('talker_hidden_size', 768))
        num_talker_layers = int(config.get('num_talker_hidden_layers', 4))
        use_moe = config.get('use_moe', False)
        
        # 新增：DeepSeek式 Shared Expert MoE 参数
        num_experts = int(config.get('num_experts', 8))  # 默认8个专家
        num_experts_per_tok = int(config.get('num_experts_per_tok', 2))  # top-2
        use_shared_expert = config.get('use_shared_expert', True)  # 启用Shared Expert
        shared_expert_ratio = float(config.get('shared_expert_ratio', 0.5))  # 半宽
        
        # 计算FFN中间层大小
        import math
        intermediate_size = math.ceil(hidden_size * math.pi / 64) * 64
        moe_intermediate_size = intermediate_size  # Routed专家用全宽
        shared_intermediate_size = int(intermediate_size * shared_expert_ratio)  # Shared专家用半宽
        
        # Thinker 参数量（SiFu Block）
        thinker_params_per_layer = (
            hidden_size * sifu_size * 4 +  # 投影层 (input_proj + output_proj)
            sifu_size * sifu_size +         # edge_weights
            sifu_size * 3 +                 # edge_bias, node_bias_base, etc.
            512 * sifu_size +               # position_embed (假设max_pos=512)
            hidden_size * hidden_size * 4   # 基础MLP/FFN (简化)
        )
        
        if use_moe:
            # DeepSeek式 Shared Expert MoE 参数量计算
            
            # 1. Router: hidden_size -> num_experts
            router_params = hidden_size * num_experts
            
            # 2. Routed Experts (稀疏激活)
            # 每个Expert: SwiGLU FFN = gate_proj + up_proj + down_proj
            # gate_proj: hidden_size -> moe_intermediate_size
            # up_proj: hidden_size -> moe_intermediate_size  
            # down_proj: moe_intermediate_size -> hidden_size
            params_per_routed_expert = (
                hidden_size * moe_intermediate_size * 2 +  # gate_proj + up_proj
                moe_intermediate_size * hidden_size         # down_proj
            )
            routed_experts_params = params_per_routed_expert * num_experts
            
            # 3. Shared Expert (常驻，半宽)
            if use_shared_expert:
                params_per_shared_expert = (
                    hidden_size * shared_intermediate_size * 2 +  # gate_proj + up_proj (半宽)
                    shared_intermediate_size * hidden_size          # down_proj (半宽)
                )
                shared_expert_params = params_per_shared_expert
            else:
                shared_expert_params = 0
            
            # 4. shared_gate: 1个可学习标量
            shared_gate_params = 1 if use_shared_expert else 0
            
            # 总MoE参数量
            moe_params = router_params + routed_experts_params + shared_expert_params + shared_gate_params
            
            # 替换基础MLP为MoE
            thinker_params_per_layer = (
                thinker_params_per_layer - 
                hidden_size * hidden_size * 4 +  # 移除基础MLP
                moe_params                      # 添加MoE
            )
        
        thinker_total = thinker_params_per_layer * num_layers
        
        # Talker 参数量 (类似结构)
        talker_params_per_layer = thinker_params_per_layer
        talker_total = talker_params_per_layer * num_talker_layers
        
        # 其他组件
        embedding_params = 6400 * hidden_size  # tokenizer vocab (实际6400)
        audio_proj_params = 768 * hidden_size * 2  # 音频投影
        vision_proj_params = 1152 * hidden_size * 2  # 视觉投影
        
        total_params = (
            thinker_total +
            talker_total +
            embedding_params +
            audio_proj_params +
            vision_proj_params +
            hidden_size * 32000 * 2  # lm_head (如果tie_word_embeddings=False)
        )
        
        return {
            'thinker_m': round(thinker_total / 1e6, 2),
            'talker_m': round(talker_total / 1e6, 2),
            'embedding_m': round(embedding_params / 1e6, 2),
            'total_m': round(total_params / 1e6, 2),
            'total_approx': f"{round(total_params / 1e6, 0):.0f}M",
            # 新增：MoE详细信息
            'moe_detail': {
                'num_experts': num_experts if use_moe else 0,
                'num_experts_per_tok': num_experts_per_tok if use_moe else 0,
                'use_shared_expert': use_shared_expert,
                'shared_expert_ratio': shared_expert_ratio if use_moe else 0,
                'moe_params_m': round(moe_params / 1e6, 2) if use_moe else 0
            } if use_moe else None
        }
    
    if training_type and training_type in TRAINING_CONFIGS:
        config = TRAINING_CONFIGS[training_type]
        params_info = estimate_params(config)
        
        return jsonify({
            'success': True,
            'data': {
                'training_type': training_type,
                'description': config.get('description', ''),
                'model_type': 'CTM v4.1 MoE' if 'ctm_v41' in training_type or 'bri_ctm_pi_a2a_moe' in training_type else ('CTM PI MoE' if 'ctm_pi' in training_type else ('BriLLM SiFu' if 'brillm' in training_type else 'Transformer')),
                'architecture': {
                    'hidden_size': config.get('hidden_size', '768'),
                    'num_thinker_layers': config.get('num_hidden_layers', '8'),
                    'num_talker_layers': config.get('num_talker_hidden_layers', '4'),
                    'sifu_hidden_size': config.get('sifu_hidden_size', '64'),
                    'use_moe': config.get('use_moe', False),
                    # 新增：DeepSeek式 Shared Expert MoE 详细配置
                    'moe_config': {
                        'num_experts': config.get('num_experts', 8) if config.get('use_moe') else 0,
                        'num_experts_per_tok': config.get('num_experts_per_tok', 2) if config.get('use_moe') else 0,
                        'use_shared_expert': config.get('use_shared_expert', True) if config.get('use_moe') else False,
                        'shared_expert_ratio': config.get('shared_expert_ratio', 0.5) if config.get('use_moe') else 0
                    } if config.get('use_moe') else None
                },
                'training_config': {
                    'batch_size': config.get('batch_size', '?'),
                    'accumulation_steps': config.get('accumulation_steps', '?'),
                    'effective_batch_size': int(config.get('batch_size', 1)) * int(config.get('accumulation_steps', 1)),
                    'learning_rate': config.get('learning_rate', '?'),
                    'epochs': config.get('epochs', '?'),
                    'warmup_steps': config.get('warmup_steps', 0),  # PLUS版特有
                    'mode': config.get('mode', 'all')
                },
                'optimization': {
                    'cpu_offload': config.get('cpu_offload', False),
                    'use_deepspeed': config.get('use_deepspeed', False),
                    'use_sifu_regularization': config.get('use_sifu_regularization', False),
                    'use_compile': False  # 默认关闭
                },
                # 🚀 PLUS 版本特有配置
                'inference': {
                    'use_sifu_cache_inference': config.get('use_sifu_cache_inference', False),
                    'vectorized_audio_inject': config.get('vectorized_audio_inject', False)
                } if 'plus' in training_type.lower() or 'moe_plus' in training_type.lower() else None,
                **params_info
            }
        })
    else:
        # 返回所有类型的汇总
        all_configs = []
        for type_id, config in TRAINING_CONFIGS.items():
            params_info = estimate_params(config)
            all_configs.append({
                'type_id': type_id,
                **params_info,
                'use_moe': config.get('use_moe', False),
                'cpu_offload': config.get('cpu_offload', False),
                'use_deepspeed': config.get('use_deepspeed', False)
            })
        
        return jsonify({
            'success': True,
            'data': {
                'total_types': len(all_configs),
                'configs': all_configs,
                'summary': {
                    'min_params': min(c['total_m'] for c in all_configs),
                    'max_params': max(c['total_m'] for c in all_configs),
                    'types_with_moe': sum(1 for c in all_configs if c['use_moe']),
                    'types_with_cpu_offload': sum(1 for c in all_configs if c['cpu_offload']),
                    'types_with_deepspeed': sum(1 for c in all_configs if c['use_deepspeed'])
                }
            }
        })

@app.route('/api/training/stop', methods=['POST'])
def stop_training():
    """
    安全停止训练 - 只停止指定类型
    
    修复: 添加完整的异常处理，确保始终返回JSON
    """
    try:
        training_type = request.json.get('type', 'all') if request.is_json else 'all'
        
        if training_type == 'all':
            # 停止所有训练进程（更精确的匹配）
            run_command("pkill -f 'python.*train_sft' || true")
        else:
            # 只停止特定类型的训练
            config = TRAINING_CONFIGS.get(training_type)
            if config:
                # 从命令中提取关键特征来精确匹配
                cmd_pattern = config.get('command', '')
                if 'bri_ctm_pi_a2a_moe' in training_type.lower() or 'ctm_v41' in training_type.lower():
                    run_command("pkill -f 'train_sft_ctm_bri_llm_omni_v41' || true")
                elif 'brillm' in training_type.lower():
                    run_command("pkill -f 'train_sft_bri_llm' || true")
                elif 't2a' in training_type.lower():
                    run_command("pkill -f 'train_sft_omni.*t2a' || true")
                else:
                    run_command("pkill -f 'train_sft_omni' || true")
        
        # 修复: 等待端口释放 (避免EADDRINUSE错误)
        import time
        time.sleep(2)
        
        # 强制清理可能残留的僵尸进程
        run_command("pkill -9 -f 'torchrun.*train_sft' 2>/dev/null || true")
        time.sleep(1)
        
        return jsonify({'success': True, 'message': f'Training [{training_type}] stopped'})
    
    except Exception as e:
        return jsonify({
            'success': False, 
            'error': f'Stop training failed: {str(e)[:200]}'
        }), 500

def parse_gpu_info(raw):
    try:
        lines = raw.strip().split('\n')
        if not lines: return None
        parts = [p.strip() for p in lines[0].split(',')]
        if len(parts) >= 7:
            return {
                'name': parts[0], 'temperature': int(parts[1].split()[0]),
                'utilization': int(parts[2].split()[0]), 'memory_used': int(parts[3].split()[0]),
                'memory_total': int(parts[4].split()[0]), 'power_draw': float(parts[5].split()[0]),
                'power_limit': float(parts[6].split()[0])
            }
    except: pass
    return None

def parse_latest_log(log_content):
    try:
        lines = log_content.strip().split('\n')
        for line in reversed(lines):
            if 'Epoch:' in line: return parse_log_line(line)
    except: pass
    return None

def parse_log_line(log_line):
    try:
        # 修复#2: 支持 BriLLM 日志格式 [BriLLM-O] 前缀
        line = log_line.strip()
        if '[BriLLM-O]' in line:
            line = line.split('[BriLLM-O]')[-1].strip()
        
        parts = line.split(',')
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

@app.route('/api/resources', methods=['GET'])
def get_training_resources():
    """获取训练程序的算力资源消耗"""
    
    # 修复#12: 添加资源数据缓存（3秒），避免频繁执行子进程
    cache_key = 'resources'
    if cache_key in cache and time.time() - cache[cache_key].get('timestamp', 0) < 3:  # 3秒缓存
        return jsonify({'success': True, 'data': cache[cache_key]['data'], 'cached': True})
    
    try:
        import re
        
        # 1. 获取训练进程列表
        cmd = "ps aux | grep -E 'train_sft_bri_llm|torchrun.*train_sft' | grep -v grep"
        stdout, code = run_command(cmd)
        
        processes = []
        total_cpu_pct = 0
        total_rss_mb = 0
        total_vsz_mb = 0
        total_cpu_time = 0
        total_threads = 0
        
        if code == 0 and stdout:
            for line in stdout.split('\n'):
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 11:
                        pid = int(parts[1])
                        cpu_pct = float(parts[2])
                        mem_pct = float(parts[3])
                        vsz_mb = int(parts[4]) / 1024
                        rss_mb = int(parts[5]) / 1024
                        
                        # 获取CPU时间
                        cpu_time_cmd = f"cat /proc/{pid}/stat 2>/dev/null | awk '{{print $14+$15}}' | xargs -I{{}} python3 -c 'print(float(\"{{}}\")/100)'"
                        cpu_time_out, _ = run_command(cpu_time_cmd)
                        cpu_sec = float(cpu_time_out) if cpu_time_out else 0
                        
                        # 获取线程数
                        threads_cmd = f"cat /proc/{pid}/status 2>/dev/null | grep Threads | awk '{{print $2}}'"
                        threads_out, _ = run_command(threads_cmd)
                        threads = int(threads_out) if threads_out else 0
                        
                        processes.append({
                            'pid': pid,
                            'cpu_pct': round(cpu_pct, 1),
                            'mem_pct': round(mem_pct, 1),
                            'rss_mb': round(rss_mb, 1),
                            'vsz_mb': round(vsz_mb, 1),
                            'cpu_seconds': round(cpu_sec, 1),
                            'threads': threads,
                            'cmd': ' '.join(parts[10:])[:60]
                        })
                        
                        total_cpu_pct += cpu_pct
                        total_rss_mb += rss_mb
                        total_vsz_mb += vsz_mb
                        total_cpu_time += cpu_sec
                        total_threads += threads
        
        # 2. GPU信息
        gpu_info = {}
        gpu_cmd = "nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit --format=csv,noheader"
        gpu_out, gpu_code = run_command(gpu_cmd)
        
        if gpu_code == 0 and gpu_out:
            parts = [p.strip().replace(' MiB', '').replace(' MB', '') for p in gpu_out.split(',')]
            if len(parts) >= 9:
                gpu_info = {
                    'name': parts[0],
                    'memory_total_mb': int(parts[1]),
                    'memory_used_mb': int(parts[2]),
                    'memory_free_mb': int(parts[3]),
                    'gpu_util_pct': int(parts[4].replace('%', '')),
                    'mem_util_pct': int(parts[5].replace('%', '')),
                    'temperature_c': int(parts[6]),
                    'power_w': float(parts[7].replace(' W', '')),
                    'power_limit_w': float(parts[8].replace(' W', ''))
                }
        
        # 3. 训练进程GPU显存分配
        training_pids = set(p['pid'] for p in processes)
        gpu_processes = []
        gpu_mem_cmd = "nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits"
        gpu_mem_out, _ = run_command(gpu_mem_cmd)
        
        if gpu_mem_out:
            for line in gpu_mem_out.split('\n'):
                if line.strip():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 2:
                        pid = int(parts[0])
                        if pid in training_pids:
                            gpu_processes.append({
                                'pid': pid,
                                'gpu_memory_mb': int(parts[1]) if parts[1] != 'N/A' else 0
                            })
        
        training_gpu_mem = sum(p['gpu_memory_mb'] for p in gpu_processes)
        
        # 4. 计算汇总数据
        runtime_hours = max((p['cpu_seconds'] for p in processes), default=0) / 3600 if processes else 0
        avg_cpu_pct = total_cpu_pct / len(processes) if processes else 0
        cpu_core_hours = total_cpu_time / 3600
        mem_gb_used = total_rss_mb / 1024
        
        # ===== 新版多硬件功耗计算 =====
        gpu_power_w = gpu_info.get('power_w', 75)  # GPU实际功耗 (从nvidia-smi获取)
        
        # 调用新的硬件功耗计算函数
        power_breakdown = calculate_hardware_power(
            cpu_util_pct=total_cpu_pct,
            gpu_power_w=gpu_power_w,
            memory_gb_used=mem_gb_used
        )
        
        # 使用墙插总功耗计算能耗（更准确）
        total_wall_power_w = power_breakdown['summary']['wall_power_w']
        
        # 计算能耗和RMB成本
        energy_cost = calculate_energy_cost(
            power_w=total_wall_power_w,
            runtime_hours=runtime_hours
        )
        
        # 各组件独立能耗计算
        energy_cpu_kwh = (power_breakdown['cpu']['power_w'] * runtime_hours) / 1000
        energy_gpu_kwh = (gpu_power_w * runtime_hours) / 1000
        energy_mem_kwh = (power_breakdown['memory']['power_w'] * runtime_hours) / 1000
        energy_storage_kwh = (power_breakdown['storage']['power_w'] * runtime_hours) / 1000
        energy_other_kwh = (power_breakdown['other']['power_w'] * runtime_hours) / 1000
        energy_psu_loss_kwh = power_breakdown['summary']['psu_loss_w'] * runtime_hours / 1000
        
        mem_gb_hour = mem_gb_used * runtime_hours
        
        result = {
            'success': True,
            'data': {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'process_count': len(processes),
                'processes': processes,
                
                # CPU汇总
                'cpu': {
                    'total_cpu_pct': round(total_cpu_pct, 1),
                    'avg_cpu_pct_per_process': round(avg_cpu_pct, 1),
                    'total_cpu_seconds': round(total_cpu_time, 1),
                    'cpu_core_hours': round(cpu_core_hours, 2),
                    'total_threads': total_threads,
                    'formatted_cpu_time': format_time(total_cpu_time)
                },
                
                # 内存汇总
                'memory': {
                    'total_rss_mb': round(total_rss_mb, 1),
                    'total_rss_gb': round(total_rss_mb / 1024, 2),
                    'total_vsz_mb': round(total_vsz_mb, 1),
                    'total_vsz_gb': round(total_vsz_mb / 1024, 2),
                    'max_rss_mb': round(max((p['rss_mb'] for p in processes), default=0), 1),
                    'avg_rss_mb': round(total_rss_mb / len(processes), 1) if processes else 0,
                    'mem_gb_hour': round(mem_gb_hour, 2)
                },
                
                # GPU信息
                'gpu': {
                    **gpu_info,
                    'training_gpu_processes': gpu_processes,
                    'training_gpu_memory_mb': training_gpu_mem,
                    'training_gpu_memory_gb': round(training_gpu_mem / 1024, 2)
                },
                
                # ===== 多硬件功耗详情 (新版) =====
                'power_breakdown': power_breakdown,
                
                # 能耗成本明细 (RMB)
                'energy_cost': {
                    **energy_cost,
                    # 各组件能耗占比
                    'breakdown_by_component': {
                        'cpu_kwh': round(energy_cpu_kwh, 4),
                        'gpu_kwh': round(energy_gpu_kwh, 4),
                        'memory_kwh': round(energy_mem_kwh, 4),
                        'storage_kwh': round(energy_storage_kwh, 4),
                        'other_hw_kwh': round(energy_other_kwh, 4),
                        'psu_loss_kwh': round(energy_psu_loss_kwh, 4)
                    },
                    # 占比百分比
                    'percentage': {
                        'cpu_pct': round(energy_cpu_kwh / energy_cost['energy_kwh'] * 100, 1) if energy_cost['energy_kwh'] > 0 else 0,
                        'gpu_pct': round(energy_gpu_kwh / energy_cost['energy_kwh'] * 100, 1) if energy_cost['energy_kwh'] > 0 else 0,
                        'memory_pct': round(energy_mem_kwh / energy_cost['energy_kwh'] * 100, 1) if energy_cost['energy_kwh'] > 0 else 0,
                        'other_pct': round((energy_storage_kwh + energy_other_kwh + energy_psu_loss_kwh) / energy_cost['energy_kwh'] * 100, 1) if energy_cost['energy_kwh'] > 0 else 0
                    }
                },
                
                # 总算力消耗 (保持向后兼容)
                'summary': {
                    'runtime_hours': round(runtime_hours, 2),
                    'runtime_formatted': format_time(max((p['cpu_seconds'] for p in processes), default=0)) if processes else "N/A",
                    'energy_kwh': energy_cost['energy_kwh'],  # 使用新计算的值
                    'total_power_w': total_wall_power_w,     # 总功耗 (W)
                    'estimated_cost_rmb': energy_cost['cost_rmb'],  # RMB成本
                    'estimated_cost_usd': round(energy_cost['cost_rmb'] / 7.2, 2) if energy_cost['cost_rmb'] > 0 else 0  # USD参考
                }
            }
        }
        
        # 修复#12: 写入缓存
        cache[cache_key] = {'data': result, 'timestamp': time.time()}
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

def format_time(seconds):
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f}分钟"
    elif seconds < 86400:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}小时{m}分钟"
    else:
        d = int(seconds // 86400)
        h = int((seconds % 86400) // 3600)
        return f"{d}天{h}小时"

# ========== 实时推送API (Long Polling) ==========
@app.route('/api/realtime', methods=['GET'])
def realtime_data():
    """
    长轮询API - 优化版: 使用os.stat替代子进程，延迟从1.5s降至0.2s
    
    优化点:
    - B1: os.stat() 替代 wc -l + tail + grep (3个子进程→0-1个)
    - B1: 自适应 sleep (0.1/0.2/0.5s) 替代固定 sleep(1s)
    - B12: timeout 默认 15s (原30s)
    - B4: CACHE_DURATION 已定义
    """
    import os
    
    training_type = request.args.get('type', 't2a')
    known_lines = request.args.get('known_lines', '0', type=int)
    known_step = request.args.get('known_step', '0', type=int)
    timeout = min(request.args.get('timeout', 15, type=int), 30)  # 默认15s, 最大30s
    
    config = TRAINING_CONFIGS.get(training_type)
    log_file = config['log_file'] if config else LOG_FILE
    
    start_time = time.time()
    
    # 初始检查：获取文件当前状态 (纯Python，0子进程)
    try:
        stat = os.stat(log_file)
        last_mtime = stat.st_mtime_ns
        last_size = stat.st_size
    except FileNotFoundError:
        last_mtime = 0
        last_size = 0
        log_exists = False
    else:
        log_exists = True
    
    while True:
        # 超时检查
        elapsed = time.time() - start_time
        if elapsed > timeout:
            return jsonify({'success': True, 'has_new_data': False, 'reason': 'timeout'})
        
        # ====== 1. 快速检查: 文件是否变化 (os.stat, 0 子进程) ======
        if log_exists:
            try:
                current_stat = os.stat(log_file)
                current_mtime = current_stat.st_mtime_ns
                current_size = current_stat.st_size
                
                file_changed = (current_mtime != last_mtime or current_size != last_size)
            except FileNotFoundError:
                file_changed = False
                current_mtime = current_size = 0
                log_exists = False
        else:
            # 文件不存在，尝试重新检测
            try:
                current_stat = os.stat(log_file)
                current_mtime = current_stat.st_mtime_ns
                current_size = current_stat.st_size
                last_mtime = current_mtime
                last_size = current_size
                log_exists = True
                file_changed = False
            except FileNotFoundError:
                file_changed = False
        
        # ====== 2. 文件变化了 → 读取新内容 (仅1个子进程) ======
        if file_changed and log_exists:
            # 只在确认变化后才调用tail (1个子进程而非原来的3个)
            cmd_new_log = f"tail -{min((current_size // 100) + 20, 200)} {log_file} 2>/dev/null"
            stdout, _ = run_command(cmd_new_log, timeout=3)
            
            new_lines_count = stdout.count('\n') if stdout else 0
            
            if new_lines_count > 0:
                progress_data = None
                
                # 从刚拿到的stdout解析进度 (不再额外grep!)
                for line in reversed(stdout.split('\n')):
                    if 'Epoch:' in line:
                        progress_data = parse_latest_log(line)
                        if progress_data:
                            import re
                            step_match = re.search(r'\((\d+)/(\d+)\)', line)
                            if step_match:
                                current_step = int(step_match.group(1))
                                known_step_int = int(known_step) if known_step else 0
                                if current_step > known_step_int:
                                    progress_data['is_new'] = True
                                    progress_data['current_step'] = current_step
                        break
                
                last_mtime = current_mtime
                last_size = current_size
                
                return jsonify({
                    'success': True,
                    'has_new_data': True,
                    'data_type': 'log_update',
                    'new_lines_count': new_lines_count,
                    'total_lines': str(current_size),
                    'log': {
                        'content': stdout or '',
                        'lines': (stdout or '').split('\n'),
                        'latest': parse_latest_log(stdout) if stdout else None,
                        'log_file': log_file
                    },
                    'progress': progress_data,
                    'timestamp': datetime.now().strftime('%H:%M:%S.%f')[:-3]
                })
        
        # ====== 3. 自适应睡眠 (优化前: 固定1秒) ======
        # 前3秒内: 100ms检查 (快速响应)
        # 3-10秒: 200ms
        # 10秒+: 500ms (降低CPU占用)
        elapsed = time.time() - start_time
        if elapsed < 3:
            time.sleep(0.1)
        elif elapsed < 10:
            time.sleep(0.2)
        else:
            time.sleep(0.5)

if __name__ == '__main__':
    # 修复#3: 加载图表历史数据
    load_chart_history()
    
    print("\n" + "=" * 60)
    print("🚀 MiniMind-O 监控后端 v6 (多硬件功耗 + RMB成本)")
    print("=" * 60)
    print(f"  - API地址: http://0.0.0.0:5000")
    print(f"  - 项目目录: {PROJECT_DIR}")
    print(f"  - 支持训练类型: {len(TRAINING_CONFIGS)} 种")
    print(f"  - 实时推送: 长轮询模式 (零延迟)")
    print(f"  - 能耗计算: 多硬件模型 (CPU/GPU/内存/硬盘)")
    print(f"  - 成本单位: RMB (¥{ENERGY_CONFIG['electricity_price_rmb']}/kWh)")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
