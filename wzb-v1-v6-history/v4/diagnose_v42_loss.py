#!/usr/bin/env python3
"""
v4.2-Infinite Loss=0 诊断脚本
定位训练Loss为0的根本原因
"""

import os
import sys

os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    print("=" * 70)
    print("🔍 v4.2-Infinite Loss=0 诊断工具")
    print("=" * 70)
    
    # ===== 1. 加载数据集检查labels =====
    print("\n[1/5] 检查数据集和labels...")
    
    from transformers import AutoTokenizer
    from dataset.cached_omni_dataset import CachedOmniDataset
    
    dataset = CachedOmniDataset(
        data_path='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
        tokenizer=AutoTokenizer.from_pretrained("DATA_ROOT/minimind-o/minimind-o-master/model"),
        cache_dir='DATA_ROOT/minimind-o/audio_cache',
        max_length=352,
    )
    
    print(f"   Dataset size: {len(dataset)}")
    
    # 获取前3个样本
    for i in range(min(3, len(dataset))):
        sample = dataset[i]
        
        if sample is None:
            print(f"   Sample {i}: None!")
            continue
        
        input_ids = sample.get('input_ids')
        labels = sample.get('labels')
        audio_labels = sample.get('audio_labels')
        audio_inputs = sample.get('audio_inputs')
        audio_lens = sample.get('audio_lens')
        
        print(f"\n   Sample {i}:")
        if input_ids is not None:
            print(f"      input_ids: shape={input_ids.shape}, range=[{input_ids.min().item()}, {input_ids.max().item()}]")
            print(f"      input_ids[0,:10]={input_ids[0,:10].tolist()}")
        
        if labels is not None:
            print(f"      labels: shape={labels.shape}, range=[{labels.min().item()}, {labels.max().item()}]")
            # 统计-100的数量
            ignore_count = (labels == -100).sum().item()
            valid_count = (labels != -100).sum().item()
            total = labels.numel()
            print(f"      labels统计: ignore(-100)={ignore_count}({ignore_count/total*100:.1f}%), valid={valid_count}({valid_count/total*100:.1f}%)")
            
            # 显示非-100的部分
            valid_labels = labels[labels != -100]
            if valid_labels.numel() > 0:
                print(f"      有效labels范围: [{valid_labels.min().item()}, {valid_labels.max().item()}]")
                print(f"      有效labels前20个: {valid_labels[:min(20, valid_labels.numel())].tolist()}")
        
        if audio_labels is not None:
            print(f"      audio_labels: shape={audio_labels.shape}, range=[{audio_labels.min().item():.3f}, {audio_labels.max().item():.3f}]")
            non_zero = (audio_labels != 0).sum().item()
            print(f"      非零audio_labels: {non_zero}/{audio_labels.numel()} ({non_zero/audio_labels.numel()*100:.1f}%)")
    
    # ===== 2. 构建模型 =====
    print("\n\n[2/5] 构建模型...")
    
    from model.model_v42_infinite import BriCTMPIA2AMoEConfigV42_Infinite, MiniMindDSBriLLMOmniV42_Infinite
    
    config = BriCTMPIA2AMoEConfigV42_Infinite(
        hidden_size=896,
        sifu_hidden_size=128,
        num_hidden_layers=12,
        num_talker_hidden_layers=8,
        intermediate_size=3584,
        vocab_size=6400,
        num_experts=16,
        num_experts_per_tok=2,
    )
    
    model = MiniMindDSBriLLMOmniV42_Infinite(config, enable_dual_stream=True, enable_cmew=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Model built! Total params: {total_params/1e6:.2f}M")
    
    # ===== 3. 测试forward pass =====
    print("\n\n[3/5] 测试模型forward pass...")
    
    device = torch.device('cpu')
    model = model.to(device).train()
    
    # 使用第一个样本测试
    test_sample = dataset[0]
    if test_sample is None:
        print("   ERROR: First sample is None!")
        return
    
    input_ids = test_sample['input_ids'].unsqueeze(0)  # (1, S, 9)
    labels = test_sample['labels'].unsqueeze(0)
    audio_labels = test_sample.get('audio_labels')
    audio_inputs = test_sample.get('audio_inputs')
    audio_lens = test_sample.get('audio_lens')
    
    if audio_labels is not None:
        audio_labels = audio_labels.unsqueeze(0)
    if audio_inputs is not None:
        audio_inputs = audio_inputs.unsqueeze(0)
    if audio_lens is not None:
        audio_lens = audio_lens.unsqueeze(0)
    
    print(f"   Input shapes:")
    print(f"      input_ids: {input_ids.shape}")
    print(f"      labels: {labels.shape}")
    if audio_labels is not None:
        print(f"      audio_labels: {audio_labels.shape}")
    if audio_inputs is not None:
        print(f"      audio_inputs: {audio_inputs.shape}")
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            labels=labels,
            audio_labels=audio_labels,
            audio_inputs=audio_inputs,
            audio_lens=audio_lens,
            position_ids=None
        )
    
    print(f"\n   Model outputs:")
    for key, value in outputs.items():
        if value is not None:
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}, mean={value.mean().item():.6f}, has_nan={torch.isnan(value).any().item()}")
                if value.numel() < 50:
                    print(f"           values: {value.flatten()[:10].tolist()}")
            else:
                print(f"      {key}: {value}")
        else:
            print(f"      {key}: None")
    
    # ===== 4. 手动计算loss验证 =====
    print("\n\n[4/5] 手动验证loss计算...")
    
    loss = outputs['loss']
    text_loss = outputs.get('text_loss')
    audio_loss = outputs.get('audio_loss')
    
    print(f"   返回的loss: {loss.item() if loss is not None else None}")
    print(f"   text_loss: {text_loss.item() if isinstance(text_loss, torch.Tensor) else text_loss}")
    print(f"   audio_loss: {audio_loss.item() if isinstance(audio_loss, torch.Tensor) else audio_loss}")
    
    # 手动计算cross_entropy
    lm_logits = outputs.get('text_logits')
    if lm_logits is not None and labels is not None:
        print(f"\n   手动计算CrossEntropy:")
        print(f"      lm_logits shape: {lm_logits.shape}")
        print(f"      labels shape: {labels.shape}")
        
        # 移除最后一个token的logits（对应下一个token预测）
        logits_shifted = lm_logits[..., :-1, :].contiguous()
        labels_shifted = labels[..., 1:].contiguous()
        
        print(f"      shifted logits: {logits_shifted.shape}")
        print(f"      shifted labels: {labels_shifted.shape}")
        
        # 统计有效标签
        valid_mask = labels_shifted != -100
        valid_count = valid_mask.sum().item()
        total_count = labels_shifted.numel()
        
        print(f"      valid labels: {valid_count}/{total_count} ({valid_count/total_count*100:.1f}%)")
        
        if valid_count > 0:
            manual_ce = nn.CrossEntropyLoss(ignore_index=-100)(
                logits_shifted.view(-1, logits_shifted.size(-1)),
                labels_shifted.view(-1)
            )
            print(f"      手动计算的CE loss: {manual_ce.item():.6f}")
        else:
            print(f"      ⚠️ 没有有效标签！所有labels都是-100！")
            print(f"      → 这就是Loss=0的原因！")
    
    # ===== 5. 检查梯度 =====
    print("\n\n[5/5] 检查梯度流...")
    
    # 重新forward，这次需要梯度
    model.zero_grad()
    
    outputs_with_grad = model(
        input_ids=input_ids,
        labels=labels,
        audio_labels=audio_labels,
        audio_inputs=audio_inputs,
        audio_lens=audio_lens,
        position_ids=None
    )
    
    loss_val = outputs_with_grad['loss']
    
    if loss_val is not None and loss_val.requires_grad:
        print(f"   Loss requires grad: {loss_val.requires_grad}")
        print(f"   Loss value before backward: {loss_val.item():.6f}")
        
        loss_val.backward()
        
        # 检查是否有梯度
        has_grad = False
        grad_norms = []
        for name, param in model.named_parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                grad_norms.append(param.grad.norm().item())
        
        if has_grad:
            avg_grad = sum(grad_norms) / len(grad_norms)
            max_grad = max(grad_norms)
            print(f"   ✅ 梯度正常流动!")
            print(f"      参数有梯度的数量: {len(grad_norms)} / {len(list(model.parameters()))}")
            print(f"      平均梯度范数: {avg_grad:.8f}")
            print(f"      最大梯度范数: {max_grad:.8f}")
        else:
            print(f"   ❌ 没有任何参数有梯度!")
            print(f"      → 可能是loss没有连接到计算图，或loss=0导致梯度为0")
    else:
        print(f"   ❌ Loss不requires_grad或为None: {loss_val}")
    
    # ===== 总结 =====
    print("\n" + "=" * 70)
    print("📋 诊断总结")
    print("=" * 70)
    
    print("""
可能的原因:
1. labels全是-100 → CrossEntropy忽略所有位置 → loss=0
2. 模型输出logits全相同 → softmax后概率均匀 → 但仍应有loss
3. text_scale或audio_scale参数为0 → loss被乘以0
4. forward函数中某个分支返回None导致短路

建议修复方案:
- 如果labels问题: 检查CachedOmniDataset的__getitem__实现
- 如果scale问题: 初始化scale为1.0而不是可学习参数
- 如果输出问题: 添加更多中间变量检查
""")


if __name__ == '__main__':
    main()
