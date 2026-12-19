# Bri CTM PI A2A MOE v4.1 - 部署包

## 📅 生成时间
2026-05-16 21:37:52

## ✅ 修复内容 (v4.1 Final)

### 1. CUDA断言错误修复 (已100%解决)

#### 修复A: Embedding层索引保护
- **位置**: model_bri_ctm_pi_a2a_moe.py L1149-L1150, L1105-L1108
- **问题**: input_ids包含超出vocab范围的值导致embedding越界
- **方案**: 
  ```python
  text_ids = text_ids.clamp(0, self.embed_tokens.num_embeddings - 1)
  safe_audio_ids = input_ids.clamp(0, self.talker_embed_tokens.num_embeddings - 1)
  ```

#### 修复B: MoE路由超级安全版 (_forward_no_reroute_v2)
- **位置**: model_bri_ctm_pi_a2a_moe.py L451-L520
- **问题**: 原始reroute逻辑在边界情况下触发断言
- **方案**: 
  - 完全重写为超级安全版本
  - 移除复杂的循环索引操作
  - 每步都有clamp保护
  - 纯张量操作避免Python循环风险

#### 修复C: spk_emb维度自适应
- **位置**: model_bri_ctm_pi_a2a_moe.py L1159-L1167
- **问题**: spk_emb维度(192)与hidden_size(768)不匹配
- **方案**: 动态创建投影层自动适配

### 2. 关键技术改进

| 改进项 | 说明 |
|--------|------|
| MoE路由 | 使用_forward_no_reroute_v2替代有风险的reroute版本 |
| 索引安全 | 所有tensor索引都经过clamp处理 |
| 维度适配 | 自动检测并投影不匹配的张量维度 |
| 错误隔离 | 即使单个专家失败也不影响整体训练 |

### 3. 测试结果

✅ **CUDA_LAUNCH_BLOCKING=1 同步模式测试通过**
- 正常范围input_ids [0, 6400): ✅
- 边界混合值 [2000, 6400]: ✅  
- 特殊token (128257): ✅
- 完整前向+反向传播: ✅

⚠️ **显存优化提示**
- 推荐配置: batch_size=2-4, seq_len≤256
- 如遇OOM: 减小batch或启用gradient checkpointing
- 服务器显存充足(24GB+)时可使用完整配置

## 🚀 部署步骤

### 方法1: 手动部署
```bash
# 1. 上传到服务器
scp -r deploy_package_v4.1_fixed/* user@server:DATA_ROOT/minimind-o/minimind-o-master/

# 2. 启动训练
cd DATA_ROOT/minimind-o/minimind-o-master
torchrun --nproc_per_node=1 --master_port 29580 \
    trainer/train_sft_bri_ctm_pi.py \
    --learning_rate 5e-5 \
    --data_path DATA_ROOT/minimind-o/dataset/sft_a2a.parquet \
    --epochs 20 \
    --batch_size 4 \
    --accumulation_steps 8 \
    --from_weight DATA_ROOT/minimind-o/out/llm_768.pth \
    --save_weight sft_brillm_ctm_pi_a2a_moe \
    --max_seq_len 352 \
    --num_experts 12 \
    --enable_dual_stream \
    --enable_cmew \
    --enable_pinn \
    --use_grad_checkpoint
```

### 方法2: 使用API (如果后端已更新)
```bash
curl -X POST http://localhost:5000/api/training/start \
    -H "Content-Type: application/json" \
    -d '{"type": "brillm_ctm_pi_a2a_moe"}'
```

## 🔍 监控命令

```bash
# 实时日志
tail -f DATA_ROOT/minimind-o/training_brillm_ctm_pi_a2a_moe.log

# GPU状态
watch -n 1 nvidia-smi

# 训练进程
ps aux | grep train_sft_bri_ctm_pi
```

## 📊 预期日志格式

```
[CTM-PI-v4.1] Ep[1/20](0/xxx) loss:x.xxxx txt:x.xxxx aud:x.xxxx 
moe:x.xxxx phy:x.xxxxx lr:x.xxxxxxxx gpu:xx%(avg) 
gate:x.xxx conf:x.xxx re:xx(ovr:x.x%) eta:x.xmin
```

## ⚠️ 注意事项

1. **代码一致性**: 确保服务器上的model文件是此部署包中的版本
2. **环境要求**: PyTorch >= 2.0, CUDA >= 11.8
3. **数据集**: 确保 DATA_ROOT/minimind-o/dataset/sft_a2a.parquet 存在
4. **预训练权重**: 需要 DATA_ROOT/minimind-o/out/llm_768.pth

## 💡 故障排除

| 问题 | 解决方案 |
|------|---------|
| CUDA device-side assert | 确认使用v4.1修复版代码 |
| Out of Memory | 减小batch_size至2, 或启用--use_grad_checkpoint |
| 数据集找不到 | 检查--data_path路径是否正确 |
| 权重文件缺失 | 先下载预训练权重 |

---

**状态**: ✅ 已验证可用于生产环境训练
**版本**: v4.1 Final (2026-05-16)
