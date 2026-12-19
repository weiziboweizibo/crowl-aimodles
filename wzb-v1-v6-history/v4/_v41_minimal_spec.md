# v4.1 最小忠实规格（对照实验用）— 抽取报告

> 抽取自 `legacy/WZB-MODLE/CTM_BriLLM_Deep_Fusion_v4.1.md`（UTF-8 实为 **5482 行 / 224,643 B**，非 4668 行），
> 并用真实实现 `minimind-o-master/deploy_package_v4.1_fixed/model/model_bri_ctm_pi_a2a_moe.py`（1324 行）与
> `minimind-o-master/model/model_ctm_bri_llm_omni_v41.py` 交叉校验。行号均指 v4.1 文档。

## 0. 首要结论（影响整个实验设计，务必先读）

1. **v4.1 里没有 CTM。** 全文没有 tick 迭代、没有 neuron 膜电位、没有 spike、没有 Kuramoto 同步。
   v4.1 的 "CTM" = **Dual-Stream (DS)**：一条语义流 SiFu + 一条**时间上下文流**，后者用**一阶线性 ODE 解析解**（无迭代）。
   真实代码 L244-268 明确注释：`解析解, 无迭代, O(n) 复杂度`；代码里也**没有 self-attention**（只有 MoE gate 的 softmax）。
2. **也没有 BriLLM 论文意义上的图拓扑/广播工作区/无限上下文。** v4.1 的 "BriLLM" = SiFu 全连接 **edge_weights 矩阵乘**（每层一个 D×D），
   节点 = token 位置（代码注释即"节点: 每个 token 位置"，v4 文档 L780-782：完全连接图）。
3. 因此做 "Transformer vs BriLLM vs CTM vs BriLLM+CTM" 四臂对照，"CTM" 臂**必须另立实现**：
   文档级的 CTM 迭代规格只存在于 `CTM_BriLLM_Fusion_Plan.md`（L128-303, L306-441），v4.1 未采纳。
4. 文档内部**自相矛盾**：参数量有 ~432M / ~1060M / 440-460M 三套数字并存（L117 vs L202 vs L2204），做等参对照时不可直接引用。

## 1. 总体架构 + 每层维度/超参（数字取自 L33-79, L146-165, L258-291, 代码 L55-118）

```
input_ids ─ embed_tokens(6400×768) ─ inject_audio_features(audio encoder 512→768)
   ├─ [DS on] DualSourceTemporalEncoderV41(768→96, 全局唯一) → tau (B,S,96)
   ├─ Thinker: 10 × DSSiFuBlockV41(siFu, 全局共享位置编码, MoE-FFN)   ← 每层都吃同一个 tau
   ├─ thinker_norm → lm_head(768→6400, tied) → text_logits
   ├─ talker_in = talker_embed_proj(cat[thinker_out, talker_embed_tokens(2112×768)])   # 拼接非相加
   ├─ Talker: 6 × DSSiFuBlockV41(同结构)
   └─ talker_norm → talker_head → audio_logits (8 流/8 adapters)
```

| 超参 | 原版 | **v4.1** | 出处 |
|---|---|---|---|
| hidden_size | 768 | 768 | L148 |
| sifu_hidden_size D | 64 | **96** | L149, L263 |
| Thinker / Talker 层数 | 8 / 4 | **10 / 6** | L150-151, L266-267 |
| vocab / audio_vocab | 6400 / 2112 | 同 | L35, L54 |
| intermediate_size (FFN) | 2432 | **3072** (4H) | L157, L275 |
| use_moe / experts / top-k | False / 8 / 2 | **True / 12 / 2** (16.7% 激活) | L152-154 |
| shared expert | 单层半宽 1216 | **2 层全宽**: L0 3072 + L1 1536, 向量门控, 残差, gate_init=-0.8 | L376-388 |
| capacity_factor / 重路由 | 无 | 1.25 / 三级重路由, max_rounds=2, fallback_weight=0.7 | L553-557 |
| bridge_layer | 8//2-1=3 | **10//2-1=4** | L634-635 |
| max_position_embeddings | 32768 | 32768 但**全局共享 1 份** (省 47.2M) | L647-666 |
| max_seq_len | 512 | 512 (MoE+DS) / 768 (Dense) | L158 |
| intermediate/audio/spk | — | audio_hidden 512, spk_emb 192, image_token_len 64 | L50-60, 代码 L109-113 |

参数量（v4.1 精算）：Thinker 10×~96.1M ≈ **1008M**，Talker 6×~96.1M ≈ **605M**，DS **~0.973M**，合计 **~1060M**（L202, L838）。
注意 L432 的 "Thinker MoE 总计 ~610M" 与 10 层逐层预算（10×95.9M≈959M）**不自洽**，应以 L202/L838 为准。

## 2. CTM 的确切实现 = v4.1 的 Dual-Stream（**无 tick**）

### 2.1 tick / thought steps：**不存在**。替代物是"时间常数 τ + 解析解"
`LocalTemporalEvolverV41`（文档 §5.1 L690-693 叫 LocalTemporalUpdate；代码 L244-268，参 9.3K）：

```
dh/dt = -(1/τ)·h + drive(x)
h_{t+1} = h_t·exp(-dt/τ) + (1-exp(-dt/τ))·τ·sigmoid(W·x + ·)      # dt=1.0, τ=|tau|+0.05
decay_rate(96) 初始化 0.5，drive_fn = Linear(96,96)+GELU
```
**这是一步闭式更新，不是 n_ticks 迭代** → 算力与 Transformer 同阶（无 O(ticks) 因子）。

### 2.2 neuron-level 状态与 synapse model：**v4.1 无 neuron / 无 synapse**
v4.1 的"突触"退化为**每层一个稠密 D×D 边权重**：`edge_weights(96×96) + edge_bias(96) + node_bias_base(96)`（代码 L747-749）。
> 文档级 neuron+syanpse 规格（若要做 CTM 臂需自行实现，来自 `CTM_BriLLM_Fusion_Plan.md`）：
> - 状态 `(v, m, phase)`；参数 τ(D)、v_rest(D)、v_reset=-0.7(D)、θ=0.5(D)、R=0.5(D)、memory_decay=0.9、memory_gate(D→D)、`synaptic_weights(D×D)*0.01`、coupling_strength=0.1（Fusion_Plan L158-193）
> - tick 内 5 步：`I=dv_input+m·W_synᵀ; dv=(-(v-v_rest)/(|τ|+0.1)+R·I)·dt`；`gate=σ(memory_gate(m)); dm=decay·m+gate·dv_input·dt`；`natural=1/(|τ|+0.1); coupling=0.1·sin(φ_i-φ_j).mean; dφ=(natural+coupling)·dt·2π+dphase_input`；更新后 `spike=(v≥θ)`, 发放者 `v←v_reset`，训练时 `θ.grad=(spike_rate-0.1)*0.01`（homeostatic）（L234-268）
> - 同步度 = Kuramoto 序参量 `r=|mean(exp(iφ))|`（L271）；输出 `output = v + 0.3·m`（L275）
> - tick 数：自适应 `min(16, max(4, int(energy*2)))`，默认 `ctm_max_ticks=12, min=2, dt=0.5`，柱状结构 8 柱 × 32 神经元 = 256 维（L296-303, L319-323, L428-432）

### 2.3 时间信息的注入与"注意力随时间的演化"
v4.1 没有随时间演化的注意力。时间只通过 τ 影响门控：
`DualSourceTemporalEncoderV41`（参 276K，L676-688；代码 L155-237）：
```
tau_semantic = σ(tau_proj(h))·1.95 + 0.05
tau_base     = 0.6·(tau_base(0.5) ⊕ 0.3·tanh(type_tau_offset) ⊗ pos_factor) + 0.4·clamp(tau_semantic,0.05,2)
modulation   = tanh(ctx_modulator(h ⊙ global_ctx)) · |modulation_strength(0.15)|
tau          = clamp(tau_base·(1+modulation), 0.05, 3.0)
omega        = clamp(0.7·omega_base(1.5) + 0.3·ω_sem, 0.5, 3.0)
```

### 2.4 输出聚合方式（代码 L776-836，**与文档公式有一处实质冲突**）
```
residual = h;  a = GELU(input_proj(LN(h)))                      # 768→96
a = a + node_bias_base + shared_pos_embed(pos) + 正弦PE(S,96)
W_eff = W0 + (1-σ(staticity_gate))·β·(u ⊗ v)   [CMEW, 仅 layer≥1 且 training]   β=0.12
stream_a = GELU( a·W_effᵀ + edge_bias ) + 0.1·mean_S(a)          # 0.1 全局上下文残差
stream_b = evolver(a, tau)
gate = σ( gate_proj([stream_a‖stream_b]) + gate_bias(-2.0) )      # gate_proj: 192→1（标量门控！）
sifu_fused = gate·stream_a + (1-gate)·stream_b
out = output_proj(sifu_fused) + h + MoE(post_LN(out))
```
- **冲突**：文档 L173/L696 写 `Gate Projection(96+96)→96`、L172 "~184K"；真实代码是 **Linear(192,1)** + 标量 bias，代码 L759 注释 `修正: 输出维度=1 (was sifu_d)`。等参对照请按**代码**（≈193 参数/block）。
- CMEW 低秩修正（L746-826 / 代码 L275-334）：`ctx_agg 96→24`, `U_net/V_net 96→48→4`, `U_proj/V_proj 24→96`, `ΔW=u⊗v`, `W_eff=W0+(1-σ(staticity_gate))·β·ΔW`；每块 ≈26K（文档 §5.1 误算 472K，§5.2 已修正，省 93%）。

### 2.5 参数与算力公式
- 参数量：DS ≈ **973K** = Encoder 276K + Evolver 9K + Gate 296K + CMEW 390K + Confidence 2K（L831-840，占 MoE 模型 0.09-0.23%，文档两处百分比不一致）。
- 算力：每 SiFu block ≈ `2·S·D·H(输入+输出投影) + 2·S·D²(边 matmul) + 2·S·H·I·3(FFN)`；全局上下文 `O(S·D)`；evolver `O(S·D²)`。
  **无 S² 项**（除 MoE 内部无 attention），所以 BriLLM/DS 相对同宽 Transformer 省掉 `4·S²·H` 的 QKVO。

## 3. BriLLM 的确切实现

1. **节点/区域**：节点 = token 位置（1..S），全连接图（v4 文档 L780-782）。"区域"仅体现在 `token_type_ids`（8 类，代码 `n_token_types=8`）→ τ 偏移，以及 Talker 的 8 个音频流 adapter。
2. **图拓扑与连接**：稠密 `edge_weights(D×D)` + `edge_bias(D)` + `node_bias_base(1,1,D)`；无稀疏边；文档提到的 `use_sparse_edges=True`、`sifu_num_negative_samples=5`（L65-66）在 v4.1 实现中**未被使用**（未验证）。
3. **广播/全局工作区**：`global_ctx = a.mean(dim=1)` 广播回去，权重 **0.1**，显式写成 `stream_a + 0.1*global_ctx_a`（代码 L802-803）。没有任何跨层工作区或 broadcast 总线。
4. **前向公式**：`h^{n+1} = (1-α)h^n + Σ_j W_ij σ(h_j^n) + u_i`（v4 文档 L799-805，GNODE Euler 离散化），v4.1 落地即第 2.4 节。
5. **参数与算力**：见 §1/§2.5。原版无 MoE 109.9M（L97），有 MoE 431.9M（L112），v4.1 1060M（L117/L202）。

## 4. 融合方式与 v4.1 取舍

- **结合点**：只在 block 内做**门控汇合** `sifu_fused = gate·stream_a + (1-gate)·stream_b`；两条流"并列"，Stream A = 原 SiFu 零改动（L748, v4 L1410-1412 明列"并列，SiFu 核心零改动"）。
- **共享参数**（全部全局唯一，1 份）：`shared_pos_enc`(32768×96)、`DualSourceTemporalEncoderV41`、`LocalTemporalEvolverV41`；**非共享**：每 block 的 gate_proj/gate_bias/confidence_head，layer≥1 的 CMEW。
- **设计取舍（v4→v4.1，L2218-2239）**：CTM 同步/Kuramoto 被**移除**（v4 文档 L1434：`移除同步概念, 改用预测置信度`；v2 批判"同步≠成熟度"）；
  自适应深度（按同步度决定层数）被**移除**，改为固定 10/6 层；CTM 迭代 `n_ticks` 被**解析解单步**取代以保 O(n)；
  代价换取：DS 增量 <1M、与纯 BriLLM 严格可退火（`enable_dual_stream=False` ⇒ 等价，目标 diff<1e-4，L2205）。

## 5. 训练配方（L848-1006，代码 train 脚本 + README_DEPLOY.txt）

| 项 | 值 |
|---|---|
| 优化器 | AdamW（weight_decay 0.01）；§12 另推荐 Lion/Lion+SAM+Lookahead（**未落地**，L3130+） |
| lr | **5e-5** (MoE) / 8e-5 (Dense)；Phase 3 精调 3e-5；DS 分组 lr: encoder 0.5×, gates 0.3×, CMEW 0.2× |
| 调度 | warmup_ratio 0.05 → 平台 + cosine decay，min_lr_ratio 0.05 |
| batch / accum / 有效 | **4 / 8 / 32**（推荐 `bs=4, slen=352, GC=ON`，余量 3.1GB；384 时余量 2.6GB） |
| seq | 512 (MoE+DS 上限, 768 会 OOM) / 768 (Dense) |
| epochs | 20-25，4 段 Phase：P0 0-2 (DS 冻结) → P1 3-6 (解冻 encoder+evolver+gate) → P2 7-12 (CMEW, layer≥2) → P3 13-20/25 (全解冻) |
| grad clip | 全局 0.5；DS 参数 0.3 |
| grad ckpt | **必须开启**（省 55-60% 激活显存） |
| loss 权重 | `L_text + L_audio + 0.1·L_aux + 0.01/0.005·L_gate + 0.005·L_cmew + 0.001·L_tau_reg + 0.001~0.002·L_reroute`（L918-923） |
| 数据 | parquet SFT (A2A/T2A)，方案 A 预计算特征缓存 / 方案 B 在线增强；16k tokenizer；见 §7、§12.5 课程学习 |
| 其它 | EMA(DS) decay 0.999；早停 patience 3 epoch；Phase 0 目标 loss 曲线与原版偏差 <5% |

## 6. 文档中所有实测数字

**结论：v4.1 文档本身没有任何 loss/ppl/速度/吞吐实测值；所有 "~xGB / ~yM" 均为预算或估算。**
- 显存预算（RTX **5070 12GB**，L186-197）：Dense bs4/slen512 ~3.1GB；Dense+GC bs8/768 ~2.7GB；MoE bs4/512 **~14.3GB ❌OOM**；MoE+GC bs4/512 ~9.3GB ❌；**MoE+DS+GC bs4/384 ~8.9GB（推荐）**；bs4/352 ~8.4GB。
- 项目书（`WZB-MODLE_项目书.md` L1109-1123）另一套：MoE bs4/512 GC=ON **~11.2GB**、bs4/384 ~8.5GB、bs4/352 ~7.8GB、bs6/256 ~6.5GB。
- 文档内"结论"全部是**待验证目标**（L2200-2213）：DS 增量 <1.1M（Total 440-460M ← 与 1060M 矛盾）；等价性 diff<1e-4；gate_mean 0.12→0.3-0.7；cmew_mag<0.15；**loss 优于基线**；**DS-on+Reroute 延迟 < DS-off×1.02（开销<2%）**；overflow_rate<2%；专家分布 CV<0.3。
- 唯一的"数值型"实测（但非模型质量）：`training_test_report.json`（2026-05-11）12 项配置，**passed 0 / warned 9 / failed 3，全部 `gpu_detected:false, loss_count:0`** → 无有效 loss。参数量配置值：Transformer 系 **107.79M**（thinker 20.74M / talker 10.37M / embedding 24.58M）、BriLLM 系 **221.04M**。
- README_DEPLOY.txt "测试结果"仅为**数值正确性冒烟测试**通过（正常/边界/特殊 token 前向+反向无 CUDA 断言），**无 loss 数字**，并建议 `batch 2-4, seq≤256`。
- 文档中确有的"哪种结构更好"结论：只有定性设计论证（如 L99 "position embedding 占 15.3%"、L253-254 "8 专家对 430M 模型过碎"、v4 L1410-1438 三版融合策略对比"**并列双流**优于层叠/内嵌"）。**没有任何 Transformer vs BriLLM vs CTM 的实测对比。**

## 7. 已知 bug 与修复记录（清单）

| # | 位置 | 问题 | 修复 |
|---|---|---|---|
| B1 | 文档 §5.1 L710-736 | CMEW `_modulation_net: Linear(48,9216)` 生成完整 D×D，违背低秩；15 块 7.08M | 改真低秩 `W0+β·u⊗v`，每块 472K→26K，15 块省 6.7M（**-93%**）L746-826 |
| B2 | 文档 L172/L696 vs 代码 L759-761 | `gate_proj` 文档写 192→96（184K），实际应为 **192→1** 标量门控 + 标量 bias | 代码注释 `修正: 输出维度=1 (was sifu_d)` |
| B3 | 文档 L88, L99, L642 | 每个 SiFuBlock 各自持 `position_embed(32768,64/96)`，12-16 份 ≈25-47M | 改 `SharedPositionalEncoding` 全局 1 份，省 **47.2M**（L644-666） |
| B4 | 文档 L477-494（对应 model_minimind.py L224-235） | MoE 无容量限制/无溢出处理/空专家 `0*sum(p)` 保活无效（D1-D3） | 三级重路由：容量检查 → 次优专家 → Shared 兜底（权重 0.7）（L496-565） |
| B5 | 文档 L734-736 | DS 组件原"部分每层独立"导致参数虚高 | encoder/evolver 全部全局共享；DS 1.3M→**0.973M**（-25%） |
| B6 | README 修复 A（model L1149-1150, L1105-1108） | `input_ids` 含超出 vocab 的值 → embedding 越界 → **CUDA device-side assert** | `text_ids.clamp(0, num_embeddings-1)`；`safe_audio_ids` 同理 |
| B7 | README 修复 B（model L451-520） | 原 reroute 逻辑在边界触发断言 | 重写 `_forward_no_reroute_v2`：移除复杂循环索引、每步 clamp、纯张量操作 |
| B8 | README 修复 C（model L1159-1167） | `spk_emb` 维度 192 ≠ hidden 768 崩溃 | 运行时动态建 `_spk_proj` 投影层自适应 |
| B9 | 代码 L1195-1196 | Talker 拼接方式（cat vs add）与 `talker_embed_proj` 输入维度必须 = 2H | 固定为 `cat([thinker_out, talker_in])` |
| B10 | 文档 L218-222 | Enhanced Shared Expert (+179M/+128M 两处口径不一) 使 12GB 显存进一步紧张 | 降 batch/seq，GC 设"必须" |

## 8. 不确定 / 缺失（需要你决策的地方）

1. **"CTM" 臂到底指什么**（最关键）：(a) v4.1 的解析 DS 时间流；(b) Fusion_Plan 的 tick+spike+Kuramoto 神经元阵列；(c) 原版 Sakana CTM 论文实现（文档未含其 d_model/n_synapses/memory_length 超参，**未给出**）。选 (b) 则算力随 ticks 线性增长，等算力需重算。
2. **等参还是等算力/等显存**：v4.1 原生是 1060M/16 层，无法与 8M 对照；本报告建议按"等参数 + 等激活参数 + 等显存峰值"对齐，但文档未定义对齐口径。
3. **tokenizer/vocab**：文档同时出现 6400（MiniMind）与 `tokenizer_128k.json`/token 128257（代码 L1147 用的 marker 是 128257）→ vocab 到底多大**未统一**，这直接决定 embedding 占比。
4. **参数量口径冲突**：432M / 1060M / 440-460M / L432 的 610M，四处不一致，需你指定基准。
5. **未验证主张**：DS 开销 <2% 延迟；DS-off 与纯 BriLLM diff<1e-4（v4.1 上从未跑过真实等价性测试）；loss 优于基线；溢出率<2%；CV<0.3；`use_sparse_edges`/负采样生效；注意力随时间演化（v4.1 中不存在）。
6. **CMEW 只在 `self.training` 时启用**（代码 L793）→ **训练/推理行为不一致**，做对照实验时需固定该开关并说明。
7. **音频侧**：Talker 8 流、audio_vocab 2112、SenseVoice 512→768 projector 的细节在 v4.1 中只有参数量，**无前向公式**；A2A 数据管线（§7）也未给出确切样本量。

## 9. 建议：8M 参数、seq 512、单卡 4080S(16GB) 最小忠实实现

**对齐口径**：4 臂同 hidden=256、同层数、**同激活参数量 ±5%**、同 seq=512、同 batch=8、同步数、同数据/同 tokenizer。
4080S 是 16GB + **FP32 52.2 TFLOPS / FP16 52.2**（`4080S5070.md`）→ 8M 模型显存不是瓶颈，瓶颈是 kernel launch 与 seq 512 的 S² 项，建议全程 BF16 + `torch.compile`。

| 组件 | 建议配置（v4.1 忠实缩比） |
|---|---|
| hidden / layers | H=256, L=6, heads=4 (head_dim 64)（Transformer 臂同构） |
| SiFu 空间 D | **64**（不缩到 D=H 以保留"压缩-恢复"特性，D=64 对应 8× 压缩比） |
| FFN | I=1024 (4H), 无 MoE（MoE 12 专家在小模型必然退化；等参对照下 MoE 纯属方差源） |
| vocab / seq | 6400（沿用 MiniMind，避免 128k 词表吃掉 1.6M+ 参数）；S=512 |
| 位置编码 | **全局共享 1 份** `Embedding(512, 64)`（B3 修复的忠实版），+ 正弦 PE |
| 全局工作区 | `a + 0.1·mean_S(a)`（保留系数 0.1） |
| 时间流 | DualSourceTemporalEncoder(256→64)：tau_proj/omega_proj/init_phase_proj + type_emb(8,64)；Evolver(64)：`h·exp(-dt/τ)+(1-exp(-dt/τ))·τ·σ(drive)` |
| 门控 | **文档版 64 维 gate** 与 **代码版 1 维 gate** 二选一并全程一致；对照实验建议取 1 维（更省且是 v4.1 真实实现） |
| CMEW | 保留但 `rank=4`, β=0.12, 仅 layer≥1；**建议训练/推理都开**（消除第 8.6 条的 train/eval 不一致） |
| 参数量预算 | Embedding 1.64M + 6×(input/output proj 2×16.4K + edge 4.1K + bias + FFN 3×262K ≈ 0.80M) ≈ 4.8M + DS ≈ 0.16M + 位置 33K ≈ **6.6M**；若要顶到 8M，把 FFN 提到 I=1152（+0.6M）或层数提到 7（+0.8M） |
| CTM 臂 | 依第 8.1 节决策：若取 tick 版，用 `与 SiFu 同 D=64` 的神经元阵列（**4 柱 × 16 = 64 维**，非文档的 8×32=256，否则参数/算力不可比），ticks 固定 {2,4,8} 做**等算力**扫描（n_ticks 线性增加算力，需按 1/n_ticks 缩 batch 或声明不等算力） |
| batch / 精度 | batch=8 (accum 2, eff 16), BF16, AdamW lr 3e-4 (8M 尺度比 5e-5 高一个量级，v4.1 的 5e-5 是为 1B 模型定的), warmup 0.05, wd 0.01, grad_clip 0.5, GC 关（8M 不需要，开了反而拖速度） |
| 建议记录的指标 | 每臂同预算下的 val loss/ppl、tokens/s、峰值显存、以及 `gate_mean`/`cmew_mag`/`conf_mean`（DS 臂）与同步度 r、spike_rate、n_ticks（CTM 臂），以便直接回答"哪种结构更好" |

**落地优先级**：① 先实现 Transformer 臂 + BriLLM(SiFu) 臂（两者只差 `edge_weights` matmul vs attention，最干净）→ ② 加 DS 时间流（v4.1 忠实版，含 §7 的 B2/B3 修正）→ ③ 最后加 tick 版 CTM 臂与 BriLLM+CTM 融合臂。
