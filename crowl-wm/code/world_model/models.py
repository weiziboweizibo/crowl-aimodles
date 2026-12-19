"""3D 潜空间世界模型（DreamerV3 式 RSSM + 条件 3D 解码器）。

架构（真 3D 进 → 3D 出，v3 条件解码）：
    观测(3D体素场景) ──Encoder3D(CNN3D)──▶ embed
    embed + 历史(z,a) ──RSSM(GRU + 类别随机态)──▶ z_prior(动力学) + z_post(场景态)
    [z_prior; z_post_上一帧] ──Decoder3D(CNN3D转置)──▶ 预测 3D 体素场景
    z ──Reward/Continue 预测器──▶ 奖励 / 是否继续
    z ──Actor / Critic──▶ 动作分布 / 价值（潜空间内想象训练）

关键：场景态 z_cond 直通解码器——外部干预/场景保持不经过先验瓶颈，
先验只需学「变化」；闭环滚动中干预天然持久。

与 v6.7 的 R-round 分轮冻结法无关：本模型整体端到端训练。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from logging_utils import log


# ----------------------------- 工具函数 -----------------------------
def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def mlp(inp: int, out: int, hidden: int, layers: int = 2, act: str = "elu") -> nn.Sequential:
    act_fn = nn.ELU() if act == "elu" else nn.ReLU()
    seq = [nn.Linear(inp, hidden), act_fn]
    for _ in range(layers - 1):
        seq += [nn.Linear(hidden, hidden), act_fn]
    seq += [nn.Linear(hidden, out)]
    return nn.Sequential(*seq)


def sample_straight_through(logits: torch.Tensor, training: bool):
    """类别随机态采样，训练时用 straight-through 梯度。

    logits: (N, stoch, classes) -> 返回 (N, stoch, classes) 独热(带直通梯度)。
    """
    probs = F.softmax(logits, dim=-1)
    if training:
        idx = torch.distributions.Categorical(probs).sample()
        onehot = F.one_hot(idx, num_classes=probs.shape[-1]).float()
        # straight-through: 前向用独热，反向经 probs
        return onehot + (probs - probs.detach())
    else:
        idx = probs.argmax(dim=-1)
        return F.one_hot(idx, num_classes=probs.shape[-1]).float()


def balanced_kl(post_logits, prior_logits, free_nats: float, balance: float):
    """Dreamer 风格平衡 KL（防止先验/后验坍缩），逐元素 free-nats。

    返回 (N, stoch) 的 KL 矩阵，调用方负责 mean。
    """
    post_l = F.log_softmax(post_logits, dim=-1)
    prior_l = F.log_softmax(prior_logits, dim=-1)
    post_p = F.softmax(post_logits, dim=-1)
    prior_p = F.softmax(prior_logits, dim=-1)
    # 后验侧（编码器学）：把 post 拉向 prior
    kl_post = (post_p * (post_l - prior_l)).sum(dim=-1)       # (N, stoch)
    # 先验侧（动力学学）：把 prior 拉向 post
    kl_prior = (prior_p * (prior_l - post_l)).sum(dim=-1)     # (N, stoch)
    kl = balance * kl_post + (1.0 - balance) * kl_prior
    return kl.clamp(min=free_nats)


class TanhNormal:
    """有界连续动作分布（tanh 重参数化）。"""

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor):
        self.mean = mean
        self.log_std = log_std.clamp(-10, 2)

    def rsample(self) -> torch.Tensor:
        std = self.log_std.exp()
        eps = torch.randn_like(self.mean)
        return torch.tanh(self.mean + std * eps)

    def sample(self) -> torch.Tensor:
        with torch.no_grad():
            return self.rsample()

    def log_prob(self, a: torch.Tensor) -> torch.Tensor:
        a = a.clamp(-0.999, 0.999)
        pre = torch.atanh(a)
        std = self.log_std.exp()
        lp = -0.5 * ((pre - self.mean) / std).pow(2) - self.log_std - 0.5 * math.log(2 * math.pi)
        lp = lp - (2 * (math.log(2) - pre - F.softplus(-2 * pre)))  # tanh 雅可比
        return lp.sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        return 0.5 * self.log_std.shape[-1] * (math.log(2 * math.pi) + 1.0) + 0.5 * self.log_std.sum(-1)


# ----------------------------- 3D 编解码器 -----------------------------
class Encoder3D(nn.Module):
    """3D CNN：体素场景 (B,C,D,H,W) -> embed 向量 (B, embed)。

    3 次 MaxPool(2) 把空间压缩到 res/8，保证与 Decoder3D 对称。
    """

    def __init__(self, in_channels: int, embed: int):
        super().__init__()
        log.start("Encoder3D", in_channels=in_channels, embed=embed)
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, 32, 3, padding=1), nn.ELU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1), nn.ELU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1), nn.ELU(),
            nn.MaxPool3d(2),
            nn.Conv3d(128, 256, 3, padding=1), nn.ELU(),
        )
        self.head = mlp(256, embed, 256, layers=2)
        log.stop("Encoder3D")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        h = self.net(x)
        h = h.mean(dim=(-3, -2, -1))  # 全局平均池化 -> (B, 256)
        return self.head(h)


class Decoder3D(nn.Module):
    """3D CNN（v5 残差解码）：[z_dyn, z_cond] -> 变化量 delta (B, C, D, H, W)。

    最终场景由 residual_compose(scene_{t-1}, delta) 合成：
    occ = sigmoid(logit(occ_{t-1}) + Δocc)，rgb = clamp(rgb_{t-1} + Δrgb, 0, 1)。
    Δ=0 时输出严格等于上一帧 →「保持」是硬编码默认行为；
    「撤销干预」不在训练分布中 → Δ≈0 → 外部干预必然持久。
    用 3 次 Upsample(2, trilinear) + Conv，严格把 low=res/8 放大回 res，
    避免转置卷积尺寸公式错位。要求 vox_res 为 8 的倍数。
    """

    def __init__(self, out_channels: int, z_dim: int, vox_res: int):
        super().__init__()
        log.start("Decoder3D", out_channels=out_channels, z_dim=z_dim, vox_res=vox_res)
        low = max(1, vox_res // 8)
        self.low = low
        self.fc = mlp(z_dim, 256 * low ** 3, 256, layers=2)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(256, 128, 3, padding=1), nn.ELU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(128, 64, 3, padding=1), nn.ELU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(64, 32, 3, padding=1), nn.ELU(),
            nn.Conv3d(32, out_channels, 3, padding=1),
        )
        log.stop("Decoder3D")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, 2*stoch*classes) = [z_dyn; z_cond] -> 变化量 delta
        h = self.fc(z).view(z.shape[0], 256, self.low, self.low, self.low)
        return self.up(h)  # (B, C, D, H, W) delta（无界）


def residual_compose(prev: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """v5 残差合成：recon = scene_{t-1} + Δ。

    prev: (N,4,R,R,R) 上一帧场景（占据 0/1，rgb 0..1）| delta: (N,4,R,R,R) 解码器输出
    返回 (N,4,R,R,R)：通道 0 为 occ logits（供 BCE），通道 1-3 为 rgb（clamp 0..1）。
    """
    prev_occ = prev[:, 0:1].clamp(0.02, 0.98)
    occ_logit = torch.log(prev_occ / (1 - prev_occ)) + delta[:, 0:1]
    rgb = (prev[:, 1:4] + delta[:, 1:4]).clamp(0.0, 1.0)
    return torch.cat([occ_logit, rgb], dim=1)


# ----------------------------- RSSM -----------------------------
class RSSM(nn.Module):
    """确定性递归(GRU) + 类别随机态。动作条件。

    状态：h (确定) + z (随机类别)。
    """

    def __init__(self, stoch: int, classes: int, deter: int, embed: int, action_dim: int, hidden: int):
        super().__init__()
        log.start("RSSM", stoch=stoch, classes=classes, deter=deter,
                  embed=embed, action_dim=action_dim, hidden=hidden)
        self.stoch = stoch
        self.classes = classes
        self.deter = deter
        self.z_dim = stoch * classes

        self.gru = nn.GRUCell(self.z_dim + action_dim, deter)
        self.prior_net = mlp(deter, self.z_dim, hidden, layers=2)
        self.post_net = mlp(deter + embed, self.z_dim, hidden, layers=2)
        log.stop("RSSM")

    def __repr__(self):
        return f"RSSM(stoch={self.stoch},classes={self.classes},deter={self.deter})"

    # ---- 观测阶段：逐时间步，返回后验/先验/状态 ----
    def observe(self, embed: torch.Tensor, action: torch.Tensor, training: bool = True):
        """embed: (B,T,embed) | action: (B,T,action_dim) -> dict"""
        B, T, _ = embed.shape
        device = embed.device
        h = torch.zeros(B, self.deter, device=device)
        z = torch.zeros(B, self.stoch, self.classes, device=device)
        posts, priors, hs, zs = [], [], [], []
        for t in range(T):
            z_flat = z.reshape(B, -1)
            gru_in = torch.cat([z_flat, action[:, t]], dim=-1)
            h = self.gru(gru_in, h)
            prior_logits = self.prior_net(h).view(B, self.stoch, self.classes)
            post_logits = self.post_net(torch.cat([h, embed[:, t]], dim=-1)).view(B, self.stoch, self.classes)
            z = sample_straight_through(post_logits, training)
            posts.append(post_logits); priors.append(prior_logits)
            hs.append(h); zs.append(z)
        return {
            "h": torch.stack(hs, 1),                 # (B,T,deter)
            "z": torch.stack(zs, 1),                # (B,T,stoch,classes)
            "z_flat": torch.stack(zs, 1).reshape(B, T, -1),
            "post": torch.stack(posts, 1),          # (B,T,stoch,classes)
            "prior": torch.stack(priors, 1),
        }

    # ---- 想象阶段：从最后状态纯先验 rollout ----
    def imagine(self, h0: torch.Tensor, z0: torch.Tensor, actor_fn, horizon: int):
        """h0: (B,deter) | z0: (B,stoch,classes) | actor_fn(z_flat)->action sample"""
        B = h0.shape[0]
        h = h0
        z = z0
        hs, zs, z_flats, acts = [], [], [], []
        for _ in range(horizon):
            z_flat = z.reshape(B, -1)
            a = actor_fn(z_flat)
            gru_in = torch.cat([z_flat, a], dim=-1)
            h = self.gru(gru_in, h)
            prior_logits = self.prior_net(h).view(B, self.stoch, self.classes)
            z = sample_straight_through(prior_logits, training=True)
            hs.append(h); zs.append(z); z_flats.append(z.reshape(B, -1)); acts.append(a)
        return {
            "h": torch.stack(hs, 1),
            "z": torch.stack(zs, 1),
            "z_flat": torch.stack(z_flats, 1),
            "action": torch.stack(acts, 1),
        }

    # ---- 单步接口（模拟器自回归滚动用）----
    def observe_step(self, h, z, embed_t, action_t, training: bool = False):
        """单步观测更新：h_t = GRU([z_{t-1}, a_t], h_{t-1})，z_t ~ 后验(h_t, e_t)。

        h:(B,deter) | z:(B,stoch,classes) | embed_t:(B,embed) | action_t:(B,A)
        返回 (h, z, prior_logits, post_logits)。
        """
        B = h.shape[0]
        gru_in = torch.cat([z.reshape(B, -1), action_t], dim=-1)
        h = self.gru(gru_in, h)
        prior_logits = self.prior_net(h).view(B, self.stoch, self.classes)
        post_logits = self.post_net(torch.cat([h, embed_t], dim=-1)).view(B, self.stoch, self.classes)
        z = sample_straight_through(post_logits, training)
        return h, z, prior_logits, post_logits

    def posterior_only(self, h, embed_t, training: bool = False):
        """仅后验校正：不推进 GRU，用当前观测 e_t 校正 z（闭环自回归/外部干预注入用）。"""
        B = h.shape[0]
        post_logits = self.post_net(torch.cat([h, embed_t], dim=-1)).view(B, self.stoch, self.classes)
        z = sample_straight_through(post_logits, training)
        return z, post_logits

    def imagine_step(self, h, z, action_t, training: bool = True):
        """单步想象：h_{t+1} = GRU([z_t, a_{t+1}], h_t)，z_{t+1} ~ 先验(h_{t+1})。

        返回 (h, z, prior_logits)。
        """
        B = h.shape[0]
        gru_in = torch.cat([z.reshape(B, -1), action_t], dim=-1)
        h = self.gru(gru_in, h)
        prior_logits = self.prior_net(h).view(B, self.stoch, self.classes)
        z = sample_straight_through(prior_logits, training)
        return h, z, prior_logits


# ----------------------------- 预测头 / 策略 -----------------------------
class MLPHead(nn.Module):
    def __init__(self, z_dim: int, out: int, hidden: int):
        super().__init__()
        self.net = mlp(z_dim, out, hidden, layers=2)

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        return self.net(z_flat)


class Actor(nn.Module):
    def __init__(self, z_dim: int, action_dim: int, hidden: int):
        super().__init__()
        self.mean = mlp(z_dim, action_dim, hidden, layers=2)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, z_flat: torch.Tensor) -> TanhNormal:
        mean = self.mean(z_flat)
        log_std = self.log_std.expand_as(mean)
        return TanhNormal(mean, log_std)


class Critic(nn.Module):
    def __init__(self, z_dim: int, hidden: int):
        super().__init__()
        self.net = mlp(z_dim, 1, hidden, layers=2)

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        return self.net(z_flat).squeeze(-1)  # (N,)


# ----------------------------- 世界模型容器 -----------------------------
class WorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        log.start("WorldModel")
        self.cfg = cfg
        self.z_dim = cfg.stoch * cfg.classes
        self.encoder = Encoder3D(cfg.vox_channels, cfg.embed)
        self.rssm = RSSM(cfg.stoch, cfg.classes, cfg.deter, cfg.embed, cfg.action_dim, cfg.hidden)
        # v3 条件解码：decoder 输入 = [z_dyn(先验样本); z_cond(当前场景后验)] = 2*z_dim
        self.decoder = Decoder3D(cfg.vox_channels, 2 * self.z_dim, cfg.vox_res)
        self.reward = MLPHead(self.z_dim, 1, cfg.hidden)
        self.cont = MLPHead(self.z_dim, 1, cfg.hidden)
        self.actor = Actor(self.z_dim, cfg.action_dim, cfg.hidden)
        self.critic = Critic(self.z_dim, cfg.hidden)
        log.stop("WorldModel")

    # ---- 观测 + 重建 + 各预测损失 ----
    def observe_loss(self, obs_vox, action, reward, continue_flag, self_motion=None):
        """obs_vox: (B,T,C,D,H,W) | action:(B,T,A) | reward:(B,T) | continue:(B,T)
        self_motion: (B,T) 自主动力学标志（None 视为全静态）"""
        B, T = obs_vox.shape[:2]
        embed = self.encoder(obs_vox.reshape(-1, *obs_vox.shape[2:])).view(B, T, self.cfg.embed)
        out = self.rssm.observe(embed, action, training=True)
        z_flat = out["z_flat"]  # (B,T,z_dim) 后验样本

        # v4 跳连：recon_t = Decoder([z_prior_t, z_post_{t-1}], skip=scene_{t-1})
        # 先验样本（直通梯度 -> prior_net 也被解码器监督）；t=0 条件/跳连均为零
        prior_z = sample_straight_through(
            out["prior"].reshape(-1, self.rssm.stoch, self.rssm.classes), True)
        prior_flat = prior_z.reshape(B, T, -1)
        cond = torch.zeros_like(z_flat)
        cond[:, 1:] = z_flat[:, :-1]                       # 条件 = 上一帧后验（当前场景态）
        dec_in = torch.cat([prior_flat, cond], dim=-1).reshape(-1, 2 * self.z_dim)
        prev_obs = torch.zeros_like(obs_vox)
        prev_obs[:, 1:] = obs_vox[:, :-1]                  # 残差基 = 上一帧场景（含干预 → Δ≈0 必然持久）
        C, R = obs_vox.shape[2], obs_vox.shape[-1]
        delta = self.decoder(dec_in)
        recon = residual_compose(prev_obs.reshape(-1, C, R, R, R), delta).view_as(obs_vox)
        occ, rgb = recon[:, :, 0:1], recon[:, :, 1:4]
        tgt_occ, tgt_rgb = obs_vox[:, :, 0:1], obs_vox[:, :, 1:4]
        pos_w = torch.tensor(self.cfg.recon_pos_weight, device=obs_vox.device)
        loss_occ = F.binary_cross_entropy_with_logits(occ, tgt_occ, pos_weight=pos_w)
        # v4 rgb 加权（诊断3：背景主导导致颜色学不到）——只在占据体素处监督颜色，
        # 少量全局项锚定背景不漂色
        w = tgt_occ.detach()                               # (B,T,1,D,H,W)
        rgb_abs = (rgb - tgt_rgb).abs()
        loss_rgb_occ = (rgb_abs * w).sum() / (w.sum() * 3).clamp(min=1.0)
        loss_rgb = loss_rgb_occ + self.cfg.rgb_bg_weight * F.mse_loss(rgb, tgt_rgb)
        loss_recon = loss_occ + loss_rgb

        # zero-action stability（CoCo 式恒等约束）：
        # 零动作 + 无自运动 -> 下一刻观测应与当前一致（恒等干预）
        a_zero = action.abs().sum(-1) < 1e-5                    # (B,T)
        static = torch.ones_like(a_zero) if self_motion is None \
            else (self_motion < 0.5)
        zero_static = a_zero & static
        pair = zero_static[:, :-1] & zero_static[:, 1:]         # (B,T-1)
        if bool(pair.any()):
            tgt = obs_vox[:, :-1][pair]                          # (N,C,R,R,R) t 时刻观测
            prd = recon[:, 1:][pair]                             # (N,C,R,R,R) t+1 重建
            loss_stab = F.binary_cross_entropy_with_logits(prd[:, 0], tgt[:, 0]) \
                + F.mse_loss(prd[:, 1:4], tgt[:, 1:4])
        else:
            loss_stab = recon.new_tensor(0.0)

        # KL
        kl = balanced_kl(out["post"].reshape(-1, *out["post"].shape[2:]),
                         out["prior"].reshape(-1, *out["prior"].shape[2:]),
                         self.cfg.free_nats, self.cfg.kl_balance).mean()

        # reward / continue
        r_pred = self.reward(z_flat.reshape(-1, self.z_dim)).view(B, T)
        c_pred = self.cont(z_flat.reshape(-1, self.z_dim)).view(B, T)
        loss_reward = F.mse_loss(symlog(r_pred), symlog(reward))
        loss_cont = F.binary_cross_entropy_with_logits(c_pred, continue_flag)

        return {
            "recon": loss_recon, "kl": kl,
            "reward": loss_reward, "continue": loss_cont,
            "stab": loss_stab,
            "z_flat": z_flat, "h": out["h"],
            "last_z": out["z"][:, -1], "last_h": out["h"][:, -1],
            "recon_out": recon,
        }

    # ---- 想象内 actor-critic 损失 ----
    def imagine_loss(self, last_h, last_z, reward_fn=None):
        """在潜空间 rollout，计算 λ-return 与 actor/critic 损失。
        reward_fn: 可选外部奖励（默认用内部 reward 预测器）。
        """
        cfg = self.cfg
        imag = self.rssm.imagine(
            last_h, last_z,
            actor_fn=lambda zf: self.actor(zf).sample(),
            horizon=cfg.imag_horizon,
        )
        z_flat = imag["z_flat"].reshape(-1, self.z_dim)  # (B*H, z_dim)
        # 内部预测奖励与价值（symlog 空间）
        r_pred = symlog(self.reward(z_flat)).view(-1, cfg.imag_horizon)  # (B,H)
        value = symlog(self.critic(z_flat)).view(-1, cfg.imag_horizon)   # (B,H)
        # λ-return
        returns = self._lambda_return(r_pred, value, cfg.gamma, cfg.lambda_)
        # actor：最大化 return + 熵
        dist = self.actor(imag["z_flat"].reshape(-1, self.z_dim))
        logp = dist.log_prob(imag["action"].reshape(-1, cfg.action_dim))
        entropy = dist.entropy().mean()
        policy_entropy = logp * (returns.detach() - value.detach()).reshape(-1)
        loss_actor = -(policy_entropy.mean() + cfg.entropy_scale * entropy)
        # critic：拟合 λ-return
        loss_critic = F.mse_loss(value, returns.detach())
        return {"actor": loss_actor, "critic": loss_critic, "entropy": entropy}

    @staticmethod
    def _lambda_return(reward, value, gamma, lamb):
        """reward,value: (B,H) -> λ-return (B,H)（最后一值作 bootstrap）。"""
        B, H = reward.shape
        last = value[:, -1]
        out = torch.zeros_like(reward)
        # 反向递推
        g = last
        for t in reversed(range(H)):
            if t == H - 1:
                g = reward[:, t] + gamma * last
            else:
                g = reward[:, t] + gamma * ((1 - lamb) * value[:, t + 1] + lamb * g)
            out[:, t] = g
        return out

    # ---- 组合总损失 ----
    def total_loss(self, batch):
        cfg = self.cfg
        o = self.observe_loss(batch["obs"], batch["action"], batch["reward"],
                              batch["continue"], batch.get("self_motion"))
        il = self.imagine_loss(o["last_h"], o["last_z"])
        total = (cfg.w_recon * o["recon"] + cfg.w_kl * o["kl"]
                 + cfg.w_reward * o["reward"] + cfg.w_continue * o["continue"]
                 + cfg.w_stab * o["stab"]
                 + cfg.w_actor * il["actor"] + cfg.w_critic * il["critic"])
        return {
            "total": total, "recon": o["recon"], "kl": o["kl"],
            "reward": o["reward"], "continue": o["continue"], "stab": o["stab"],
            "actor": il["actor"], "critic": il["critic"], "entropy": il["entropy"],
        }


if __name__ == "__main__":
    from config import Config
    m = WorldModel(Config())
    n = sum(p.numel() for p in m.parameters())
    print(f"WorldModel params: {n/1e6:.2f}M")
