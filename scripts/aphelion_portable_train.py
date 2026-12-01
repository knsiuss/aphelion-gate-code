#!/usr/bin/env python3
"""Universal Aphelion-Gate 2026 Trainer for GPU, CPU, and TPU (PyTorch + torch_xla).

Variants:
  - v0: Exact bare-metal C++/CUDA binary parity (APCK & RCKP compatible)
  - v1_modern: Value Residual + Gated Attention + MTP + Recurrent CoT
  - v2_2026: 3:1 Hybrid Gated DeltaNet + Global Gated Attention + Sinkhorn-Knopp mHC (n=2) + MTP + Recurrent CoT
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

SHARD_MAGIC = 0x41504453
SHARD_HEADER_BYTES = 1024
ROUTER_MAGIC = 0x5242494E
ROUTER_HEADER_BYTES = 64
CKPT_MAGIC = 0x4150434B
RCKPT_MAGIC = 0x52434B50
RCKPT_HDR_FMT = "<IIQQQf11iI11I"
RCKPT_HDR_BYTES = 128


@dataclass
class V0Config:
    n_layers: int = 6
    d_model: int = 256
    d_ff: int = 768
    n_q_heads: int = 4
    n_kv_heads: int = 2
    d_head: int = 64
    vocab_size: int = 32768
    max_seq_len: int = 512
    swa_window: int = 512
    swa_period: int = 4
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0
    arch_variant: str = "v0"  # "v0" | "v1_modern" | "v2_2026"

    @classmethod
    def proxy_15m(cls, arch_variant: str = "v0") -> "V0Config":
        return cls(arch_variant=arch_variant)

    @classmethod
    def gatecore_200m(cls, arch_variant: str = "v0") -> "V0Config":
        return cls(
            n_layers=28, d_model=768, d_ff=2048, n_q_heads=12, n_kv_heads=4,
            d_head=64, vocab_size=32768, max_seq_len=4096, swa_window=512,
            swa_period=4, arch_variant=arch_variant,
        )


@dataclass
class RouterConfig:
    n_layers: int = 2
    d_model: int = 256
    d_ff: int = 768
    n_heads: int = 4
    n_think_steps: int = 1
    rms_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rstd).to(x.dtype) * self.weight.to(x.dtype)


def apply_rope_neox(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    _, T, _, D = x.shape
    half = D // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / D))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)[None, :, None, :]
    cos, sin = torch.cos(angles), torch.sin(angles)
    xf = x.float()
    x0, x1 = xf[..., :half], xf[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).to(x.dtype)


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp onto the Birkhoff polytope (exact analytical solution for 2x2)."""
    if logits.shape == (2, 2):
        score = 0.5 * ((logits[0, 0] + logits[1, 1]) - (logits[0, 1] + logits[1, 0])).float()
        p = torch.sigmoid(score.clamp(-15.0, 15.0))
        q = 1.0 - p
        return torch.stack([torch.stack([p, q]), torch.stack([q, p])])
    log_m = logits.float().clamp(-15.0, 15.0)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class MHCResidual(nn.Module):
    """DeepSeek-style 2-stream Manifold-Constrained Hyper-Connection."""

    def __init__(self, n_streams: int = 2):
        super().__init__()
        self.n_streams = n_streams
        init_h = torch.eye(n_streams) * 6.0 - 3.0
        self.h_logits = nn.Parameter(init_h)
        self.alpha_in = nn.Parameter(torch.zeros(n_streams))
        self.alpha_out = nn.Parameter(torch.zeros(n_streams))

    def collapse(self, streams: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.alpha_in.float(), dim=0).to(streams.dtype)
        return torch.einsum("s,btsd->btd", w, streams)

    def mix_and_add(self, streams: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        H = sinkhorn_knopp(self.h_logits).to(streams.dtype)
        w_out = (2.0 * torch.sigmoid(self.alpha_out.float())).to(streams.dtype)
        mixed = torch.einsum("ij,btjd->btid", H, streams)
        return mixed + delta.unsqueeze(2) * w_out[None, None, :, None]


class GatedDeltaNetAttn(nn.Module):
    """2026 Qwen3-Next/Kimi-style O(T) Linear Gated DeltaNet with delta-rule state update."""

    def __init__(self, cfg: V0Config):
        super().__init__()
        self.n_heads = cfg.n_q_heads
        self.d_head = cfg.d_head
        q_dim = cfg.n_q_heads * cfg.d_head
        self.wq = nn.Linear(cfg.d_model, q_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, q_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, q_dim, bias=False)
        self.w_decay = nn.Linear(cfg.d_model, cfg.n_q_heads, bias=False)
        self.w_beta = nn.Linear(cfg.d_model, cfg.n_q_heads, bias=False)
        self.w_gate = nn.Linear(cfg.d_model, cfg.n_q_heads, bias=False)
        self.wo = nn.Linear(q_dim, cfg.d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        H, D = self.n_heads, self.d_head
        q = F.normalize(self.wq(h).view(B, T, H, D).float(), dim=-1)
        k = F.normalize(self.wk(h).view(B, T, H, D).float(), dim=-1)
        v = self.wv(h).view(B, T, H, D).float()
        alpha = torch.sigmoid(self.w_decay(h).float())  # [B, T, H]
        beta = torch.sigmoid(self.w_beta(h).float())    # [B, T, H]
        out_gate = torch.sigmoid(self.w_gate(h).float()).unsqueeze(-1)

        state = torch.zeros(B, H, D, D, device=h.device, dtype=torch.float32)
        outs = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            v_pred = torch.einsum("bhd,bhde->bhe", kt, state)
            err = vt - v_pred
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
            state = at * state + bt * torch.einsum("bhd,bhe->bhde", kt, err)
            outs.append(torch.einsum("bhd,bhde->bhe", q[:, t], state))
        out = torch.stack(outs, dim=1) * out_gate
        return self.wo(out.to(h.dtype).reshape(B, T, H * D))


class V0Block(nn.Module):
    def __init__(self, cfg: V0Config, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.is_modern = cfg.arch_variant in ("v1_modern", "v2_2026")
        self.use_deltanet = (cfg.arch_variant == "v2_2026") and ((layer_idx + 1) % 4 != 0)
        self.use_swa = (cfg.swa_period > 0) and ((layer_idx + 1) % cfg.swa_period != 0)
        q_dim = cfg.n_q_heads * cfg.d_head
        kv_dim = cfg.n_kv_heads * cfg.d_head

        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        if self.use_deltanet:
            self.deltanet = GatedDeltaNetAttn(cfg)
            self.wq = self.wk = self.wv = self.wo = self.q_norm = self.k_norm = self.w_attn_gate = self.v_res_alpha = None
        else:
            self.deltanet = None
            self.wq = nn.Linear(cfg.d_model, q_dim, bias=False)
            self.wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.wo = nn.Linear(q_dim, cfg.d_model, bias=False)
            self.q_norm = RMSNorm(cfg.d_head, cfg.rms_eps)
            self.k_norm = RMSNorm(cfg.d_head, cfg.rms_eps)
            if self.is_modern:
                self.w_attn_gate = nn.Linear(cfg.d_model, cfg.n_q_heads, bias=False)
                self.v_res_alpha = nn.Parameter(torch.zeros(1)) if layer_idx > 0 else None
            else:
                self.w_attn_gate = None
                self.v_res_alpha = None

        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        if cfg.arch_variant == "v2_2026":
            self.mhc_attn = MHCResidual(2)
            self.mhc_ffn = MHCResidual(2)
        else:
            self.mhc_attn = self.mhc_ffn = None

    def _attn_delta(self, h: torch.Tensor, v0: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.deltanet is not None:
            return self.deltanet(h), None
        B, T, _ = h.shape
        c = self.cfg
        q = apply_rope_neox(self.q_norm(self.wq(h).view(B, T, c.n_q_heads, c.d_head)), c.rope_theta)
        k = apply_rope_neox(self.k_norm(self.wk(h).view(B, T, c.n_kv_heads, c.d_head)), c.rope_theta)
        v_raw = self.wv(h).view(B, T, c.n_kv_heads, c.d_head)
        v = v_raw
        if self.v_res_alpha is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_alpha).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        rep = c.n_q_heads // c.n_kv_heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
        q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.use_swa and T > c.swa_window:
            idx = torch.arange(T, device=h.device)
            mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < c.swa_window)
            scores = torch.matmul(q_t.float(), k_t.float().transpose(-2, -1)) / math.sqrt(c.d_head)
            attn = torch.matmul(F.softmax(scores.masked_fill(~mask[None, None], float("-inf")), dim=-1).to(h.dtype), v_t)
        else:
            attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        attn = attn.transpose(1, 2)
        if self.w_attn_gate is not None:
            attn = attn * torch.sigmoid(self.w_attn_gate(h)).unsqueeze(-1).to(attn.dtype)
        return self.wo(attn.contiguous().view(B, T, c.n_q_heads * c.d_head)), v_raw

    def forward(self, x_or_streams: torch.Tensor, v0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.mhc_attn is not None:
            h = self.attn_norm(self.mhc_attn.collapse(x_or_streams))
            attn_d, v_raw = self._attn_delta(h, v0)
            streams = self.mhc_attn.mix_and_add(x_or_streams, attn_d)
            hf = self.ffn_norm(self.mhc_ffn.collapse(streams))
            ffn_d = self.w_down(F.silu(self.w_gate(hf)) * self.w_up(hf))
            return self.mhc_ffn.mix_and_add(streams, ffn_d), v_raw
        h = self.attn_norm(x_or_streams)
        attn_d, v_raw = self._attn_delta(h, v0)
        x = x_or_streams + attn_d
        hf = self.ffn_norm(x)
        x = x + self.w_down(F.silu(self.w_gate(hf)) * self.w_up(hf))
        return x, v_raw


class AphelionV0(nn.Module):
    def __init__(self, cfg: V0Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) * 0.02)
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.layers = nn.ModuleList([V0Block(cfg, i) for i in range(cfg.n_layers)])
        self.mtp_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False) if cfg.arch_variant != "v0" else None

    def encode_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        x = F.embedding(idx, self.tok_emb)
        v0: torch.Tensor | None = None
        if self.cfg.arch_variant == "v2_2026":
            state: torch.Tensor = x.unsqueeze(2).expand(-1, -1, 2, -1).contiguous()
            for blk in self.layers:
                state, v_raw = blk(state, v0=v0)
                if v0 is None and v_raw is not None:
                    v0 = v_raw
            return self.final_norm(state.mean(dim=2))
        for blk in self.layers:
            x, v_raw = blk(x, v0=v0)
            if v0 is None and v_raw is not None:
                v0 = v_raw
        return self.final_norm(x)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None, mtp_weight: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.encode_hidden(idx)
        logits = F.linear(h, self.tok_emb)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size), targets.view(-1))
            if mtp_weight > 0.0 and self.mtp_proj is not None and idx.size(1) > 2:
                mtp_logits = F.linear(self.mtp_proj(h[:, :-1, :]), self.tok_emb)
                loss_mtp = F.cross_entropy(mtp_logits.reshape(-1, self.cfg.vocab_size), targets[:, 1:].reshape(-1))
                loss = loss + mtp_weight * loss_mtp
        return logits, loss

    def ordered_aphelion_params(self) -> list[nn.Parameter]:
        """Exact C++ field-major `for_each_v0_weight` order for binary APCK/RCKP interoperability."""
        if self.cfg.arch_variant != "v0":
            raise ValueError("APCK/RCKP binary layout requires arch_variant='v0'")
        params: list[nn.Parameter] = [self.tok_emb, self.final_norm.weight]
        for attr in ("attn_norm", "wq", "wk", "wv", "wo", "q_norm", "k_norm", "ffn_norm", "w_gate", "w_up", "w_down"):
            for b in self.layers:
                params.append(getattr(b, attr).weight)
        return params


class RouterHead(nn.Module):
    """Exact 1-to-1 parity with C++ router_head.cu: bidirectional K-option interactor + pointer Q/K."""

    def __init__(self, cfg: RouterConfig):
        super().__init__()
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads
        self.layers = nn.ModuleList([self._make_layer() for _ in range(cfg.n_layers)])
        self.ptr_q_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ptr_k_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.w_ptr_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_ptr_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _make_layer(self) -> nn.ModuleDict:
        c = self.cfg
        return nn.ModuleDict({
            "attn_norm": RMSNorm(c.d_model, c.rms_eps),
            "wq": nn.Linear(c.d_model, c.d_model, bias=False),
            "wk": nn.Linear(c.d_model, c.d_model, bias=False),
            "wv": nn.Linear(c.d_model, c.d_model, bias=False),
            "wo": nn.Linear(c.d_model, c.d_model, bias=False),
            "ffn_norm": RMSNorm(c.d_model, c.rms_eps),
            "w_gate": nn.Linear(c.d_model, c.d_ff, bias=False),
            "w_up": nn.Linear(c.d_model, c.d_ff, bias=False),
            "w_down": nn.Linear(c.d_ff, c.d_model, bias=False),
        })

    def _step_layers(self, x: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        H = self.cfg.n_heads
        for lyr in self.layers:
            hn = lyr["attn_norm"](x)
            q = lyr["wq"](hn).view(B, K, H, self.d_head).transpose(1, 2)
            k = lyr["wk"](hn).view(B, K, H, self.d_head).transpose(1, 2)
            v = lyr["wv"](hn).view(B, K, H, self.d_head).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).contiguous().view(B, K, D)
            x = x + lyr["wo"](attn)
            fn = lyr["ffn_norm"](x)
            x = x + lyr["w_down"](F.silu(lyr["w_gate"](fn)) * lyr["w_up"](fn))
        return x

    def _score_pointer(self, decide_h: torch.Tensor, x_opts: torch.Tensor) -> torch.Tensor:
        D = x_opts.shape[-1]
        q_vec = self.w_ptr_q(self.ptr_q_norm(decide_h))
        k_vec = self.w_ptr_k(self.ptr_k_norm(x_opts))
        return torch.einsum("bd,bkd->bk", q_vec.float(), k_vec.float()) / math.sqrt(D)

    def forward_adaptive(
        self, decide_h: torch.Tensor, opt_h: torch.Tensor, halt_threshold: float = 0.0
    ) -> tuple[torch.Tensor, int]:
        x = opt_h
        R = max(1, int(self.cfg.n_think_steps))
        logits = torch.zeros(decide_h.shape[0], opt_h.shape[1], device=decide_h.device, dtype=torch.float32)
        steps_used = R
        for r in range(R):
            x = self._step_layers(x)
            if halt_threshold > 0.0 or r == R - 1:
                logits = self._score_pointer(decide_h, x)
                if halt_threshold > 0.0:
                    min_conf = float(F.softmax(logits, dim=-1).max(dim=-1).values.min().item())
                    if min_conf >= halt_threshold:
                        steps_used = r + 1
                        break
        return logits, steps_used

    def forward(self, decide_h: torch.Tensor, opt_h: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_adaptive(decide_h, opt_h, halt_threshold=0.0)
        return logits

    def ordered_router_params(self) -> list[nn.Parameter]:
        """Exact C++ field-major `for_each_router_weight` order."""
        params: list[nn.Parameter] = []
        for attr in ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w_gate", "w_up", "w_down"):
            for lyr in self.layers:
                params.append(lyr[attr].weight)
        params.extend([self.ptr_q_norm.weight, self.ptr_k_norm.weight, self.w_ptr_q.weight, self.w_ptr_k.weight])
        return params


# ---------------------------------------------------------------------------
# Muon-AdamW Optimizer
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    if G.norm() < 1e-12:
        return torch.zeros_like(G)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if transposed else X).to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(
        self, muon_params: Iterable[nn.Parameter], adamw_params: Iterable[nn.Parameter],
        lr: float = 3e-4, muon_lr: float | None = None, momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01, ns_steps: int = 5,
    ):
        groups = []
        muon_l, adam_l = list(muon_params), list(adamw_params)
        if muon_l:
            groups.append({"params": muon_l, "kind": "muon", "lr": muon_lr or (lr * 5.0)})
        if adam_l:
            groups.append({"params": adam_l, "kind": "adamw", "lr": lr})
        super().__init__(groups, dict(lr=lr, momentum=momentum, betas=betas, eps=eps, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group.get("kind") == "muon":
                beta, ns = group["momentum"], group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                    buf.mul_(beta).add_(p.grad)
                    upd = p.grad + beta * buf
                    if upd.ndim == 2:
                        orth = zeropower_via_newtonschulz5(upd, steps=ns)
                        p.mul_(1.0 - lr * wd).add_(orth, alpha=-lr * math.sqrt(max(1.0, p.size(0) / float(p.size(1)))))
                    else:
                        p.mul_(1.0 - lr * wd).add_(upd, alpha=-lr)
            else:
                b1, b2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st.update({"step": 0, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)})
                    st["step"] += 1
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.mul_(b1).add_(p.grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                    p.mul_(1.0 - lr * wd).addcdiv_(m / (1.0 - b1 ** st["step"]), (v / (1.0 - b2 ** st["step"])).sqrt().add_(eps), value=-lr)
        return loss


def build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    if name == "adamw":
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "tok_emb" not in n:
            muon_p.append(p)
        else:
            adamw_p.append(p)
    return MuonAdamW(muon_p, adamw_p, lr=lr, weight_decay=weight_decay)


# ---------------------------------------------------------------------------
# Bidirectional Binary Checkpoints (APCK & RCKP) + Shards + Backend
# ---------------------------------------------------------------------------

def save_apck(path: Path, model: AphelionV0, opt: torch.optim.Optimizer, step: int, lr: float, data_pos: int) -> None:
    params = model.ordered_aphelion_params()
    flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in params])
    m_flat = torch.cat([opt.state.get(p, {}).get("exp_avg", opt.state.get(p, {}).get("momentum_buffer", torch.zeros_like(p))).detach().float().cpu().reshape(-1) for p in params])
    v_flat = torch.cat([opt.state.get(p, {}).get("exp_avg_sq", torch.zeros_like(p)).detach().float().cpu().reshape(-1) for p in params])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<ii4xQf4xqQ", CKPT_MAGIC, step, 42, lr, flat.numel(), data_pos))
        fh.write(flat.numpy().tobytes())
        fh.write(m_flat.numpy().tobytes())
        fh.write(v_flat.numpy().tobytes())


def load_apck(path: Path, model: AphelionV0) -> tuple[int, float, int]:
    raw = path.read_bytes()
    magic, step, _seed, lr, n_params, data_pos = struct.unpack_from("<ii4xQf4xqQ", raw, 0)
    if magic != CKPT_MAGIC:
        raise ValueError(f"Bad APCK magic in {path}")
    params = model.ordered_aphelion_params()
    if n_params != sum(p.numel() for p in params):
        raise ValueError(f"APCK param mismatch: file={n_params}")
    w_floats = torch.tensor(struct.unpack_from(f"<{n_params}f", raw, 44), dtype=torch.float32)
    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(w_floats[off : off + n].view_as(p).to(p.device, dtype=p.dtype))
            off += n
    return int(step), float(lr), int(data_pos)


def save_rckp(path: Path, model: AphelionV0, router: RouterHead, temperature: float = 1.0, step: int = 0) -> None:
    v_params = model.ordered_aphelion_params()
    r_params = router.ordered_router_params()
    v_flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in v_params])
    r_flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in r_params])
    vc, rc = model.cfg, router.cfg
    hdr = struct.pack(
        RCKPT_HDR_FMT, RCKPT_MAGIC, 1, step, v_flat.numel(), r_flat.numel(), float(temperature),
        vc.n_layers, vc.d_model, vc.d_ff, vc.n_q_heads, vc.n_kv_heads, vc.d_head, vc.vocab_size,
        rc.n_layers, rc.d_model, rc.d_ff, rc.n_heads, max(1, int(rc.n_think_steps)), *([0] * 11),
    )
    assert len(hdr) == RCKPT_HDR_BYTES
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(hdr)
        fh.write(v_flat.numpy().tobytes())
        fh.write(r_flat.numpy().tobytes())


def load_rckp(path: Path, model: AphelionV0, router: RouterHead) -> tuple[float, int]:
    raw = path.read_bytes()
    vals = struct.unpack_from(RCKPT_HDR_FMT, raw, 0)
    magic, version, step, v0_n, r_n, temp = vals[:6]
    dims = vals[6:17]
    r_think = vals[17]
    if magic != RCKPT_MAGIC or version != 1:
        raise ValueError(f"Bad RCKP header in {path}")
    vc, rc = model.cfg, router.cfg
    expected_dims = (vc.n_layers, vc.d_model, vc.d_ff, vc.n_q_heads, vc.n_kv_heads, vc.d_head, vc.vocab_size,
                     rc.n_layers, rc.d_model, rc.d_ff, rc.n_heads)
    if dims != expected_dims:
        raise ValueError(f"RCKP dim mismatch: file={dims} != model={expected_dims}")
    v_params = model.ordered_aphelion_params()
    r_params = router.ordered_router_params()
    if v0_n != sum(p.numel() for p in v_params) or r_n != sum(p.numel() for p in r_params):
        raise ValueError("RCKP float count mismatch")
    all_f = torch.tensor(struct.unpack_from(f"<{v0_n + r_n}f", raw, RCKPT_HDR_BYTES), dtype=torch.float32)
    off = 0
    with torch.no_grad():
        for p in v_params + r_params:
            n = p.numel()
            p.copy_(all_f[off : off + n].view_as(p).to(p.device, dtype=p.dtype))
            off += n
    if r_think > 0:
        router.cfg.n_think_steps = int(r_think)
    return float(temp), int(step)


def detect_backend(requested: str) -> tuple[str, Any, torch.device]:
    if requested in ("tpu", "auto"):
        try:
            import torch_xla.core.xla_model as xm  # type: ignore

            return "tpu", xm, xm.xla_device()
        except ImportError:
            if requested == "tpu":
                raise RuntimeError("--device tpu requested, but torch_xla is not installed")
    if requested in ("cuda", "auto") and torch.cuda.is_available():
        return "cuda", None, torch.device("cuda")
    return "cpu", None, torch.device("cpu")


def load_apds_shard(path: Path) -> tuple[torch.Tensor, int]:
    raw = path.read_bytes()
    magic, version, num_tok, vocab_size = struct.unpack_from("<IIQI", raw, 0)
    if magic != SHARD_MAGIC or version != 1:
        raise ValueError(f"Invalid APDS shard header in {path}")
    return torch.tensor(struct.unpack_from(f"<{num_tok}H", raw, SHARD_HEADER_BYTES), dtype=torch.long), int(vocab_size)


def load_rbin_shard(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = path.read_bytes()
    magic, version, n_samples, seq_len, n_opts = struct.unpack_from("<IIQII", raw, 0)
    if magic != ROUTER_MAGIC or version != 1:
        raise ValueError(f"Invalid RBIN header in {path}")
    rec_fmt = f"<ii{n_opts}i{seq_len}H"
    rec_size = struct.calcsize(rec_fmt)
    toks, decs, opts, tgts = [], [], [], []
    off = ROUTER_HEADER_BYTES
    for _ in range(n_samples):
        vals = struct.unpack_from(rec_fmt, raw, off)
        off += rec_size
        decs.append(vals[0])
        tgts.append(vals[1])
        opts.append(vals[2 : 2 + n_opts])
        toks.append(vals[2 + n_opts :])
    return torch.tensor(toks, dtype=torch.long), torch.tensor(decs, dtype=torch.long), torch.tensor(opts, dtype=torch.long), torch.tensor(tgts, dtype=torch.long)


def wsd_lr(step: int, total: int, warmup: int, decay: int, max_lr: float) -> float:
    if warmup > 0 and step <= warmup:
        return max_lr * (step / warmup)
    decay_start = total - decay
    if decay > 0 and step > decay_start:
        return max_lr * (max(0, total - step) / decay)
    return max_lr


def main() -> int:
    parser = argparse.ArgumentParser(description="Aphelion-Gate 2026 Portable Trainer (GPU / CPU / TPU)")
    parser.add_argument("--mode", choices=["pretrain", "router"], default="pretrain")
    parser.add_argument("--device", choices=["auto", "cuda", "tpu", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--arch", choices=["15m", "200m"], default="15m")
    parser.add_argument("--arch-variant", choices=["v0", "v1_modern", "v2_2026"], default="v2_2026")
    parser.add_argument("--think-steps", type=int, default=1)
    parser.add_argument("--mtp-weight", type=float, default=0.2)
    parser.add_argument("--optimizer", choices=["muon_adamw", "adamw"], default="muon_adamw")
    parser.add_argument("--vocab-size", type=int, default=0)
    parser.add_argument("--shard", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--decay", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ckpt-out", default="")
    parser.add_argument("--rckp-out", default="")
    parser.add_argument("--pt-out", default="")
    args = parser.parse_args()

    backend, xm, device = detect_backend(args.device)
    amp_dtype = (
        (torch.bfloat16 if (backend == "tpu" or (backend == "cuda" and torch.cuda.is_bf16_supported())) else (torch.float16 if backend == "cuda" else torch.float32))
        if args.dtype == "auto" else {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    )
    cfg = V0Config.gatecore_200m(args.arch_variant) if args.arch == "200m" else V0Config.proxy_15m(args.arch_variant)
    if args.vocab_size > 0:
        cfg.vocab_size = args.vocab_size

    shard_path = Path(args.shard)
    if args.mode == "pretrain":
        tokens, shard_vocab = load_apds_shard(shard_path)
        if args.vocab_size == 0:
            cfg.vocab_size = max(cfg.vocab_size, shard_vocab)
    else:
        r_tok, r_dec, r_opt, r_tgt = load_rbin_shard(shard_path)
        if args.vocab_size == 0:
            cfg.vocab_size = max(cfg.vocab_size, int(r_tok.max().item()) + 1)

    model = AphelionV0(cfg).to(device)
    router = None
    container = nn.ModuleDict({"backbone": model})
    if args.mode == "router":
        rcfg = RouterConfig(n_layers=2, d_model=cfg.d_model, d_ff=cfg.d_ff, n_heads=cfg.n_q_heads, n_think_steps=max(1, args.think_steps), rms_eps=cfg.rms_eps)
        router = RouterHead(rcfg).to(device)
        container["router"] = router

    opt = build_optimizer(container, args.optimizer, args.lr)
    scaler = torch.amp.GradScaler("cuda") if (backend == "cuda" and amp_dtype == torch.float16) else None
    n_params = sum(p.numel() for p in container.parameters())
    print(f"[PortableTrain] backend={backend} dtype={amp_dtype} arch={args.arch}({args.arch_variant}) opt={args.optimizer} mtp={args.mtp_weight} think={args.think_steps} params={n_params/1e6:.2f}M mode={args.mode}", flush=True)

    t0, pos = time.monotonic(), 0
    for step in range(1, args.steps + 1):
        cur_lr = wsd_lr(step, args.steps, args.warmup, args.decay, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * (5.0 if pg.get("kind") == "muon" else 1.0)
        opt.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda" if backend == "cuda" else "cpu", dtype=amp_dtype, enabled=(amp_dtype != torch.float32 and backend != "tpu")):
            if args.mode == "pretrain":
                bt = args.batch_size * args.seq_len
                if pos + bt + 1 > tokens.numel():
                    pos = 0
                x = tokens[pos : pos + bt].view(args.batch_size, args.seq_len).to(device)
                y = tokens[pos + 1 : pos + bt + 1].view(args.batch_size, args.seq_len).to(device)
                pos += bt
                _, loss = model(x, y, mtp_weight=args.mtp_weight)
            else:
                idx = torch.arange(pos, pos + args.batch_size) % r_tok.size(0)
                pos = (pos + args.batch_size) % r_tok.size(0)
                btok, bdec, bopt, btgt = r_tok[idx].to(device), r_dec[idx].to(device), r_opt[idx].to(device), r_tgt[idx].to(device)
                h = model.encode_hidden(btok)
                b_ar = torch.arange(btok.size(0), device=device)
                logits = router(h[b_ar, bdec], h[b_ar[:, None], bopt])  # type: ignore[misc]
                loss = F.cross_entropy(logits, btgt)

        params_all = list(container.parameters())
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params_all, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_all, 1.0)
            if xm is not None:
                xm.optimizer_step(opt)
                xm.mark_step()
            else:
                opt.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[step {step:4d}/{args.steps}] loss={loss.item():.4f} lr={cur_lr:.2e} elapsed={max(time.monotonic()-t0, 1e-6):.1f}s", flush=True)

    if args.ckpt_out and args.mode == "pretrain" and args.arch_variant == "v0":
        save_apck(Path(args.ckpt_out), model, opt, args.steps, args.lr, pos)
        print(f"[PortableTrain] saved APCK -> {args.ckpt_out}", flush=True)
    if args.rckp_out and args.mode == "router" and args.arch_variant == "v0" and router is not None:
        save_rckp(Path(args.rckp_out), model, router, temperature=1.0, step=args.steps)
        print(f"[PortableTrain] saved RCKP -> {args.rckp_out}", flush=True)
    if args.pt_out:
        Path(args.pt_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"v0_cfg": cfg.__dict__, "router_cfg": router.cfg.__dict__ if router is not None else None,
                    "backbone": model.state_dict(), "router": router.state_dict() if router is not None else None, "temperature": 1.0}, args.pt_out)
        print(f"[PortableTrain] saved PyTorch bundle -> {args.pt_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
