#!/usr/bin/env python3
"""Universal Aphelion-Gate trainer for GPU, CPU, and TPU (PyTorch + torch_xla).

Supports binary V0 (APCK/APDS/RBIN compatible), modern V1 (Value Residual + Gated Attention),
Recurrent Latent-CoT with adaptive early-exit halting, and Muon-AdamW optimization.
"""

from __future__ import annotations

import argparse
import math
import os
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
    arch_variant: str = "v0"  # "v0" | "v1_modern"

    @classmethod
    def proxy_15m(cls, arch_variant: str = "v0") -> "V0Config":
        return cls(arch_variant=arch_variant)

    @classmethod
    def gatecore_200m(cls, arch_variant: str = "v0") -> "V0Config":
        return cls(
            n_layers=28,
            d_model=768,
            d_ff=2048,
            n_q_heads=12,
            n_kv_heads=4,
            d_head=64,
            vocab_size=32768,
            max_seq_len=4096,
            swa_window=512,
            swa_period=4,
            arch_variant=arch_variant,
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
    """Split-half RoPE matching rope_qknorm.cu: x shape [B, T, H, D]."""
    _, T, _, D = x.shape
    half = D // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / D))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)[None, :, None, :]
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    xf = x.float()
    x0, x1 = xf[..., :half], xf[..., half:]
    out = torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)
    return out.to(x.dtype)


class V0Block(nn.Module):
    def __init__(self, cfg: V0Config, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_modern = cfg.arch_variant == "v1_modern"
        self.use_swa = (cfg.swa_period > 0) and ((layer_idx + 1) % cfg.swa_period != 0)
        q_dim = cfg.n_q_heads * cfg.d_head
        kv_dim = cfg.n_kv_heads * cfg.d_head
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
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

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        c = self.cfg
        h = self.attn_norm(x)
        q = self.wq(h).view(B, T, c.n_q_heads, c.d_head)
        k = self.wk(h).view(B, T, c.n_kv_heads, c.d_head)
        v_raw = self.wv(h).view(B, T, c.n_kv_heads, c.d_head)
        v = v_raw
        if self.v_res_alpha is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_alpha).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = apply_rope_neox(self.q_norm(q), c.rope_theta)
        k = apply_rope_neox(self.k_norm(k), c.rope_theta)

        rep = c.n_q_heads // c.n_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=2)
            v = v.repeat_interleave(rep, dim=2)

        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        if self.use_swa and T > c.swa_window:
            idx = torch.arange(T, device=x.device)
            mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < c.swa_window)
            scores = torch.matmul(q_t.float(), k_t.float().transpose(-2, -1)) / math.sqrt(c.d_head)
            scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
            probs = F.softmax(scores, dim=-1).to(x.dtype)
            attn = torch.matmul(probs, v_t)
        else:
            attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)

        attn = attn.transpose(1, 2)  # [B, T, H, d_head]
        if self.w_attn_gate is not None:
            attn_gate = torch.sigmoid(self.w_attn_gate(h)).unsqueeze(-1).to(attn.dtype)
            attn = attn * attn_gate
        attn = attn.contiguous().view(B, T, c.n_q_heads * c.d_head)
        x = x + self.wo(attn)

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

    def encode_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        x = F.embedding(idx, self.tok_emb)
        v0: torch.Tensor | None = None
        for i, blk in enumerate(self.layers):
            x, v_raw = blk(x, v0=v0)
            if i == 0:
                v0 = v_raw
        return self.final_norm(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.encode_hidden(idx)
        logits = F.linear(h, self.tok_emb)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size), targets.view(-1))
        return logits, loss

    def ordered_aphelion_params(self) -> list[nn.Parameter]:
        """Exact C++ field-major `for_each_v0_weight` order for binary APCK interoperability."""
        if self.cfg.arch_variant != "v0":
            raise ValueError("APCK binary layout strictly requires arch_variant='v0'")
        params: list[nn.Parameter] = [self.tok_emb, self.final_norm.weight]
        for attr in ("attn_norm", "wq", "wk", "wv", "wo", "q_norm", "k_norm", "ffn_norm", "w_gate", "w_up", "w_down"):
            for b in self.layers:
                params.append(getattr(b, attr).weight)
        return params


class RouterHead(nn.Module):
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
        B, N, D = x.shape
        H = self.cfg.n_heads
        for lyr in self.layers:
            hn = lyr["attn_norm"](x)
            q = lyr["wq"](hn).view(B, N, H, self.d_head).transpose(1, 2)
            k = lyr["wk"](hn).view(B, N, H, self.d_head).transpose(1, 2)
            v = lyr["wv"](hn).view(B, N, H, self.d_head).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn = attn.transpose(1, 2).contiguous().view(B, N, D)
            x = x + lyr["wo"](attn)
            fn = lyr["ffn_norm"](x)
            x = x + lyr["w_down"](F.silu(lyr["w_gate"](fn)) * lyr["w_up"](fn))
        return x

    def _score_pointer(self, x: torch.Tensor) -> torch.Tensor:
        D = x.shape[-1]
        q_vec = self.w_ptr_q(self.ptr_q_norm(x[:, 0, :]))
        k_vec = self.w_ptr_k(self.ptr_k_norm(x[:, 1:, :]))
        return torch.einsum("bd,bkd->bk", q_vec.float(), k_vec.float()) / math.sqrt(D)

    def forward_adaptive(
        self, decide_h: torch.Tensor, opt_h: torch.Tensor, halt_threshold: float = 0.0
    ) -> tuple[torch.Tensor, int]:
        x = torch.cat([decide_h.unsqueeze(1), opt_h], dim=1)
        R = max(1, int(self.cfg.n_think_steps))
        logits = torch.zeros(decide_h.shape[0], opt_h.shape[1], device=decide_h.device, dtype=torch.float32)
        steps_used = R
        for r in range(R):
            x = self._step_layers(x)
            if halt_threshold > 0.0 or r == R - 1:
                logits = self._score_pointer(x)
                if halt_threshold > 0.0:
                    min_conf = float(F.softmax(logits, dim=-1).max(dim=-1).values.min().item())
                    if min_conf >= halt_threshold:
                        steps_used = r + 1
                        break
        return logits, steps_used

    def forward(self, decide_h: torch.Tensor, opt_h: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_adaptive(decide_h, opt_h, halt_threshold=0.0)
        return logits


# ---------------------------------------------------------------------------
# Muon-AdamW Hybrid Optimizer (Orthogonalized 2D Momentum + AdamW 1D/Emb)
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization of 2D matrix gradients."""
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
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Applies Newton-Schulz Muon to 2D hidden weights and AdamW to embeddings/1D params."""

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adamw_params: Iterable[nn.Parameter],
        lr: float = 3e-4,
        muon_lr: float | None = None,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        muon_list = list(muon_params)
        adamw_list = list(adamw_params)
        defaults = dict(lr=lr, muon_lr=muon_lr or (lr * 5.0), momentum=momentum, betas=betas, eps=eps, weight_decay=weight_decay, ns_steps=ns_steps)
        groups = []
        if muon_list:
            groups.append({"params": muon_list, "kind": "muon", "lr": muon_lr or (lr * 5.0)})
        if adamw_list:
            groups.append({"params": adamw_list, "kind": "adamw", "lr": lr})
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            lr = group["lr"]
            wd = group["weight_decay"]
            if kind == "muon":
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    update = g + beta * buf
                    if update.ndim == 2:
                        orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                        scale = math.sqrt(max(1.0, p.size(0) / float(p.size(1))))
                        p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-lr * scale)
                    else:
                        p.mul_(1.0 - lr * wd).add_(update, alpha=-lr)
            else:
                b1, b2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss


def build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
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
# Checkpoint, Shard I/O & Backend Detection
# ---------------------------------------------------------------------------

def save_apck(path: Path, model: AphelionV0, opt: torch.optim.Optimizer, step: int, lr: float, data_pos: int) -> None:
    params = model.ordered_aphelion_params()
    flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in params])
    m_list, v_list = [], []
    for p in params:
        st = opt.state.get(p, {})
        m = st.get("exp_avg", st.get("momentum_buffer", torch.zeros_like(p))).detach().float().cpu().reshape(-1)
        v = st.get("exp_avg_sq", torch.zeros_like(p)).detach().float().cpu().reshape(-1)
        m_list.append(m)
        v_list.append(v)
    m_flat = torch.cat(m_list)
    v_flat = torch.cat(v_list)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = struct.pack("<ii4xQf4xqQ", CKPT_MAGIC, step, 42, lr, flat.numel(), data_pos)
    with path.open("wb") as fh:
        fh.write(meta)
        fh.write(flat.numpy().tobytes())
        fh.write(m_flat.numpy().tobytes())
        fh.write(v_flat.numpy().tobytes())


def load_apck(path: Path, model: AphelionV0) -> tuple[int, float, int]:
    raw = path.read_bytes()
    magic, step, _seed, lr, n_params, data_pos = struct.unpack_from("<ii4xQf4xqQ", raw, 0)
    if magic != CKPT_MAGIC:
        raise ValueError(f"Bad APCK magic in {path}")
    params = model.ordered_aphelion_params()
    total = sum(p.numel() for p in params)
    if n_params != total:
        raise ValueError(f"APCK param count mismatch: file={n_params}, model={total}")
    w_floats = torch.tensor(struct.unpack_from(f"<{n_params}f", raw, 44), dtype=torch.float32)
    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(w_floats[off : off + n].view_as(p).to(p.device, dtype=p.dtype))
            off += n
    return int(step), float(lr), int(data_pos)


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
    ids = struct.unpack_from(f"<{num_tok}H", raw, SHARD_HEADER_BYTES)
    return torch.tensor(ids, dtype=torch.long), int(vocab_size)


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
    return (
        torch.tensor(toks, dtype=torch.long),
        torch.tensor(decs, dtype=torch.long),
        torch.tensor(opts, dtype=torch.long),
        torch.tensor(tgts, dtype=torch.long),
    )


def wsd_lr(step: int, total: int, warmup: int, decay: int, max_lr: float) -> float:
    if warmup > 0 and step <= warmup:
        return max_lr * (step / warmup)
    decay_start = total - decay
    if decay > 0 and step > decay_start:
        rem = max(0, total - step)
        return max_lr * (rem / decay)
    return max_lr


def main() -> int:
    parser = argparse.ArgumentParser(description="Aphelion-Gate Portable Trainer (GPU / CPU / TPU)")
    parser.add_argument("--mode", choices=["pretrain", "router"], default="pretrain")
    parser.add_argument("--device", choices=["auto", "cuda", "tpu", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--arch", choices=["15m", "200m"], default="15m")
    parser.add_argument("--arch-variant", choices=["v0", "v1_modern"], default="v0")
    parser.add_argument("--think-steps", type=int, default=1)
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
    parser.add_argument("--pt-out", default="")
    args = parser.parse_args()

    backend, xm, device = detect_backend(args.device)
    if args.dtype == "auto":
        if backend == "tpu":
            amp_dtype = torch.bfloat16
        elif backend == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            amp_dtype = torch.float32
    else:
        amp_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]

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
        max_id = int(r_tok.max().item()) + 1
        if args.vocab_size == 0 and max_id > cfg.vocab_size:
            cfg.vocab_size = max_id

    model = AphelionV0(cfg).to(device)
    router = None
    container = nn.ModuleDict({"backbone": model})
    if args.mode == "router":
        rcfg = RouterConfig(
            n_layers=2, d_model=cfg.d_model, d_ff=cfg.d_ff,
            n_heads=cfg.n_q_heads, n_think_steps=max(1, args.think_steps), rms_eps=cfg.rms_eps,
        )
        router = RouterHead(rcfg).to(device)
        container["router"] = router

    opt = build_optimizer(container, args.optimizer, args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda") if (backend == "cuda" and amp_dtype == torch.float16) else None
    n_params = sum(p.numel() for p in container.parameters())
    print(
        f"[PortableTrain] backend={backend} dtype={amp_dtype} arch={args.arch}({args.arch_variant}) "
        f"opt={args.optimizer} think={args.think_steps} params={n_params/1e6:.2f}M mode={args.mode}",
        flush=True,
    )

    t0 = time.monotonic()
    pos = 0
    for step in range(1, args.steps + 1):
        cur_lr = wsd_lr(step, args.steps, args.warmup, args.decay, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * (5.0 if pg.get("kind") == "muon" else 1.0)
        opt.zero_grad(set_to_none=True)

        if args.mode == "pretrain":
            bt = args.batch_size * args.seq_len
            if pos + bt + 1 > tokens.numel():
                pos = 0
            x = tokens[pos : pos + bt].view(args.batch_size, args.seq_len).to(device)
            y = tokens[pos + 1 : pos + bt + 1].view(args.batch_size, args.seq_len).to(device)
            pos += bt
            with torch.autocast(device_type="cuda" if backend == "cuda" else "cpu", dtype=amp_dtype, enabled=(amp_dtype != torch.float32 and backend != "tpu")):
                _, loss = model(x, y)
        else:
            idx = torch.arange(pos, pos + args.batch_size) % r_tok.size(0)
            pos = (pos + args.batch_size) % r_tok.size(0)
            btok = r_tok[idx].to(device)
            bdec = r_dec[idx].to(device)
            bopt = r_opt[idx].to(device)
            btgt = r_tgt[idx].to(device)
            with torch.autocast(device_type="cuda" if backend == "cuda" else "cpu", dtype=amp_dtype, enabled=(amp_dtype != torch.float32 and backend != "tpu")):
                h = model.encode_hidden(btok)
                b_ar = torch.arange(btok.size(0), device=device)
                decide_h = h[b_ar, bdec]
                opt_h = h[b_ar[:, None], bopt]
                logits = router(decide_h, opt_h)  # type: ignore[misc]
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
            elapsed = max(time.monotonic() - t0, 1e-6)
            print(f"[step {step:4d}/{args.steps}] loss={loss.item():.4f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s", flush=True)

    if args.ckpt_out and args.mode == "pretrain" and args.arch_variant == "v0":
        save_apck(Path(args.ckpt_out), model, opt, args.steps, args.lr, pos)
        print(f"[PortableTrain] saved APCK checkpoint -> {args.ckpt_out}", flush=True)
    if args.pt_out:
        Path(args.pt_out).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "v0_cfg": cfg.__dict__,
            "router_cfg": router.cfg.__dict__ if router is not None else None,
            "backbone": model.state_dict(),
            "router": router.state_dict() if router is not None else None,
            "temperature": 1.0,
        }
        torch.save(payload, args.pt_out)
        print(f"[PortableTrain] saved PyTorch checkpoint -> {args.pt_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
