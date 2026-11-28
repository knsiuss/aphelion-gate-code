#!/usr/bin/env python3
# Generates FP64 reference vectors for CUDA kernel parity tests.

import argparse
import os
import struct
import numpy as np


def gen_rmsnorm(out_dir: str, n: int = 128, c: int = 256, eps: float = 1e-6) -> None:
    rng = np.random.default_rng(42)
    x_f32 = rng.standard_normal((n, c)).astype(np.float32)
    w_f32 = (1.0 + 0.1 * rng.standard_normal((c,))).astype(np.float32)
    dy_f32 = rng.standard_normal((n, c)).astype(np.float32)

    x, w, dy = x_f32.astype(np.float64), w_f32.astype(np.float64), dy_f32.astype(np.float64)
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1) + eps)
    x_hat = x * rstd[:, None]
    out = x_hat * w[None, :]
    dw = np.sum(dy * x_hat, axis=0)
    m = dy * w[None, :]
    dx = rstd[:, None] * (m - x_hat * np.mean(m * x_hat, axis=-1, keepdims=True))

    with open(os.path.join(out_dir, "rmsnorm.bin"), "wb") as f:
        f.write(struct.pack("<iiif", 0x41504831, n, c, eps))
        for arr in (x_f32, w_f32, dy_f32, out, rstd, dx, dw):
            f.write(arr.astype(np.float32).tobytes())


def gen_gemm(out_dir: str, m: int = 64, n: int = 128, k: int = 256) -> None:
    rng = np.random.default_rng(43)
    x_f32 = rng.standard_normal((m, k)).astype(np.float32)
    w_f32 = (0.1 * rng.standard_normal((n, k))).astype(np.float32)
    dy_f32 = rng.standard_normal((m, n)).astype(np.float32)

    x, w, dy = x_f32.astype(np.float64), w_f32.astype(np.float64), dy_f32.astype(np.float64)
    y, dx, dw = x @ w.T, dy @ w, dy.T @ x

    with open(os.path.join(out_dir, "gemm.bin"), "wb") as f:
        f.write(struct.pack("<iiii", 0x41504832, m, n, k))
        for arr in (x_f32, w_f32, dy_f32, y, dx, dw):
            f.write(arr.astype(np.float32).tobytes())


def gen_swiglu(out_dir: str, numel: int = 32768) -> None:
    rng = np.random.default_rng(44)
    gate_f32 = rng.standard_normal((numel,)).astype(np.float32)
    up_f32 = rng.standard_normal((numel,)).astype(np.float32)
    dout_f32 = rng.standard_normal((numel,)).astype(np.float32)

    g, u, dy = gate_f32.astype(np.float64), up_f32.astype(np.float64), dout_f32.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-g))
    silu = g * sig
    out, d_up, d_gate = silu * u, dy * silu, dy * u * sig * (1.0 + g * (1.0 - sig))

    with open(os.path.join(out_dir, "swiglu.bin"), "wb") as f:
        f.write(struct.pack("<ii", 0x41504833, numel))
        for arr in (gate_f32, up_f32, dout_f32, out, d_gate, d_up):
            f.write(arr.astype(np.float32).tobytes())


def gen_rope_qknorm(out_dir: str, b: int = 2, t: int = 16, h: int = 4, d: int = 64,
                    eps: float = 1e-6, theta: float = 10000.0) -> None:
    rng = np.random.default_rng(45)
    x_f32 = rng.standard_normal((b, t, h, d)).astype(np.float32)
    w_f32 = (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32)
    dout_f32 = rng.standard_normal((b, t, h, d)).astype(np.float32)

    x, w, dout = x_f32.astype(np.float64), w_f32.astype(np.float64), dout_f32.astype(np.float64)
    half = d // 2
    angles = np.arange(t, dtype=np.float64)[:, None] * (1.0 / (theta ** (2.0 * np.arange(half, dtype=np.float64) / d)))[None, :]
    cos, sin = np.cos(angles)[None, :, None, :], np.sin(angles)[None, :, None, :]

    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1) + eps)
    x_hat = x * rstd[..., None]
    xn = x_hat * w[None, None, None, :]
    out = np.concatenate([xn[..., :half] * cos - xn[..., half:] * sin,
                          xn[..., :half] * sin + xn[..., half:] * cos], axis=-1)

    dy_norm = np.concatenate([dout[..., :half] * cos + dout[..., half:] * sin,
                              -dout[..., :half] * sin + dout[..., half:] * cos], axis=-1)
    dw = np.sum(dy_norm * x_hat, axis=(0, 1, 2))
    m = dy_norm * w[None, None, None, :]
    dx = rstd[..., None] * (m - x_hat * np.mean(m * x_hat, axis=-1, keepdims=True))

    with open(os.path.join(out_dir, "rope_qknorm.bin"), "wb") as f:
        f.write(struct.pack("<iiiiiff", 0x41504834, b, t, h, d, eps, theta))
        for arr in (x_f32, w_f32, dout_f32, out, rstd, dx, dw):
            f.write(arr.astype(np.float32).tobytes())


def gen_attention(out_dir: str, b: int = 2, t: int = 24, h_q: int = 4, h_kv: int = 2,
                  d: int = 64, prefix_len: int = 10, window_size: int = 8) -> None:
    rng = np.random.default_rng(46)
    q_f32 = rng.standard_normal((b, t, h_q, d)).astype(np.float32)
    k_f32 = rng.standard_normal((b, t, h_kv, d)).astype(np.float32)
    v_f32 = rng.standard_normal((b, t, h_kv, d)).astype(np.float32)
    dout_f32 = rng.standard_normal((b, t, h_q, d)).astype(np.float32)

    q = q_f32.astype(np.float64).transpose(0, 2, 1, 3)
    k_raw = k_f32.astype(np.float64).transpose(0, 2, 1, 3)
    v_raw = v_f32.astype(np.float64).transpose(0, 2, 1, 3)
    dout = dout_f32.astype(np.float64).transpose(0, 2, 1, 3)

    rep = h_q // h_kv
    k, v = np.repeat(k_raw, rep, axis=1), np.repeat(v_raw, rep, axis=1)
    scale = 1.0 / np.sqrt(d)

    ti, ji = np.arange(t)[:, None], np.arange(t)[None, :]
    swa_ok = (ji <= ti) & ((window_size <= 0) | (ji >= ti - window_size + 1))
    mask = swa_ok | ((ti < prefix_len) & (ji < prefix_len))

    scores = np.where(mask[None, None, :, :], (q @ k.transpose(0, 1, 3, 2)) * scale, -1e30)
    m = np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores - m)
    l = np.sum(exp_s, axis=-1, keepdims=True)
    p = exp_s / l
    lse, out = (m + np.log(l)).squeeze(-1), p @ v

    delta = np.sum(dout * out, axis=-1, keepdims=True)
    ds = p * ((dout @ v.transpose(0, 1, 3, 2)) - delta) * scale
    dq = ds @ k
    dk = (ds.transpose(0, 1, 3, 2) @ q).reshape(b, h_kv, rep, t, d).sum(axis=2)
    dv = (p.transpose(0, 1, 3, 2) @ dout).reshape(b, h_kv, rep, t, d).sum(axis=2)

    with open(os.path.join(out_dir, "attention.bin"), "wb") as f:
        f.write(struct.pack("<iiiiiiii", 0x41504835, b, t, h_q, h_kv, d, prefix_len, window_size))
        for arr in (q_f32, k_f32, v_f32, dout_f32,
                    out.transpose(0, 2, 1, 3), lse,
                    dq.transpose(0, 2, 1, 3), dk.transpose(0, 2, 1, 3),
                    dv.transpose(0, 2, 1, 3)):
            f.write(arr.astype(np.float32).tobytes())


def gen_chunked_ce(out_dir: str, n: int = 16, d: int = 64, v: int = 128,
                   chunk_rows: int = 4) -> None:
    rng = np.random.default_rng(47)
    h_f32 = (0.2 * rng.standard_normal((n, d))).astype(np.float32)
    w_f32 = (0.2 * rng.standard_normal((v, d))).astype(np.float32)
    targets = rng.integers(0, v, size=(n,), dtype=np.int32)

    h, w = h_f32.astype(np.float64), w_f32.astype(np.float64)
    logits = h @ w.T
    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits_shift) / np.sum(np.exp(logits_shift), axis=-1, keepdims=True)
    loss = -np.mean(np.log(probs[np.arange(n), targets] + 1e-30))
    d_logits = probs.copy()
    d_logits[np.arange(n), targets] -= 1.0
    d_logits /= n
    d_h, d_w = d_logits @ w, d_logits.T @ h

    with open(os.path.join(out_dir, "chunked_ce.bin"), "wb") as f:
        f.write(struct.pack("<iiiii", 0x41504836, n, d, v, chunk_rows))
        f.write(targets.tobytes())
        for arr in (h_f32, w_f32, np.array([loss], dtype=np.float64), d_h, d_w):
            f.write(arr.astype(np.float32).tobytes())


def gen_adamw(out_dir: str, numel: int = 1024, lr: float = 1e-3,
              beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
              wd: float = 0.01, step: int = 3) -> None:
    rng = np.random.default_rng(48)
    p0 = rng.standard_normal((numel,)).astype(np.float32)
    m0 = (0.1 * rng.standard_normal((numel,))).astype(np.float32)
    v0 = np.abs(0.05 * rng.standard_normal((numel,))).astype(np.float32)
    g = rng.standard_normal((numel,)).astype(np.float32)

    p, m, v, gf = p0.astype(np.float64), m0.astype(np.float64), v0.astype(np.float64), g.astype(np.float64)
    m_new = beta1 * m + (1.0 - beta1) * gf
    v_new = beta2 * v + (1.0 - beta2) * gf * gf
    p_new = p - lr * wd * p - lr * ((m_new / (1.0 - beta1 ** step)) / (np.sqrt(v_new / (1.0 - beta2 ** step)) + eps))

    with open(os.path.join(out_dir, "adamw.bin"), "wb") as f:
        f.write(struct.pack("<iifffffi", 0x41504837, numel, lr, beta1, beta2, eps, wd, step))
        for arr in (p0, m0, v0, g, p_new, m_new, v_new):
            f.write(arr.astype(np.float32).tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/tmp/aphelion_oracles")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    gen_rmsnorm(args.out_dir)
    gen_gemm(args.out_dir)
    gen_swiglu(args.out_dir)
    gen_rope_qknorm(args.out_dir)
    gen_attention(args.out_dir)
    gen_chunked_ce(args.out_dir)
    gen_adamw(args.out_dir)
    print(f"[OK] Wrote all 7 kernel oracles to {args.out_dir}")