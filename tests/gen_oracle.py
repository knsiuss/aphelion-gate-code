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
    mean_dot = np.mean(m * x_hat, axis=-1, keepdims=True)
    dx = rstd[:, None] * (m - x_hat * mean_dot)

    path = os.path.join(out_dir, "rmsnorm.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<iiif", 0x41504831, n, c, eps))
        for arr in (x_f32, w_f32, dy_f32, out, rstd, dx, dw):
            f.write(arr.astype(np.float32).tobytes())


def gen_gemm(out_dir: str, m: int = 64, n: int = 128, k: int = 256) -> None:
    rng = np.random.default_rng(43)
    x_f32 = rng.standard_normal((m, k)).astype(np.float32)
    w_f32 = (0.1 * rng.standard_normal((n, k))).astype(np.float32)
    dy_f32 = rng.standard_normal((m, n)).astype(np.float32)

    x, w, dy = x_f32.astype(np.float64), w_f32.astype(np.float64), dy_f32.astype(np.float64)
    y = x @ w.T
    dx = dy @ w
    dw = dy.T @ x

    path = os.path.join(out_dir, "gemm.bin")
    with open(path, "wb") as f:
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
    out = silu * u
    d_up = dy * silu
    d_gate = dy * u * sig * (1.0 + g * (1.0 - sig))

    path = os.path.join(out_dir, "swiglu.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", 0x41504833, numel))
        for arr in (gate_f32, up_f32, dout_f32, out, d_gate, d_up):
            f.write(arr.astype(np.float32).tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/tmp/aphelion_oracles")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    gen_rmsnorm(args.out_dir)
    gen_gemm(args.out_dir)
    gen_swiglu(args.out_dir)
    print(f"[OK] Wrote rmsnorm/gemm/swiglu oracles to {args.out_dir}")