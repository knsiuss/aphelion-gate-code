#!/usr/bin/env python3
"""Formal property & bug-regression tests (PP1-PP7) for Aphelion data, architecture, Muon, post-training & INT8."""

from __future__ import annotations

import math
import random
import struct
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aphelion_data import clean_and_dedup_records  # noqa: E402
from aphelion_portable_train import (  # noqa: E402
    AphelionV0,
    MuonAdamW,
    RouterConfig,
    RouterHead,
    V0Config,
    load_apck,
    save_apck,
    zeropower_via_newtonschulz5,
)
from aphelion_posttrain import (  # noqa: E402
    compute_group_advantages,
    compute_verifiable_reward,
    dequantize_int8_bundle,
    distillation_loss,
    fit_temperature_f64,
    quantize_state_dict_int8,
)


def _sample(i: int, pillar: str = "math", prompt: str | None = None) -> dict:
    return {
        "id": f"s_{i}",
        "pillar": pillar,
        "prompt": prompt or f"[PILLAR:{pillar.upper()}] Unique reasoning question number {i} with distinct tokens tau_{i} beta_{i*3}.",
        "cot": "<think>Step-by-step verification.</think>",
        "options": ["opt_a", "opt_b", "opt_c", "opt_d"],
        "target": i % 4,
        "rationale": "verified",
    }


def test_pp1_clean_dedup_idempotence() -> None:
    rows = [_sample(i, pillar=("tools", "skills", "security", "math")[i % 4]) for i in range(12)]
    # Add exact duplicate (different whitespace/case), near-duplicate, and invalid rows
    dup = dict(rows[0], id="dup_exact", prompt="  " + rows[0]["prompt"].upper() + "  ")
    near = dict(rows[1], id="dup_near", prompt=rows[1]["prompt"] + " ")
    bad_tgt = dict(rows[2], id="bad_tgt", target=9)
    bad_opt = dict(rows[3], id="bad_opt", options=["same", "same", "c", "d"])
    dirty = rows + [dup, near, bad_tgt, bad_opt]

    once, _, st1 = clean_and_dedup_records(dirty, dedup_threshold=0.85)
    assert st1["invalid"] == 2, f"expected 2 invalid, got {st1}"
    assert st1["exact_dup"] == 2, f"expected exact whitespace/norm dups caught, got {st1}"
    twice, _, st2 = clean_and_dedup_records(once, dedup_threshold=0.85)
    assert len(twice) == len(once) and st2["invalid"] == 0 and st2["exact_dup"] == 0 and st2["near_dup"] == 0
    print("[PASS] PP1: clean-dedup removes invalid/exact/near duplicates and is strictly idempotent")


def test_pp2_zero_benchmark_leakage() -> None:
    bench = [
        _sample(99, prompt="[PILLAR:MATH] Calculate exact MiB for FP16 tensor of shape B equals 8 T equals 512 D equals 768 bytes.")
    ]
    leaked_exact = _sample(0, prompt=bench[0]["prompt"])
    leaked_13gram = _sample(
        1,
        prompt="Prefix wrapper words: Calculate exact MiB for FP16 tensor of shape B equals 8 T equals 512 D equals 768 bytes. Suffix tail.",
    )
    clean_row = _sample(2, prompt="[PILLAR:SECURITY] Block traversal ../../../etc/passwd on server export endpoint cleanly.")

    kept, _, st = clean_and_dedup_records([leaked_exact, leaked_13gram, clean_row], benchmark_records=bench)
    assert len(kept) == 1 and kept[0]["id"] == "s_2", f"expected only clean_row kept, got {kept} / {st}"
    assert st["decontaminated"] == 2
    print("[PASS] PP2: 13-gram + normalized benchmark decontamination leaks zero overlap rows")


def test_pp3_apck_field_major_interop() -> None:
    cfg = V0Config(n_layers=2, d_model=32, d_ff=64, n_q_heads=2, n_kv_heads=1, d_head=16, vocab_size=64, max_seq_len=32)
    m1 = AphelionV0(cfg)
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    # Run 1 fake step so AdamW state tensors exist
    x = torch.randint(0, 64, (1, 8))
    _, loss = m1(x, x)
    loss.backward()
    opt.step()

    ordered = m1.ordered_aphelion_params()
    # Field-major check: tok_emb, final_norm, then L copies of attn_norm before L copies of wq
    assert ordered[0] is m1.tok_emb
    assert ordered[1] is m1.final_norm.weight
    assert ordered[2] is m1.layers[0].attn_norm.weight
    assert ordered[3] is m1.layers[1].attn_norm.weight
    assert ordered[4] is m1.layers[0].wq.weight

    n_params = sum(p.numel() for p in ordered)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "interop.apck"
        save_apck(p, m1, opt, step=7, lr=1e-3, data_pos=128)
        assert p.stat().st_size == 44 + 3 * n_params * 4
        m2 = AphelionV0(cfg)
        step, lr, pos = load_apck(p, m2)
        assert step == 7 and abs(lr - 1e-3) < 1e-8 and pos == 128
        for a, b in zip(m1.ordered_aphelion_params(), m2.ordered_aphelion_params()):
            assert torch.equal(a, b)
    print("[PASS] PP3: APCK checkpoint enforces field-major order, exact byte size, and lossless roundtrip")


def test_pp4_recurrent_cot_and_modern_arch() -> None:
    torch.manual_seed(42)
    cfg = V0Config(n_layers=2, d_model=32, d_ff=64, n_q_heads=4, n_kv_heads=2, d_head=8, vocab_size=64, max_seq_len=16, arch_variant="v1_modern")
    model = AphelionV0(cfg)
    rcfg = RouterConfig(n_layers=2, d_model=32, d_ff=64, n_heads=4, n_think_steps=3)
    router = RouterHead(rcfg)
    model.eval()
    router.eval()

    x = torch.randint(0, 64, (2, 8))
    h = model.encode_hidden(x)
    decide_h = h[:, 7]
    opt_h = h[:, [1, 3, 5, 6]]
    perm = torch.tensor([2, 0, 3, 1])

    with torch.no_grad():
        l1, steps1 = router.forward_adaptive(decide_h, opt_h, halt_threshold=0.0)
        l2, _ = router.forward_adaptive(decide_h, opt_h[:, perm], halt_threshold=0.0)
        _, steps_early = router.forward_adaptive(decide_h, opt_h, halt_threshold=0.05)
    assert steps1 == 3 and 1 <= steps_early <= 3
    assert torch.allclose(l2, l1[:, perm], atol=1e-5), "Recurrent CoT must stay permutation equivariant"

    # Backward finiteness through Value Residual + Gated Attention + 3-step Recurrent CoT
    model.train()
    router.train()
    _, lm_loss = model(x, x)
    lm_loss.backward()
    assert model.layers[1].v_res_alpha is not None and model.layers[1].v_res_alpha.grad is not None
    assert torch.isfinite(model.layers[1].v_res_alpha.grad).all()
    print("[PASS] PP4: v1_modern Value Residual + Gated Attention + 3-step Recurrent CoT equivariant & trainable")


def test_pp5_muon_orthogonalization() -> None:
    torch.manual_seed(0)
    for shape in [(16, 16), (32, 12), (12, 32)]:
        g = torch.randn(*shape)
        u = zeropower_via_newtonschulz5(g, steps=5)
        assert torch.isfinite(u).all()
        s = torch.linalg.svdvals(u.float())
        assert s.max().item() <= 1.35 and s.min().item() >= 0.45, f"unexpected singular values {s} for {shape}"
    # Zero gradient guard
    z = zeropower_via_newtonschulz5(torch.zeros(8, 8))
    assert torch.equal(z, torch.zeros(8, 8))

    # Full MuonAdamW step decreases quadratic loss
    lin = torch.nn.Linear(16, 8, bias=False)
    norm = torch.nn.Parameter(torch.ones(8))
    opt = MuonAdamW([lin.weight], [norm], lr=1e-3, muon_lr=2e-2)
    x = torch.randn(4, 16)
    loss0 = float(((lin(x) * norm) ** 2).mean().item())
    for _ in range(5):
        opt.zero_grad()
        loss = ((lin(x) * norm) ** 2).mean()
        loss.backward()
        opt.step()
    loss1 = float(((lin(x) * norm) ** 2).mean().item())
    assert loss1 < loss0 and math.isfinite(loss1)
    print("[PASS] PP5: Muon Newton-Schulz orthogonalizes 2D weights safely and converges without NaN")


def test_pp6_grpo_reward_and_advantages() -> None:
    opts = ["decision:BLOCK_SQLI", "decision:ALLOW_RAW", "decision:LOG_ONLY", "decision:RETRY"]
    r_ok = compute_verifiable_reward("security", 0, 0, opts)
    r_false_allow = compute_verifiable_reward("security", 1, 0, opts)
    r_wrong_other = compute_verifiable_reward("security", 2, 0, opts)
    assert r_ok == 1.0 and r_false_allow == -2.0 and r_wrong_other == -0.5
    assert r_false_allow < r_wrong_other, "security false-allow must carry asymmetric penalty"

    adv = compute_group_advantages(torch.tensor([1.0, -2.0, -0.5, -0.5]))
    assert abs(float(adv.sum().item())) < 1e-5
    # Zero-variance group must return finite zeros, never NaN
    adv_zero = compute_group_advantages(torch.tensor([1.0, 1.0, 1.0, 1.0]))
    assert torch.equal(adv_zero, torch.zeros(4))
    print("[PASS] PP6: GRPO verifiable reward asymmetry & zero-variance advantage stability verified")


def test_pp7_distill_calib_and_int8() -> None:
    logits = torch.randn(16, 4)
    tgt = torch.randint(0, 4, (16,))
    _, _, kl_self = distillation_loss(logits, logits.clone(), tgt, temp=2.0, alpha=0.7)
    assert abs(float(kl_self.item())) < 1e-6, f"self-KL must be 0, got {kl_self.item()}"

    # Overconfident logits calibration
    raw_logits = [[20.0, 0.0, 0.0, 0.0] if i % 3 == 0 else [0.0, 5.0, 0.0, 0.0] for i in range(30)]
    raw_tgts = [1] * 30
    t_opt = fit_temperature_f64(raw_logits, raw_tgts)
    assert t_opt > 1.0
    # NLL at T_opt strictly <= NLL at T=1.0
    def _nll(T: float) -> float:
        tot = 0.0
        for row, tg in zip(raw_logits, raw_tgts):
            sc = [x / T for x in row]
            m = max(sc)
            tot += m + math.log(sum(math.exp(v - m) for v in sc)) - sc[tg]
        return tot / len(raw_tgts)
    assert _nll(t_opt) <= _nll(1.0) + 1e-9

    # INT8 per-channel quantization compression & error bound
    m = AphelionV0(V0Config(n_layers=2, d_model=64, d_ff=128, n_q_heads=4, n_kv_heads=2, d_head=16, vocab_size=128))
    st = m.state_dict()
    qb = quantize_state_dict_int8(st)
    deq = dequantize_int8_bundle(qb)
    assert qb["fp32_bytes"] / qb["q_bytes"] > 3.0
    rel_err = (st["layers.0.wq.weight"] - deq["layers.0.wq.weight"]).norm() / st["layers.0.wq.weight"].norm()
    assert float(rel_err.item()) < 0.02
    print("[PASS] PP7: Distillation KL>=0, T* NLL reduction, and INT8 >3x compression (<2% rel err) verified")


def main() -> int:
    test_pp1_clean_dedup_idempotence()
    test_pp2_zero_benchmark_leakage()
    test_pp3_apck_field_major_interop()
    test_pp4_recurrent_cot_and_modern_arch()
    test_pp5_muon_orthogonalization()
    test_pp6_grpo_reward_and_advantages()
    test_pp7_distill_calib_and_int8()
    print("[PASS] All Python property tests (PP1-PP7) passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
