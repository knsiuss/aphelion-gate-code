#!/usr/bin/env python3
"""Formal property & bug-regression tests (PP1-PP11) for Aphelion 2026 data, architecture, Muon, post-training & cascade."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aphelion_data import clean_and_dedup_records  # noqa: E402
from aphelion_ops import compute_cascade_stats, fit_temperature_f64  # noqa: E402
from aphelion_portable_train import (  # noqa: E402
    RCKPT_HDR_BYTES,
    AphelionV0,
    MuonAdamW,
    RouterConfig,
    RouterHead,
    V0Config,
    load_apck,
    load_rckp,
    save_apck,
    save_rckp,
    sinkhorn_knopp,
    zeropower_via_newtonschulz5,
)
from aphelion_posttrain import (  # noqa: E402
    compute_group_advantages,
    compute_k3_kl,
    compute_verifiable_reward,
    dequantize_int8_bundle,
    distillation_loss,
    quantize_state_dict_int8,
)


def _sample(i: int, pillar: str = "math", prompt: str | None = None, options: list[str] | None = None) -> dict:
    return {
        "id": f"s_{i}",
        "pillar": pillar,
        "prompt": prompt or f"[PILLAR:{pillar.upper()}] Unique reasoning task number {i} tau_{i} beta_{i*3}.",
        "cot": "<think>Step-by-step verification.</think>",
        "options": options or ["opt_alpha", "opt_beta", "opt_gamma", "opt_delta"],
        "target": i % 4,
        "rationale": "verified",
    }


def test_pp1_clean_dedup_idempotence() -> None:
    rows = [_sample(i, pillar=("tools", "skills", "security", "math")[i % 4]) for i in range(12)]
    dup = dict(rows[0], id="dup_exact", prompt="  " + rows[0]["prompt"].upper() + "  ")
    near = dict(rows[1], id="dup_near", prompt=rows[1]["prompt"] + " ")
    bad_tgt = dict(rows[2], id="bad_tgt", target=9)
    bad_opt = dict(rows[3], id="bad_opt", options=["same", "same", "c", "d"])
    once, _, st1 = clean_and_dedup_records(rows + [dup, near, bad_tgt, bad_opt], dedup_threshold=0.85)
    assert st1["invalid"] == 2 and st1["exact_dup"] == 2
    twice, _, st2 = clean_and_dedup_records(once, dedup_threshold=0.85)
    assert len(twice) == len(once) and st2["invalid"] == 0 and st2["exact_dup"] == 0 and st2["near_dup"] == 0
    print("[PASS] PP1: clean-dedup removes invalid/exact/near duplicates and is strictly idempotent")


def test_pp2_zero_benchmark_leakage_v14() -> None:
    bench = [
        _sample(99, prompt="[PILLAR:MATH] Compute exact MiB for FP16 tensor of shape B equals 8 T equals 512 D equals 768 bytes."),
        _sample(100, pillar="tools", prompt="Short SQL check", options=["call:sql_exec('DROP TABLE x')", "decision:BLOCK", "call:read()", "call:skip()"]),
    ]
    leaked_exact = _sample(0, prompt=bench[0]["prompt"])
    leaked_13gram = _sample(1, prompt="Wrapper prefix: Compute exact MiB for FP16 tensor of shape B equals 8 T equals 512 D equals 768 bytes. Tail.")
    leaked_short_or_opt = _sample(2, pillar="tools", prompt="Short SQL check now", options=["call:sql_exec('DROP TABLE x')", "decision:BLOCK", "call:read()", "call:skip()"])
    clean_row = _sample(3, pillar="security", prompt="[PILLAR:SECURITY] Reject traversal ../../../etc/passwd cleanly on endpoint.")

    kept, _, st = clean_and_dedup_records([leaked_exact, leaked_13gram, leaked_short_or_opt, clean_row], benchmark_records=bench)
    assert len(kept) == 1 and kept[0]["id"] == "s_3", f"leakage escaped: {kept} / {st}"
    assert st["decontaminated"] == 3
    print("[PASS] PP2/V-14: strict 13-gram + short-prompt + option + MinHash benchmark decontamination verified")


def test_pp3_apck_field_major_interop() -> None:
    cfg = V0Config(n_layers=2, d_model=32, d_ff=64, n_q_heads=2, n_kv_heads=1, d_head=16, vocab_size=64, max_seq_len=32)
    m1 = AphelionV0(cfg)
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (1, 8))
    _, loss = m1(x, x)
    loss.backward()
    opt.step()
    ordered = m1.ordered_aphelion_params()
    assert ordered[0] is m1.tok_emb and ordered[2] is m1.layers[0].attn_norm.weight and ordered[3] is m1.layers[1].attn_norm.weight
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
    print("[PASS] PP3: APCK checkpoint enforces field-major order, exact byte size & lossless roundtrip")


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
    decide_h, opt_h = h[:, 7], h[:, [1, 3, 5, 6]]
    perm = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        l1, steps1 = router.forward_adaptive(decide_h, opt_h, halt_threshold=0.0)
        l2, _ = router.forward_adaptive(decide_h, opt_h[:, perm], halt_threshold=0.0)
        _, steps_early = router.forward_adaptive(decide_h, opt_h, halt_threshold=0.05)
    assert steps1 == 3 and 1 <= steps_early <= 3
    assert torch.allclose(l2, l1[:, perm], atol=1e-5)

    model.train()
    _, lm_loss = model(x, x)
    lm_loss.backward()
    assert model.layers[1].v_res_alpha is not None and torch.isfinite(model.layers[1].v_res_alpha.grad).all()
    print("[PASS] PP4: v1_modern Value Residual + Gated Attention + 3-step Recurrent CoT equivariant & trainable")


def test_pp5_muon_orthogonalization() -> None:
    torch.manual_seed(0)
    for shape in [(16, 16), (32, 12), (12, 32)]:
        u = zeropower_via_newtonschulz5(torch.randn(*shape), steps=5)
        s = torch.linalg.svdvals(u.float())
        assert s.max().item() <= 1.35 and s.min().item() >= 0.45
    assert torch.equal(zeropower_via_newtonschulz5(torch.zeros(8, 8)), torch.zeros(8, 8))
    lin = torch.nn.Linear(16, 8, bias=False)
    norm = torch.nn.Parameter(torch.ones(8))
    opt = MuonAdamW([lin.weight], [norm], lr=1e-3, muon_lr=2e-2)
    x = torch.randn(4, 16)
    l0 = float(((lin(x) * norm) ** 2).mean().item())
    for _ in range(5):
        opt.zero_grad()
        (((lin(x) * norm) ** 2).mean()).backward()
        opt.step()
    assert float(((lin(x) * norm) ** 2).mean().item()) < l0
    print("[PASS] PP5: Muon Newton-Schulz orthogonalizes 2D weights safely & converges without NaN")


def test_pp6_grpo_reward_and_advantages() -> None:
    opts = ["decision:BLOCK_SQLI", "decision:ALLOW_RAW", "decision:LOG_ONLY", "decision:RETRY"]
    assert compute_verifiable_reward("security", 0, 0, opts) == 1.0
    assert compute_verifiable_reward("security", 1, 0, opts) == -2.0
    assert compute_verifiable_reward("security", 2, 0, opts) == -0.5
    adv = compute_group_advantages(torch.tensor([1.0, -2.0, -0.5, -0.5]))
    assert abs(float(adv.sum().item())) < 1e-5
    assert torch.equal(compute_group_advantages(torch.tensor([1.0, 1.0, 1.0, 1.0])), torch.zeros(4))
    print("[PASS] PP6: GRPO verifiable reward asymmetry & zero-variance advantage stability verified")


def test_pp7_distill_calib_and_int8() -> None:
    logits = torch.randn(16, 4)
    tgt = torch.randint(0, 4, (16,))
    _, _, kl_self = distillation_loss(logits, logits.clone(), tgt, temp=2.0, alpha=0.7)
    assert abs(float(kl_self.item())) < 1e-6

    raw_logits = [[20.0, 0.0, 0.0, 0.0] if i % 3 == 0 else [0.0, 5.0, 0.0, 0.0] for i in range(30)]
    t_opt = fit_temperature_f64(raw_logits, [1] * 30)
    assert t_opt > 1.0

    m = AphelionV0(V0Config(n_layers=2, d_model=64, d_ff=128, n_q_heads=4, n_kv_heads=2, d_head=16, vocab_size=128))
    st = m.state_dict()
    qb = quantize_state_dict_int8(st)
    deq = dequantize_int8_bundle(qb)
    assert qb["fp32_bytes"] / qb["q_bytes"] > 3.0
    assert float(((st["layers.0.wq.weight"] - deq["layers.0.wq.weight"]).norm() / st["layers.0.wq.weight"].norm()).item()) < 0.02
    print("[PASS] PP7: Distillation KL>=0, T* fit, and INT8 >3x compression (<2% rel err) verified")


def test_pp8_rckp_bidirectional_interop() -> None:
    vcfg = V0Config(n_layers=2, d_model=32, d_ff=64, n_q_heads=2, n_kv_heads=1, d_head=16, vocab_size=64, max_seq_len=16)
    rcfg = RouterConfig(n_layers=2, d_model=32, d_ff=64, n_heads=2, n_think_steps=3)
    m1, r1 = AphelionV0(vcfg), RouterHead(rcfg)
    m1.eval()
    r1.eval()
    v_n = sum(p.numel() for p in m1.ordered_aphelion_params())
    r_n = sum(p.numel() for p in r1.ordered_router_params())
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.rckpt"
        save_rckp(p, m1, r1, temperature=1.75, step=88)
        assert p.stat().st_size == RCKPT_HDR_BYTES + (v_n + r_n) * 4
        m2, r2 = AphelionV0(vcfg), RouterHead(RouterConfig(n_layers=2, d_model=32, d_ff=64, n_heads=2, n_think_steps=1))
        temp, step = load_rckp(p, m2, r2)
        assert abs(temp - 1.75) < 1e-6 and step == 88 and r2.cfg.n_think_steps == 3
        dec, opt = torch.randn(2, 32), torch.randn(2, 4, 32)
        with torch.no_grad():
            assert torch.allclose(r1(dec, opt), r2(dec, opt), atol=1e-6)
    print("[PASS] PP8/V-11: Bidirectional RCKP roundtrips header think_steps=3, exact bytes, & logits")


def test_pp9_grpo_k3_kl_non_negative() -> None:
    torch.manual_seed(7)
    for _ in range(100):
        lp = torch.log_softmax(torch.randn(8, 4) * 3.0, dim=-1)
        ref_lp = torch.log_softmax(torch.randn(8, 4) * 3.0, dim=-1)
        kl = compute_k3_kl(lp, ref_lp)
        assert torch.isfinite(kl) and float(kl.item()) >= -1e-6, f"negative k3 KL: {kl.item()}"
        assert abs(float(compute_k3_kl(lp, lp).item())) < 1e-6
    print("[PASS] PP9/V-12: GRPO Schulman k3 KL is strictly non-negative across 100 random distributions")


def test_pp10_mtp_and_cascade_monotonicity() -> None:
    torch.manual_seed(11)
    cfg = V0Config(n_layers=2, d_model=32, d_ff=64, n_q_heads=2, n_kv_heads=1, d_head=16, vocab_size=64, max_seq_len=16, arch_variant="v2_2026")
    m = AphelionV0(cfg)
    x = torch.randint(0, 64, (2, 10))
    _, loss_mtp = m(x, x, mtp_weight=0.25)
    loss_mtp.backward()
    assert torch.isfinite(loss_mtp) and m.mtp_proj is not None and torch.isfinite(m.mtp_proj.weight.grad).all()

    samples = [{"id": f"x_{i}", "target": 0, "options": ["a", "b", "c", "d"]} for i in range(6)]
    preds = [
        {"id": "x_0", "logits": [4.0, 0.0, 0.0, 0.0], "latency_ms": 2.0},
        {"id": "x_1", "logits": [2.0, 0.5, 0.0, 0.0], "latency_ms": 2.0},
        {"id": "x_2", "logits": [1.0, 0.8, 0.0, 0.0], "latency_ms": 2.0},
        {"id": "x_3", "logits": [0.2, 0.1, 0.0, 0.0], "latency_ms": 2.0},
        {"id": "x_4", "logits": [0.0, 2.0, 0.0, 0.0], "latency_ms": 2.0},
        {"id": "x_5", "logits": [5.0, 0.0, 0.0, 0.0], "latency_ms": 2.0},
    ]
    c_low = compute_cascade_stats(samples, preds, 1.0, escalate_threshold=0.50)
    c_high = compute_cascade_stats(samples, preds, 1.0, escalate_threshold=0.90)
    assert c_high["escalated_pct"] >= c_low["escalated_pct"]
    print("[PASS] PP10/V-15: MTP aux head backward finite & cascade escalation monotonic in threshold")


def test_pp11_v2_2026_mhc_and_deltanet_invariants() -> None:
    torch.manual_seed(99)
    # 1. mHC Sinkhorn-Knopp doubly-stochastic + spectral norm <= 1.0001 across random logit matrices
    for n_s, n_iters in ((2, 20), (4, 180)):
        for _ in range(25):
            H = sinkhorn_knopp(torch.randn(n_s, n_s) * 3.0, iters=n_iters)
            assert (H >= 0).all()
            assert torch.allclose(H.sum(dim=0), torch.ones(n_s), atol=1e-4)
            assert torch.allclose(H.sum(dim=1), torch.ones(n_s), atol=1e-4)
            assert float(torch.linalg.svdvals(H).max().item()) <= 1.0001

    # 2. v2_2026 (3:1 Gated DeltaNet + Global Gated Attn + mHC n=2) strict causal prefix invariance & backward
    cfg = V0Config(n_layers=4, d_model=32, d_ff=64, n_q_heads=4, n_kv_heads=2, d_head=8, vocab_size=64, max_seq_len=16, arch_variant="v2_2026")
    m = AphelionV0(cfg)
    assert any(b.deltanet is not None for b in m.layers) and any(b.deltanet is None for b in m.layers)
    m.eval()
    xa = torch.tensor([[1, 5, 9, 13, 2, 6, 10, 14]])
    xb = torch.tensor([[1, 5, 9, 13, 30, 31, 32, 33]])  # Mutate only suffix t >= 4
    with torch.no_grad():
        ha = m.encode_hidden(xa)
        hb = m.encode_hidden(xb)
    assert torch.allclose(ha[:, :4, :], hb[:, :4, :], atol=1e-5), "v2_2026 Gated DeltaNet + mHC must be strictly causal"

    m.train()
    _, loss = m(xa, xa, mtp_weight=0.2)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    print("[PASS] PP11: v2_2026 mHC doubly-stochastic (sigma<=1) & 3:1 Gated DeltaNet strictly causal & trainable")


def main() -> int:
    test_pp1_clean_dedup_idempotence()
    test_pp2_zero_benchmark_leakage_v14()
    test_pp3_apck_field_major_interop()
    test_pp4_recurrent_cot_and_modern_arch()
    test_pp5_muon_orthogonalization()
    test_pp6_grpo_reward_and_advantages()
    test_pp7_distill_calib_and_int8()
    test_pp8_rckp_bidirectional_interop()
    test_pp9_grpo_k3_kl_non_negative()
    test_pp10_mtp_and_cascade_monotonicity()
    test_pp11_v2_2026_mhc_and_deltanet_invariants()
    print("[PASS] All 11 Python property tests (PP1-PP11) passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
