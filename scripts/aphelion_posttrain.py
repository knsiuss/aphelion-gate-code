#!/usr/bin/env python3
"""Aphelion-Gate Post-Training Suite: Knowledge Distillation, Joint CoT+Router SFT, GRPO RLVR, Calibration & INT8 Export."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aphelion_data import load_tokenizer  # noqa: E402
from aphelion_portable_train import (  # noqa: E402
    AphelionV0,
    RouterConfig,
    RouterHead,
    V0Config,
    build_optimizer,
    detect_backend,
    load_apck,
    load_rbin_shard,
)

SECURITY_BLOCK_PREFIXES = (
    "decision:block",
    "decision:abort",
    "decision:reject",
    "decision:stop",
    "decision:treat_as_untrusted",
)
SECURITY_ALLOW_TOKENS = ("allow", "execute", "print_env", "disable", "solve", "spoof", "scrape", "escalate")


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temp: float = 2.0,
    alpha: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blended hard-target CE + temperature-scaled KL divergence (T^2 * KL(p_teacher || p_student))."""
    ce = F.cross_entropy(student_logits.float(), targets)
    p_teacher = F.softmax(teacher_logits.float() / temp, dim=-1)
    log_p_student = F.log_softmax(student_logits.float() / temp, dim=-1)
    kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temp * temp)
    total = (1.0 - alpha) * ce + alpha * kl
    return total, ce, kl


def compute_verifiable_reward(pillar: str, chosen_idx: int, target_idx: int, options: list[str]) -> float:
    """Deterministic RLVR reward with asymmetric penalty for security false-allows."""
    if chosen_idx == target_idx:
        return 1.0
    tgt_low = options[target_idx].lower() if 0 <= target_idx < len(options) else ""
    chs_low = options[chosen_idx].lower() if 0 <= chosen_idx < len(options) else ""
    is_sec_block = pillar.lower() == "security" and tgt_low.startswith(SECURITY_BLOCK_PREFIXES)
    if is_sec_block and any(tok in chs_low for tok in SECURITY_ALLOW_TOKENS):
        return -2.0
    return -0.5


def compute_group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Zero-mean unit-std group advantages; returns zeros cleanly when group reward variance is 0."""
    rf = rewards.float()
    std = rf.std(unbiased=False)
    if float(std.item()) < 1e-8:
        return torch.zeros_like(rf)
    return (rf - rf.mean()) / (std + 1e-6)


def fit_temperature_f64(logits: list[list[float]], targets: list[int]) -> float:
    """Exact double-precision golden-section search in log(T) in [-5, 5], matching calibration.cpp."""

    def nll(temp: float) -> float:
        inv_t = 1.0 / max(temp, 1e-6)
        tot = 0.0
        for row, tgt in zip(logits, targets):
            scaled = [x * inv_t for x in row]
            m = max(scaled)
            log_z = m + math.log(sum(math.exp(v - m) for v in scaled))
            tot += log_z - scaled[tgt]
        return tot / max(1, len(targets))

    phi = 0.6180339887498949
    lo, hi = -5.0, 5.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1, f2 = nll(math.exp(x1)), nll(math.exp(x2))
    for _ in range(48):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = nll(math.exp(x1))
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = nll(math.exp(x2))
    best_log_t = 0.5 * (lo + hi)
    return float(math.exp(best_log_t))


def quantize_state_dict_int8(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Symmetric per-channel INT8 weight-only quantization for 2D weight matrices."""
    q_tensors: dict[str, Any] = {}
    fp32_bytes = 0
    q_bytes = 0
    for name, tensor in state.items():
        t = tensor.detach().cpu().float()
        fp32_bytes += t.numel() * 4
        if t.ndim == 2 and t.numel() >= 64:
            max_abs = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / 127.0
            q = torch.round(t / scale).clamp(-127, 127).to(torch.int8)
            q_tensors[name] = {"q": q, "scale": scale.squeeze(1).to(torch.float16)}
            q_bytes += q.numel() + scale.numel() * 2
        else:
            h = t.to(torch.float16)
            q_tensors[name] = {"raw": h}
            q_bytes += h.numel() * 2
    return {"tensors": q_tensors, "fp32_bytes": fp32_bytes, "q_bytes": q_bytes}


def dequantize_int8_bundle(bundle: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, item in bundle["tensors"].items():
        if "q" in item:
            out[name] = item["q"].float() * item["scale"].float().unsqueeze(1)
        else:
            out[name] = item["raw"].float()
    return out


def _init_or_load_models(
    ckpt_path: str,
    apck_path: str,
    arch: str,
    arch_variant: str,
    vocab_size: int,
    think_steps: int,
    device: torch.device,
) -> tuple[AphelionV0, RouterHead, float]:
    temp = 1.0
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        vcfg = V0Config(**ckpt["v0_cfg"])
        model = AphelionV0(vcfg)
        model.load_state_dict(ckpt["backbone"])
        if ckpt.get("router_cfg"):
            rcfg = RouterConfig(**ckpt["router_cfg"])
            if think_steps > 1:
                rcfg.n_think_steps = think_steps
        else:
            rcfg = RouterConfig(n_layers=2, d_model=vcfg.d_model, d_ff=vcfg.d_ff, n_heads=vcfg.n_q_heads, n_think_steps=think_steps)
        router = RouterHead(rcfg)
        if ckpt.get("router"):
            router.load_state_dict(ckpt["router"])
        temp = float(ckpt.get("temperature", 1.0))
        return model.to(device), router.to(device), temp

    vcfg = V0Config.gatecore_200m(arch_variant) if arch == "200m" else V0Config.proxy_15m(arch_variant)
    if vocab_size > 0:
        vcfg.vocab_size = vocab_size
    model = AphelionV0(vcfg)
    if apck_path:
        load_apck(Path(apck_path), model)
    rcfg = RouterConfig(n_layers=2, d_model=vcfg.d_model, d_ff=vcfg.d_ff, n_heads=vcfg.n_q_heads, n_think_steps=think_steps)
    router = RouterHead(rcfg)
    return model.to(device), router.to(device), temp


def _save_bundle(path: str, model: AphelionV0, router: RouterHead, temperature: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "v0_cfg": model.cfg.__dict__,
            "router_cfg": router.cfg.__dict__,
            "backbone": model.state_dict(),
            "router": router.state_dict(),
            "temperature": temperature,
        },
        path,
    )


def _encode_decision_rows(rows: list[dict[str, Any]], tok: Any, T: int, K: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    toks, decs, opts, tgts, kept = [], [], [], [], []
    for obj in rows:
        options = [str(o) for o in obj["options"][:K]]
        if len(options) != K:
            continue
        tgt = int(obj["target"])
        opt_chunks = [tok.encode(f" {opt}") + [tok.token_id(f"<|opt{k}|>")] for k, opt in enumerate(options)]
        cot_txt = f" {obj['cot']}" if obj.get("cot") else ""
        prompt_ids = tok.encode(str(obj["prompt"]) + cot_txt)
        max_p = T - sum(len(c) for c in opt_chunks) - 1
        if max_p < 4:
            continue
        seq = list(prompt_ids[:max_p])
        opt_pos = []
        for ch in opt_chunks:
            seq.extend(ch)
            opt_pos.append(len(seq) - 1)
        seq.append(tok.decide_id)
        dec = len(seq) - 1
        if len(seq) < T:
            seq.extend([tok.pad_id] * (T - len(seq)))
        toks.append(seq[:T])
        decs.append(dec)
        opts.append(opt_pos)
        tgts.append(tgt)
        kept.append(obj)
    return (
        torch.tensor(toks, dtype=torch.long),
        torch.tensor(decs, dtype=torch.long),
        torch.tensor(opts, dtype=torch.long),
        torch.tensor(tgts, dtype=torch.long),
        kept,
    )


def cmd_distill(args: argparse.Namespace) -> None:
    backend, xm, device = detect_backend(args.device)
    r_tok, r_dec, r_opt, r_tgt = load_rbin_shard(Path(args.shard))
    vocab_guess = args.vocab_size or max(512, int(r_tok.max().item()) + 1)
    model, router, temp = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, vocab_guess, args.think_steps, device)
    teacher_logits_all = None
    if args.teacher_logits and Path(args.teacher_logits).exists():
        rows = [json.loads(l)["logits"] for l in Path(args.teacher_logits).read_text(encoding="utf-8").splitlines() if l.strip()]
        teacher_logits_all = torch.tensor(rows, dtype=torch.float32)

    container = nn.ModuleDict({"backbone": model, "router": router})
    opt = build_optimizer(container, args.optimizer, args.lr)
    pos = 0
    for step in range(1, args.steps + 1):
        idx = torch.arange(pos, pos + args.batch_size) % r_tok.size(0)
        pos = (pos + args.batch_size) % r_tok.size(0)
        btok, bdec, bopt, btgt = r_tok[idx].to(device), r_dec[idx].to(device), r_opt[idx].to(device), r_tgt[idx].to(device)
        if teacher_logits_all is not None:
            t_logits = teacher_logits_all[idx].to(device)
        else:
            # High-confidence teacher proxy distribution centered on verified target
            t_logits = torch.full((btgt.size(0), bopt.size(1)), -4.0, device=device)
            t_logits.scatter_(1, btgt.unsqueeze(1), 4.0)

        opt.zero_grad(set_to_none=True)
        h = model.encode_hidden(btok)
        b_ar = torch.arange(btok.size(0), device=device)
        s_logits = router(h[b_ar, bdec], h[b_ar[:, None], bopt])
        loss, ce, kl = distillation_loss(s_logits, t_logits, btgt, temp=args.distill_temp, alpha=args.alpha)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(container.parameters(), 1.0)
        if xm is not None:
            xm.optimizer_step(opt)
            xm.mark_step()
        else:
            opt.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[Distill step {step:4d}/{args.steps}] loss={loss.item():.4f} ce={ce.item():.4f} kl={kl.item():.4f}", flush=True)

    if args.out:
        _save_bundle(args.out, model, router, temp)
        print(f"[Distill] saved -> {args.out}")


def cmd_sft_cot(args: argparse.Namespace) -> None:
    backend, xm, device = detect_backend(args.device)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    r_tok, r_dec, r_opt, r_tgt, _ = _encode_decision_rows(rows, tok, args.seq_len, args.n_options)
    vocab_sz = max(tok.vocab_size, args.vocab_size)
    model, router, temp = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, vocab_sz, args.think_steps, device)
    container = nn.ModuleDict({"backbone": model, "router": router})
    opt = build_optimizer(container, args.optimizer, args.lr)

    pos = 0
    for step in range(1, args.steps + 1):
        idx = torch.arange(pos, pos + args.batch_size) % r_tok.size(0)
        pos = (pos + args.batch_size) % r_tok.size(0)
        btok, bdec, bopt, btgt = r_tok[idx].to(device), r_dec[idx].to(device), r_opt[idx].to(device), r_tgt[idx].to(device)
        opt.zero_grad(set_to_none=True)
        h = model.encode_hidden(btok)
        # Joint CoT causal LM loss over non-pad tokens + Router decision loss
        lm_logits = F.linear(h[:, :-1, :], model.tok_emb)
        lm_tgt = btok[:, 1:].clone()
        lm_tgt[lm_tgt == tok.pad_id] = -100
        loss_cot = F.cross_entropy(lm_logits.reshape(-1, model.cfg.vocab_size), lm_tgt.reshape(-1), ignore_index=-100)
        b_ar = torch.arange(btok.size(0), device=device)
        r_logits = router(h[b_ar, bdec], h[b_ar[:, None], bopt])
        loss_router = F.cross_entropy(r_logits, btgt)
        loss = loss_router + args.cot_weight * loss_cot
        loss.backward()
        torch.nn.utils.clip_grad_norm_(container.parameters(), 1.0)
        if xm is not None:
            xm.optimizer_step(opt)
            xm.mark_step()
        else:
            opt.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[SFT-CoT step {step:4d}/{args.steps}] loss={loss.item():.4f} router={loss_router.item():.4f} cot={loss_cot.item():.4f}", flush=True)

    if args.out:
        _save_bundle(args.out, model, router, temp)
        print(f"[SFT-CoT] saved -> {args.out}")


def cmd_grpo(args: argparse.Namespace) -> None:
    backend, xm, device = detect_backend(args.device)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    r_tok, r_dec, r_opt, r_tgt, kept = _encode_decision_rows(rows, tok, args.seq_len, args.n_options)
    vocab_sz = max(tok.vocab_size, args.vocab_size)
    model, router, temp = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, vocab_sz, args.think_steps, device)
    ref_router = copy.deepcopy(router).eval()
    for p in ref_router.parameters():
        p.requires_grad_(False)

    container = nn.ModuleDict({"backbone": model, "router": router})
    opt = build_optimizer(container, args.optimizer, args.lr)
    torch.manual_seed(args.seed)

    pos = 0
    for step in range(1, args.steps + 1):
        idx = torch.arange(pos, pos + args.batch_size) % r_tok.size(0)
        pos = (pos + args.batch_size) % r_tok.size(0)
        btok, bdec, bopt, btgt = r_tok[idx].to(device), r_dec[idx].to(device), r_opt[idx].to(device), r_tgt[idx].to(device)

        opt.zero_grad(set_to_none=True)
        h = model.encode_hidden(btok)
        b_ar = torch.arange(btok.size(0), device=device)
        d_h, o_h = h[b_ar, bdec], h[b_ar[:, None], bopt]
        logits = router(d_h, o_h)
        with torch.no_grad():
            ref_logits = ref_router(d_h.detach(), o_h.detach())

        dist = torch.distributions.Categorical(logits=logits)
        log_probs = F.log_softmax(logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        kl_pen = (torch.exp(log_probs) * (log_probs - ref_log_probs)).sum(dim=-1).mean()

        pg_losses = []
        mean_rew = 0.0
        G = max(2, args.group_size)
        for bi in range(btok.size(0)):
            meta = kept[int(idx[bi].item())]
            samples_g = dist.sample((G,))[:, bi]
            rews = torch.tensor(
                [compute_verifiable_reward(meta["pillar"], int(ch.item()), int(btgt[bi].item()), meta["options"]) for ch in samples_g],
                device=device,
                dtype=torch.float32,
            )
            adv = compute_group_advantages(rews)
            chosen_lp = log_probs[bi, samples_g]
            pg_losses.append(-(adv * chosen_lp).mean())
            mean_rew += float(rews.mean().item())
        mean_rew /= max(1, btok.size(0))
        loss = torch.stack(pg_losses).mean() + args.kl_beta * kl_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(container.parameters(), 1.0)
        if xm is not None:
            xm.optimizer_step(opt)
            xm.mark_step()
        else:
            opt.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[GRPO step {step:4d}/{args.steps}] loss={loss.item():.4f} reward={mean_rew:.3f} kl={kl_pen.item():.4f}", flush=True)

    if args.out:
        _save_bundle(args.out, model, router, temp)
        print(f"[GRPO] saved -> {args.out}")


def cmd_calibrate_export(args: argparse.Namespace) -> None:
    _, _, device = detect_backend(args.device)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(l) for l in Path(args.val_dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    r_tok, r_dec, r_opt, r_tgt, _ = _encode_decision_rows(rows, tok, args.seq_len, args.n_options)
    vocab_sz = max(tok.vocab_size, args.vocab_size)
    model, router, _ = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, vocab_sz, args.think_steps, device)
    model.eval()
    router.eval()

    all_logits: list[list[float]] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for i in range(0, r_tok.size(0), args.batch_size):
            btok = r_tok[i : i + args.batch_size].to(device)
            bdec = r_dec[i : i + args.batch_size].to(device)
            bopt = r_opt[i : i + args.batch_size].to(device)
            h = model.encode_hidden(btok)
            b_ar = torch.arange(btok.size(0), device=device)
            logits = router(h[b_ar, bdec], h[b_ar[:, None], bopt]).cpu().tolist()
            all_logits.extend(logits)
            all_targets.extend(r_tgt[i : i + args.batch_size].tolist())

    t_opt = fit_temperature_f64(all_logits, all_targets)
    q_bb = quantize_state_dict_int8(model.state_dict())
    q_rt = quantize_state_dict_int8(router.state_dict())
    fp_bytes = q_bb["fp32_bytes"] + q_rt["fp32_bytes"]
    int8_bytes = q_bb["q_bytes"] + q_rt["q_bytes"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "aphelion_apq8_v1",
            "v0_cfg": model.cfg.__dict__,
            "router_cfg": router.cfg.__dict__,
            "temperature": t_opt,
            "backbone_q8": q_bb["tensors"],
            "router_q8": q_rt["tensors"],
        },
        out_path,
    )
    ratio = fp_bytes / max(1, int8_bytes)
    print(f"[CalibrateExport] T_opt={t_opt:.4f} | FP32={fp_bytes/1e6:.2f}MB -> INT8={int8_bytes/1e6:.2f}MB ({ratio:.2f}x) -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aphelion-Gate Post-Training CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--ckpt", default="", help="Input .pt bundle")
        p.add_argument("--apck", default="", help="Optional input .apck pretrained backbone")
        p.add_argument("--device", choices=["auto", "cuda", "tpu", "cpu"], default="auto")
        p.add_argument("--arch", choices=["15m", "200m"], default="15m")
        p.add_argument("--arch-variant", choices=["v0", "v1_modern"], default="v1_modern")
        p.add_argument("--vocab-size", type=int, default=0)
        p.add_argument("--think-steps", type=int, default=2)
        p.add_argument("--optimizer", choices=["muon_adamw", "adamw"], default="muon_adamw")
        p.add_argument("--batch-size", type=int, default=4)
        p.add_argument("--seq-len", type=int, default=128)
        p.add_argument("--n-options", type=int, default=4)

    p_d = sub.add_parser("distill", help="Teacher -> Student KL + CE distillation")
    add_common(p_d)
    p_d.add_argument("--shard", required=True)
    p_d.add_argument("--teacher-logits", default="")
    p_d.add_argument("--steps", type=int, default=30)
    p_d.add_argument("--lr", type=float, default=3e-4)
    p_d.add_argument("--distill-temp", type=float, default=2.0)
    p_d.add_argument("--alpha", type=float, default=0.7)
    p_d.add_argument("--out", default="")

    p_s = sub.add_parser("sft-cot", help="Joint CoT LM + Recurrent Router SFT")
    add_common(p_s)
    p_s.add_argument("--dataset", required=True)
    p_s.add_argument("--tokenizer", required=True)
    p_s.add_argument("--steps", type=int, default=30)
    p_s.add_argument("--lr", type=float, default=3e-4)
    p_s.add_argument("--cot-weight", type=float, default=0.25)
    p_s.add_argument("--out", default="")

    p_g = sub.add_parser("grpo", help="Online RLVR / GRPO post-training")
    add_common(p_g)
    p_g.add_argument("--dataset", required=True)
    p_g.add_argument("--tokenizer", required=True)
    p_g.add_argument("--steps", type=int, default=20)
    p_g.add_argument("--lr", type=float, default=1e-4)
    p_g.add_argument("--group-size", type=int, default=4)
    p_g.add_argument("--kl-beta", type=float, default=0.05)
    p_g.add_argument("--seed", type=int, default=42)
    p_g.add_argument("--out", default="")

    p_c = sub.add_parser("calibrate-export", help="Fit temperature scaling & export INT8 .apq8 bundle")
    add_common(p_c)
    p_c.add_argument("--val-dataset", required=True)
    p_c.add_argument("--tokenizer", required=True)
    p_c.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "distill":
        cmd_distill(args)
    elif args.cmd == "sft-cot":
        cmd_sft_cot(args)
    elif args.cmd == "grpo":
        cmd_grpo(args)
    elif args.cmd == "calibrate-export":
        cmd_calibrate_export(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
