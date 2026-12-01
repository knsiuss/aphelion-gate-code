#!/usr/bin/env python3
"""Aphelion-Gate 2026 Post-Training CLI: harvest-teacher, distill, sft-cot, grpo (Schulman k3 KL), calibrate-export (INT8 + RCKP)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aphelion_data import encode_decision_rows, load_tokenizer  # noqa: E402
from aphelion_ops import fit_temperature_f64  # noqa: E402
from aphelion_portable_train import (  # noqa: E402
    AphelionV0,
    RouterConfig,
    RouterHead,
    V0Config,
    build_optimizer,
    detect_backend,
    load_apck,
    load_rbin_shard,
    save_rckp,
)

SECURITY_BLOCK_PREFIXES = ("decision:block", "decision:abort", "decision:reject", "decision:stop", "decision:treat_as_untrusted")
SECURITY_ALLOW_TOKENS = ("allow", "execute", "print_env", "disable", "solve", "spoof", "scrape", "escalate")


def distillation_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor, temp: float = 2.0, alpha: float = 0.7
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce = F.cross_entropy(student_logits.float(), targets)
    p_t = F.softmax(teacher_logits.float() / temp, dim=-1)
    lp_s = F.log_softmax(student_logits.float() / temp, dim=-1)
    kl = F.kl_div(lp_s, p_t, reduction="batchmean") * (temp * temp)
    return (1.0 - alpha) * ce + alpha * kl, ce, kl


def compute_k3_kl(log_probs: torch.Tensor, ref_log_probs: torch.Tensor) -> torch.Tensor:
    """Schulman unbiased k3 KL divergence: sum(p * (exp(log_ref - log_p) - (log_ref - log_p) - 1)) >= 0."""
    r = (ref_log_probs.float() - log_probs.float()).clamp(min=-20.0, max=20.0)
    k3_terms = torch.exp(r) - r - 1.0
    return (torch.exp(log_probs.float()) * k3_terms).sum(dim=-1).mean()


def compute_verifiable_reward(pillar: str, chosen_idx: int, target_idx: int, options: list[str]) -> float:
    if chosen_idx == target_idx:
        return 1.0
    tgt_low = options[target_idx].lower() if 0 <= target_idx < len(options) else ""
    chs_low = options[chosen_idx].lower() if 0 <= chosen_idx < len(options) else ""
    if pillar.lower() == "security" and tgt_low.startswith(SECURITY_BLOCK_PREFIXES) and any(t in chs_low for t in SECURITY_ALLOW_TOKENS):
        return -2.0
    return -0.5


def compute_group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    rf = rewards.float()
    std = rf.std(unbiased=False)
    if float(std.item()) < 1e-8:
        return torch.zeros_like(rf)
    return (rf - rf.mean()) / (std + 1e-6)


def quantize_state_dict_int8(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    q_tensors: dict[str, Any] = {}
    fp32_bytes = q_bytes = 0
    for name, tensor in state.items():
        t = tensor.detach().cpu().float()
        fp32_bytes += t.numel() * 4
        if t.ndim == 2 and t.numel() >= 64:
            scale = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(t / scale).clamp(-127, 127).to(torch.int8)
            q_tensors[name] = {"q": q, "scale": scale.squeeze(1).to(torch.float16)}
            q_bytes += q.numel() + scale.numel() * 2
        else:
            h = t.to(torch.float16)
            q_tensors[name] = {"raw": h}
            q_bytes += h.numel() * 2
    return {"tensors": q_tensors, "fp32_bytes": fp32_bytes, "q_bytes": q_bytes}


def dequantize_int8_bundle(bundle: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        k: (v["q"].float() * v["scale"].float().unsqueeze(1) if "q" in v else v["raw"].float())
        for k, v in bundle["tensors"].items()
    }


def _init_or_load_models(ckpt_path: str, apck_path: str, arch: str, arch_variant: str, vocab_size: int, think_steps: int, device: torch.device) -> tuple[AphelionV0, RouterHead, float]:
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        vcfg = V0Config(**ckpt["v0_cfg"])
        model = AphelionV0(vcfg)
        model.load_state_dict(ckpt["backbone"])
        rcfg = RouterConfig(**ckpt["router_cfg"]) if ckpt.get("router_cfg") else RouterConfig(
            n_layers=2, d_model=vcfg.d_model, d_ff=vcfg.d_ff, n_heads=vcfg.n_q_heads, n_think_steps=think_steps, rms_eps=vcfg.rms_eps
        )
        if think_steps > 1:
            rcfg.n_think_steps = think_steps
        router = RouterHead(rcfg)
        if ckpt.get("router"):
            router.load_state_dict(ckpt["router"])
        return model.to(device), router.to(device), float(ckpt.get("temperature", 1.0))

    vcfg = V0Config.gatecore_200m(arch_variant) if arch == "200m" else V0Config.proxy_15m(arch_variant)
    if vocab_size > 0:
        vcfg.vocab_size = vocab_size
    model = AphelionV0(vcfg)
    if apck_path:
        load_apck(Path(apck_path), model)
    router = RouterHead(RouterConfig(n_layers=2, d_model=vcfg.d_model, d_ff=vcfg.d_ff, n_heads=vcfg.n_q_heads, n_think_steps=think_steps, rms_eps=vcfg.rms_eps))
    return model.to(device), router.to(device), 1.0


def _step_opt(opt: torch.optim.Optimizer, xm: Any) -> None:
    if xm is not None:
        xm.optimizer_step(opt)
        xm.mark_step()
    else:
        opt.step()


def _save_bundle(path: str, model: AphelionV0, router: RouterHead, temperature: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"v0_cfg": model.cfg.__dict__, "router_cfg": router.cfg.__dict__,
                "backbone": model.state_dict(), "router": router.state_dict(), "temperature": temperature}, path)


def cmd_harvest_teacher(args: argparse.Namespace) -> None:
    """Harvest soft-logits + CoT from 2026 >30B teacher (Qwen3-235B / DeepSeek-V4.1) with hard-negative mining."""
    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    selected_rows = rows[: args.limit]
    if args.student_ckpt and args.tokenizer and Path(args.student_ckpt).exists():
        tok = load_tokenizer(args.tokenizer)
        _, _, device = detect_backend(args.device)
        m, r, temp = _init_or_load_models(args.student_ckpt, "", args.arch, args.arch_variant, tok.vocab_size, args.think_steps, device)
        m.eval()
        r.eval()
        r_tok, r_dec, r_opt, r_tgt, kept = encode_decision_rows(selected_rows, tok, args.seq_len, args.n_options)
        hard = []
        with torch.no_grad():
            for i in range(r_tok.size(0)):
                h = m.encode_hidden(r_tok[i : i + 1].to(device))
                probs = F.softmax(r(h[:, int(r_dec[i])], h[:, r_opt[i]]) / max(temp, 1e-6), dim=-1)[0]
                top2 = torch.topk(probs, k=min(2, probs.numel())).values
                margin = float((top2[0] - top2[1]).item()) if top2.numel() > 1 else 1.0
                if int(probs.argmax().item()) != int(r_tgt[i].item()) or margin < args.hard_margin:
                    hard.append(kept[i])
        if hard:
            selected_rows = hard

    api_key = os.environ.get(args.api_key_env, "")
    if not args.offline_demo and not api_key:
        raise RuntimeError(f"harvest-teacher needs {args.api_key_env} or --offline-demo")

    out_records = []
    for s in selected_rows:
        tgt = int(s["target"])
        k = len(s["options"])
        if args.offline_demo:
            t_logits = [3.5 if i == tgt else -2.5 for i in range(k)]
            cot = s.get("cot") or "<think>Teacher verified domain policy & constraint.</think>"
        else:
            opts = "\n".join(f"{i}: {o}" for i, o in enumerate(s["options"]))
            body = json.dumps({
                "model": args.teacher_model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": (
                    f"{s['prompt']}\nOptions:\n{opts}\nReturn JSON with: best (int 0..{k-1}), "
                    f"scores (array of {k} confidence logits), cot (concise <think>...</think>)."
                )}],
            }).encode("utf-8")
            req = urllib.request.Request(args.api_url, data=body, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"])
            t_logits = [float(x) for x in obj["scores"][:k]]
            cot = str(obj.get("cot", s.get("cot", "")))
        out_records.append({"id": s["id"], "target": tgt, "logits": t_logits, "cot": cot})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_records) + "\n", encoding="utf-8")
    print(f"[HarvestTeacher] teacher={args.teacher_model} offline={args.offline_demo} harvested={len(out_records)} -> {args.out}")


def cmd_distill(args: argparse.Namespace) -> None:
    _, xm, device = detect_backend(args.device)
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
        t_logits = teacher_logits_all[idx % teacher_logits_all.size(0)].to(device) if teacher_logits_all is not None else torch.full((btgt.size(0), bopt.size(1)), -4.0, device=device).scatter_(1, btgt.unsqueeze(1), 4.0)
        opt.zero_grad(set_to_none=True)
        h = model.encode_hidden(btok)
        b_ar = torch.arange(btok.size(0), device=device)
        loss, ce, kl = distillation_loss(router(h[b_ar, bdec], h[b_ar[:, None], bopt]), t_logits, btgt, temp=args.distill_temp, alpha=args.alpha)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(container.parameters(), 1.0)
        _step_opt(opt, xm)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[Distill step {step:4d}/{args.steps}] loss={loss.item():.4f} ce={ce.item():.4f} kl={kl.item():.4f}", flush=True)
    if args.out:
        _save_bundle(args.out, model, router, temp)
        print(f"[Distill] saved -> {args.out}")


def cmd_sft_cot(args: argparse.Namespace) -> None:
    _, xm, device = detect_backend(args.device)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    r_tok, r_dec, r_opt, r_tgt, _ = encode_decision_rows(rows, tok, args.seq_len, args.n_options)
    model, router, temp = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, max(tok.vocab_size, args.vocab_size), args.think_steps, device)
    container = nn.ModuleDict({"backbone": model, "router": router})
    opt = build_optimizer(container, args.optimizer, args.lr)
    pos = 0
    for step in range(1, args.steps + 1):
        idx = torch.arange(pos, pos + args.batch_size) % r_tok.size(0)
        pos = (pos + args.batch_size) % r_tok.size(0)
        btok, bdec, bopt, btgt = r_tok[idx].to(device), r_dec[idx].to(device), r_opt[idx].to(device), r_tgt[idx].to(device)
        opt.zero_grad(set_to_none=True)
        h = model.encode_hidden(btok)
        lm_tgt = btok[:, 1:].masked_fill(btok[:, 1:] == tok.pad_id, -100)
        loss_cot = F.cross_entropy(F.linear(h[:, :-1, :], model.tok_emb).reshape(-1, model.cfg.vocab_size), lm_tgt.reshape(-1), ignore_index=-100)
        b_ar = torch.arange(btok.size(0), device=device)
        loss_router = F.cross_entropy(router(h[b_ar, bdec], h[b_ar[:, None], bopt]), btgt)
        loss = loss_router + args.cot_weight * loss_cot
        loss.backward()
        torch.nn.utils.clip_grad_norm_(container.parameters(), 1.0)
        _step_opt(opt, xm)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[SFT-CoT step {step:4d}/{args.steps}] loss={loss.item():.4f} router={loss_router.item():.4f} cot={loss_cot.item():.4f}", flush=True)
    if args.out:
        _save_bundle(args.out, model, router, temp)
        print(f"[SFT-CoT] saved -> {args.out}")


def cmd_grpo(args: argparse.Namespace) -> None:
    _, xm, device = detect_backend(args.device)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    r_tok, r_dec, r_opt, r_tgt, kept = encode_decision_rows(rows, tok, args.seq_len, args.n_options)
    model, router, temp = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, max(tok.vocab_size, args.vocab_size), args.think_steps, device)

    # V-12 fix: precompute frozen reference logits from initial (model, router) snapshot
    model.eval()
    router.eval()
    ref_logits_chunks = []
    with torch.no_grad():
        for i in range(0, r_tok.size(0), args.batch_size):
            bt = r_tok[i : i + args.batch_size].to(device)
            bd = r_dec[i : i + args.batch_size].to(device)
            bo = r_opt[i : i + args.batch_size].to(device)
            h_ref = model.encode_hidden(bt)
            ba = torch.arange(bt.size(0), device=device)
            ref_logits_chunks.append(router(h_ref[ba, bd], h_ref[ba[:, None], bo]).detach())
    ref_logits_all = torch.cat(ref_logits_chunks, dim=0)
    model.train()
    router.train()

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
        logits = router(h[b_ar, bdec], h[b_ar[:, None], bopt])
        log_probs = F.log_softmax(logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits_all[idx], dim=-1)
        kl_pen = compute_k3_kl(log_probs, ref_log_probs)

        dist = torch.distributions.Categorical(logits=logits)
        pg_losses, mean_rew, G = [], 0.0, max(2, args.group_size)
        for bi in range(btok.size(0)):
            meta = kept[int(idx[bi].item())]
            samples_g = dist.sample((G,))[:, bi]
            rews = torch.tensor([compute_verifiable_reward(meta["pillar"], int(ch.item()), int(btgt[bi].item()), meta["options"]) for ch in samples_g], device=device)
            adv = compute_group_advantages(rews)
            pg_losses.append(-(adv * log_probs[bi, samples_g]).mean())
            mean_rew += float(rews.mean().item())
        mean_rew /= max(1, btok.size(0))
        loss = torch.stack(pg_losses).mean() + args.kl_beta * kl_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(container.parameters(), 1.0)
        _step_opt(opt, xm)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[GRPO step {step:4d}/{args.steps}] loss={loss.item():.4f} reward={mean_rew:.3f} k3_kl={kl_pen.item():.4f}", flush=True)
    if args.out:
        _save_bundle(args.out, model, router, temp)
        print(f"[GRPO] saved -> {args.out}")


def cmd_calibrate_export(args: argparse.Namespace) -> None:
    _, _, device = detect_backend(args.device)
    tok = load_tokenizer(args.tokenizer)
    rows = [json.loads(l) for l in Path(args.val_dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    r_tok, r_dec, r_opt, r_tgt, _ = encode_decision_rows(rows, tok, args.seq_len, args.n_options)
    model, router, _ = _init_or_load_models(args.ckpt, args.apck, args.arch, args.arch_variant, max(tok.vocab_size, args.vocab_size), args.think_steps, device)
    model.eval()
    router.eval()

    all_logits, all_targets = [], []
    with torch.no_grad():
        for i in range(0, r_tok.size(0), args.batch_size):
            btok, bdec, bopt = r_tok[i : i + args.batch_size].to(device), r_dec[i : i + args.batch_size].to(device), r_opt[i : i + args.batch_size].to(device)
            h = model.encode_hidden(btok)
            ba = torch.arange(btok.size(0), device=device)
            all_logits.extend(router(h[ba, bdec], h[ba[:, None], bopt]).cpu().tolist())
            all_targets.extend(r_tgt[i : i + args.batch_size].tolist())

    t_opt = fit_temperature_f64(all_logits, all_targets)
    q_bb, q_rt = quantize_state_dict_int8(model.state_dict()), quantize_state_dict_int8(router.state_dict())
    fp_bytes = q_bb["fp32_bytes"] + q_rt["fp32_bytes"]
    int8_bytes = q_bb["q_bytes"] + q_rt["q_bytes"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "aphelion_apq8_v1", "v0_cfg": model.cfg.__dict__, "router_cfg": router.cfg.__dict__,
                "temperature": t_opt, "backbone_q8": q_bb["tensors"], "router_q8": q_rt["tensors"]}, args.out)
    print(f"[CalibrateExport] T_opt={t_opt:.4f} | FP32={fp_bytes/1e6:.2f}MB -> INT8={int8_bytes/1e6:.2f}MB ({fp_bytes/max(1,int8_bytes):.2f}x) -> {args.out}")
    if args.rckp_out:
        if model.cfg.arch_variant != "v0":
            raise ValueError("--rckp-out requires arch_variant='v0' for C++/CUDA binary layout")
        save_rckp(Path(args.rckp_out), model, router, temperature=t_opt, step=args.export_step)
        print(f"[CalibrateExport] saved bare-metal C++/CUDA RCKP -> {args.rckp_out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aphelion-Gate 2026 Post-Training CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--ckpt", default="")
        p.add_argument("--apck", default="")
        p.add_argument("--device", choices=["auto", "cuda", "tpu", "cpu"], default="auto")
        p.add_argument("--arch", choices=["15m", "200m"], default="15m")
        p.add_argument("--arch-variant", choices=["v0", "v1_modern", "v2_2026"], default="v2_2026")
        p.add_argument("--vocab-size", type=int, default=0)
        p.add_argument("--think-steps", type=int, default=2)
        p.add_argument("--optimizer", choices=["muon_adamw", "adamw"], default="muon_adamw")
        p.add_argument("--batch-size", type=int, default=4)
        p.add_argument("--seq-len", type=int, default=128)
        p.add_argument("--n-options", type=int, default=4)

    p_h = sub.add_parser("harvest-teacher")
    add_common(p_h)
    p_h.add_argument("--dataset", required=True)
    p_h.add_argument("--tokenizer", default="")
    p_h.add_argument("--student-ckpt", default="")
    p_h.add_argument("--hard-margin", type=float, default=0.25)
    p_h.add_argument("--api-url", default="https://openrouter.ai/api/v1/chat/completions")
    p_h.add_argument("--teacher-model", default="qwen/qwen3-235b-a22b")
    p_h.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p_h.add_argument("--limit", type=int, default=200)
    p_h.add_argument("--offline-demo", action="store_true")
    p_h.add_argument("--out", required=True)

    p_d = sub.add_parser("distill")
    add_common(p_d)
    p_d.add_argument("--shard", required=True)
    p_d.add_argument("--teacher-logits", default="")
    p_d.add_argument("--steps", type=int, default=30)
    p_d.add_argument("--lr", type=float, default=3e-4)
    p_d.add_argument("--distill-temp", type=float, default=2.0)
    p_d.add_argument("--alpha", type=float, default=0.7)
    p_d.add_argument("--out", default="")

    p_s = sub.add_parser("sft-cot")
    add_common(p_s)
    p_s.add_argument("--dataset", required=True)
    p_s.add_argument("--tokenizer", required=True)
    p_s.add_argument("--steps", type=int, default=30)
    p_s.add_argument("--lr", type=float, default=3e-4)
    p_s.add_argument("--cot-weight", type=float, default=0.25)
    p_s.add_argument("--out", default="")

    p_g = sub.add_parser("grpo")
    add_common(p_g)
    p_g.add_argument("--dataset", required=True)
    p_g.add_argument("--tokenizer", required=True)
    p_g.add_argument("--steps", type=int, default=20)
    p_g.add_argument("--lr", type=float, default=1e-4)
    p_g.add_argument("--group-size", type=int, default=4)
    p_g.add_argument("--kl-beta", type=float, default=0.05)
    p_g.add_argument("--seed", type=int, default=42)
    p_g.add_argument("--out", default="")

    p_c = sub.add_parser("calibrate-export")
    add_common(p_c)
    p_c.add_argument("--val-dataset", required=True)
    p_c.add_argument("--tokenizer", required=True)
    p_c.add_argument("--out", required=True)
    p_c.add_argument("--rckp-out", default="")
    p_c.add_argument("--export-step", type=int, default=0)

    args = parser.parse_args()
    {"harvest-teacher": cmd_harvest_teacher, "distill": cmd_distill, "sft-cot": cmd_sft_cot,
     "grpo": cmd_grpo, "calibrate-export": cmd_calibrate_export}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
