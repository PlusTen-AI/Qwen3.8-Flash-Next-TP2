#!/usr/bin/env python3
"""qwen_loop_ref_check.py — tools/ref/qwen_loop_ref.py against the reference code itself, on the real adapter and
synthetic streams (no engine, CPU): jasontitus/loopedqwen-next (vllm_looped_qwen4_exp: the v3 config resolution,
_normalize_vllm_ckpt_tensors, PreFoldedFourStreamEntry, PreFoldedGroupedCrossPassMixer, fold_lora_pair_tp,
SlicedLoRALinear, LoopedQwen4ExpController.run_recurrent_trunk) and alesha-pro/Strata (vllm_looped_qwen38:
HCPreFoldedWorkspaceEntry, HCPreFoldedCrossPassMixer, fold_lora_pair). Then the gate's own checks (check_taps) on taps
made from the reference modules — they must pass — and with one planted mistake each — they must fail.
  python3 tools/ref/qwen_loop_ref_check.py --ckpt <adapter .safetensors> --jt <loopedqwen-next> --strata <Strata>
(--jt / --strata: the clones' roots, plus/models/qwen3.8-flash-next/ref/; read only)."""
import argparse
import os
import sys
import time
import types

import torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--jt", required=True)
ap.add_argument("--strata", required=True)
ap.add_argument("--rows", type=int, default=8)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, a.jt, os.path.join(a.strata, "vllm_looped_qwen38")]
import qwen_loop_ref as QR  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

os.environ["VLLM_LOOPED_CKPT"] = a.ckpt
from vllm_looped_qwen4_exp import layers as JL  # noqa: E402
from vllm_looped_qwen4_exp import modeling_looped_qwen4_exp as JM  # noqa: E402
from vllm_looped_qwen38 import layers as SL  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(max(1, os.cpu_count() // 2))
BF, H, X, N = torch.bfloat16, QR.H, QR.X, a.rows
t0 = time.time()
raw = load_file(a.ckpt)
R = QR.LoopRef(a.ckpt, tensors=raw)
fails = []


def say(m):
    print(f"[ref-check] {m}", flush=True)


def need(ok, what):
    if not ok:
        fails.append(what)
    return "ok" if ok else "FAIL"


def streams(scales=(0.8, 3.0, 12.0, 40.0)):
    """synthetic 4-stream rows: per-stream scales as in the HC highway, a few large channels"""
    x = torch.randn(N, 4, H)
    x = x * torch.tensor(scales).view(1, 4, 1)
    x[:, :, 7] *= 30.0
    return x.reshape(N, X).to(BF)


hf = types.SimpleNamespace(text_config=types.SimpleNamespace(hc_count=4, hidden_size=H))

# ---- 1. config and pass indices ------------------------------------------------------------------------------------
for T in (2, 3, 8):
    os.environ["VLLM_LOOPED_NUM_PASSES"] = str(T)
    rc = JM.resolve_vllm_loop_config(hf)
    mine = (R.cs, R.ce, R.mixer_layers, R.mixer_source, R.s_hat_mode, R.delta_rms_match, R.omega, R.coda, R.alpha,
            R.per_pass, R.max_slot)
    theirs = (rc.core_start, rc.core_end, rc.mixer_layers, rc.mixer_source, rc.s_hat_mode, rc.delta_rms_match,
              rc.loop_cd_omega, rc.coda_lora_layers, rc.lora_alpha, rc.per_pass_conditioning, rc.max_trained_slot)
    say(f"T={T} config {need(mine == theirs, f'config T={T}')}: {theirs[3:]} · gate ranks {rc.gate_lora_rank}/"
        f"{rc.coda_gate_lora_rank} · num_passes {rc.num_passes}")
rcT = {}
for T in (2, 3, 8):
    os.environ["VLLM_LOOPED_NUM_PASSES"] = str(T)
    rcT[T] = JM.resolve_vllm_loop_config(hf)
norm = JM._normalize_vllm_ckpt_tensors(raw, rcT[2])

# ---- 2. entry and mixers against both references -------------------------------------------------------------------
anchor, s_prev, xin = streams(), streams((1.1, 2.5, 15.0, 33.0)), streams((0.9, 3.5, 10.0, 45.0))
worst = {"jt": 0.0, "st": 0.0, "jt_bf": 0, "st_bf": 0, "n": 0}


def jt_entry(p, T):
    m = JL.PreFoldedFourStreamEntry(4, H, rcT[T].entry_rank, s_hat_mode=rcT[T].s_hat_mode)
    m.load_from_ckpt(norm, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_trained_slot=rcT[T].max_trained_slot,
                     delta_rms_match=rcT[T].delta_rms_match)
    return m


def jt_mixer(p, T, L):
    m = JL.PreFoldedGroupedCrossPassMixer(4, H, rcT[T].mixer_rank)
    m.load_from_ckpt(norm, layer_idx=L, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True,
                     max_trained_slot=rcT[T].max_trained_slot, delta_rms_match=rcT[T].delta_rms_match)
    return m


def st_entry(p, T):
    m = SL.HCPreFoldedWorkspaceEntry(H, 4, 128, eps=1e-6)
    m.load_from_ckpt(raw, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_slot=rcT[T].max_trained_slot)
    return m


def st_mixer(p, T, L):
    m = SL.HCPreFoldedCrossPassMixer(H, 4, 128, eps=1e-6)
    m.load_from_ckpt(raw, step_idx=L - 16, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_slot=rcT[T].max_trained_slot)
    return m


def rel(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm()).item()


with torch.no_grad():
    for T in (2, 3, 8):
        for p in range(1, T):
            mine = R.entry(p, T, anchor, s_prev)
            for k, mod in (("jt", jt_entry(p, T)), ("st", st_entry(p, T))):
                worst[k] = max(worst[k], rel(mod(anchor.float(), s_prev.float()), mine))
                worst[k + "_bf"] += int((mod(anchor, s_prev) != mine.to(BF)).sum())
            worst["n"] += mine.numel()
            for L in (range(16, 32) if T <= 3 else (16, 23, 31)):
                mine = R.mixer(p, T, L, xin, s_prev)
                for k, mod in (("jt", jt_mixer(p, T, L)), ("st", st_mixer(p, T, L))):
                    worst[k] = max(worst[k], rel(mod(xin.float(), s_prev.float()), mine))
                    worst[k + "_bf"] += int((mod(xin, s_prev) != mine.to(BF)).sum())
                worst["n"] += mine.numel()
ok = worst["jt"] < 1e-6 and worst["st"] < 1e-6 and worst["jt_bf"] + worst["st_bf"] <= 1e-4 * worst["n"]
say(f"entry + mixers (T 2, 3, 8; every pass) {need(ok, 'entry/mixers')}: fp32 rel worst jasontitus {worst['jt']:.1e} · "
    f"Strata {worst['st']:.1e} · bf16 outputs ≠ {worst['jt_bf']} / {worst['st_bf']} of {worst['n']:,}")

# ---- 3. LoRA folds (fp32) against both, every LoRA'd instance and site, TP 1 and both ranks of TP 2 -----------------
JT_SITE = {  # site → (jasontitus subkey, shard mode, col_blocks, num_heads)
    "qkv": ("linear_attn.in_proj_qkv", "col", (2048, 2048, 6144), None), "z": ("linear_attn.in_proj_z", "col", None, None),
    "b": ("linear_attn.in_proj_b", "col", None, None), "a": ("linear_attn.in_proj_a", "col", None, None),
    "out": ("linear_attn.out_proj", "row", None, None), "q": ("self_attn.q_proj", "col", None, None),
    "k": ("self_attn.k_proj", "col", None, 2), "v": ("self_attn.v_proj", "col", None, 2),
    "o": ("self_attn.o_proj", "row", None, None), "router": ("mlp.gate.lora_proj", "none", None, None),
    "sh_gate": ("mlp.shared_expert.gate_proj", "col", None, None), "sh_up": ("mlp.shared_expert.up_proj", "col", None, None),
    "sh_down": ("mlp.shared_expert.down_proj", "row", None, None)}


def jt_fold(s, L, p, T, rank, world, dtype=torch.float32):
    sub, mode, blocks, nh = JT_SITE[s]
    pi, ri = (p - 1, T - 1 - p) if p else (None, None)
    return JL.fold_lora_pair_tp(norm, f"layers.{L}.{sub}", lora_alpha=rcT[T].lora_alpha, p_idx=pi, rem_idx=ri,
                                per_pass=pi is not None, max_trained_slot=rcT[T].max_trained_slot, tp_rank=rank,
                                tp_size=world, shard_mode=mode, col_blocks=blocks, num_heads=nh, dtype=dtype)


def st_fold(s, L, p, T, dtype=torch.float32):
    leaf = QR.SITES[s][0]
    pre = f"core_steps.{L - 16}.layer." if p else f"coda.{L - 32}."
    pi, ri = (p - 1, T - 1 - p) if p else (None, None)
    return SL.fold_lora_pair(raw, pre + leaf, lora_alpha=rcT[T].lora_alpha, p_idx=pi, rem_idx=ri, per_pass=pi is not None,
                             dtype=dtype, max_slot=rcT[T].max_trained_slot)


nf, bad = 0, []
for T in (2, 3):
    for L, p in QR.lora_instances(T):
        for s in QR.SITES:
            mine1 = R.lora_fold(s, L, p, T)
            if mine1 is None:
                if jt_fold(s, L, p, T, 0, 1) is not None:
                    bad.append(f"T{T} L{L}p{p} {s}: the reference has a LoRA here")
                continue
            sa, sb = st_fold(s, L, p, T)
            ja, jb = jt_fold(s, L, p, T, 0, 1)
            for nm_, (x_a, x_b) in (("strata", (sa, sb)), ("jt tp1", (ja, jb))):
                if not (torch.equal(x_a, mine1[0].t()) and torch.equal(x_b, mine1[1].t())):
                    bad.append(f"T{T} L{L}p{p} {s} {nm_}")
            for r in (0, 1):
                ma, mb = R.lora_fold(s, L, p, T, r, 2)
                ja, jb = jt_fold(s, L, p, T, r, 2)
                if not (torch.equal(ja, ma.t()) and torch.equal(jb, mb.t())):
                    bad.append(f"T{T} L{L}p{p} {s} jt rank {r}")
            nf += 1
say(f"LoRA folds (T 2, 3: {nf} sites × TP 1 / rank 0 / rank 1, bitwise) {need(not bad, 'lora folds')}" +
    (f": {bad[:4]}" if bad else ""))
# the reference's bf16 serving path (SlicedLoRALinear on a bf16 base, CPU) = qwen_loop_ref's yardstick, bitwise
yb = []
with torch.no_grad():
    for (L, p, s) in ((16, 1, "qkv"), (19, 1, "q"), (19, 1, "o"), (20, 1, "router"), (31, 1, "sh_down"), (32, 0, "z"),
                      (35, 0, "v"), (39, 0, "sh_up")):
        for r in (0, 1):
            at, bt = jt_fold(s, L, p, 2, r, 2, dtype=BF)
            base = nn.Linear(at.shape[0], bt.shape[1], bias=False).to(BF)
            mod = JL.SlicedLoRALinear(base, [(0, bt.shape[1], at, bt)])
            x = torch.randn(N, at.shape[0]).to(BF)
            y = mod(x)
            mine = (base(x).float() + R.lora_delta(s, L, p, 2, x, r, 2, yard=True)).to(BF)
            yb.append(int((y != mine).sum()))
say(f"bf16 serving path (SlicedLoRALinear) = the yardstick {need(sum(yb) == 0, 'yardstick')}: ≠ {sum(yb)}")

# ---- 4. the wiring: the reference's controller on toy layers against qwen_loop_ref.trunk ----------------------------
C = [torch.randn(X) * 0.3 for _ in range(QR.NL)]


def toy(L, p, h):
    hf_ = h.float()
    return (hf_ * (1.0 + 0.002 * L) + 0.05 * torch.sin(hf_ * C[L]) + 0.01 * p + 0.001 * L).to(h.dtype)


class Toy(nn.Module):
    def __init__(self, L, p):
        super().__init__()
        self.L, self.p = L, p


class Theirs(QR.LoopRef):
    """qwen_loop_ref.trunk with the reference's own entry / mixer modules: the wiring alone"""
    def entry(self, p, T, anchor_, s_prev_):
        return jt_entry(p, T)(anchor_, s_prev_).float()

    def mixer(self, p, T, L, x, m_prev):
        return jt_mixer(p, T, L)(x, m_prev).float()


with torch.no_grad():
    h0 = streams((1.0, 1.0, 1.0, 1.0))
    for T in (1, 2, 3):
        ctrl = JM.LoopedQwen4ExpController.__new__(JM.LoopedQwen4ExpController)
        nn.Module.__init__(ctrl)
        rc = rcT.get(T) or JM.resolve_vllm_loop_config(hf)
        rc.num_passes = T
        ctrl.rcfg = rc
        ctrl.base_layers = [Toy(L, 0) for L in range(QR.NL)]
        ctrl.extra_pass_layers = [[Toy(L, p) for L in range(16, 32)] for p in range(1, T)]
        ctrl.entries = [jt_entry(p, T) for p in range(1, T)]
        ctrl.mixers = [{str(L): jt_mixer(p, T, L) for L in range(16, 32)} for p in range(1, T)]
        ctrl.final_mixer = lambda h: h
        calls = []

        def runner(layer, h, lid):
            assert lid == layer.L
            calls.append((layer.L, layer.p))
            return toy(layer.L, layer.p, h)

        out_j = JM.LoopedQwen4ExpController.run_recurrent_trunk(ctrl, h0, runner)
        mine_calls = []

        def fn(L, p, h):
            mine_calls.append((L, p))
            return toy(L, p, h)

        RT = Theirs(a.ckpt, tensors=raw)
        out_m = QR.trunk(RT, T, h0, fn)
        same = torch.equal(out_j, out_m) and calls == mine_calls == QR.instances(T)
        out_r = QR.trunk(R, T, h0, toy)
        say(f"T={T} wiring (their controller vs trunk(), {len(calls)} layer calls) {need(same, f'wiring T={T}')} · "
            f"trunk with qwen_loop_ref's own entry/mixers: rel {rel(out_r, out_j):.1e}")

# ---- 5. the gate's checks: reference-made taps pass, planted mistakes fail ------------------------------------------
RANK, W = 1, 2


class Eng(QR.LoopRef):
    """an engine that follows the reference except where a planted mistake replaces entry / mixer"""


def make_taps(T, entry_fn=None, mixer_m=None, coda_src=None, lora=None, place=None, yard=False):
    """taps as an engine would write them on rank RANK (toy layers; LoRA inputs and base outputs random). Returns (taps,
    both ranks' row-parallel inputs)."""
    tp = {}
    E = R
    if entry_fn or mixer_m:
        E = Eng(a.ckpt, tensors=raw)
        if entry_fn:
            E.entry = entry_fn
        if mixer_m:
            E.mixer = mixer_m
    QR.trunk(E, T, h0, toy, tp)
    if coda_src is not None:  # the coda read another stream: run the coda again from it
        k32 = QR.kidx(T, 32)
        h = tp["x_out"][coda_src]
        for i, L in enumerate(range(32, 48)):
            tp["x_in"][k32 + i] = h
            h = toy(L, 0, h)
            tp["x_out"][k32 + i] = h
    J = QR.lora_instances(T)
    g = torch.Generator().manual_seed(7)
    full = {}
    for t, sc in (("lx_attn", 1.0), ("lx_o", 0.5), ("lx_mlp", 1.0), ("lx_down", 0.3)):
        tp[t] = (torch.randn(len(J), N, QR.in_width(t, W), generator=g) * sc).to(BF)
        if t in ("lx_o", "lx_down"):  # rank 0's half first
            full[t] = torch.cat([(torch.randn(len(J), N, QR.in_width(t, W), generator=g) * sc).to(BF), tp[t]], -1)
    for s in QR.SITES:
        w = QR.site_width(s, W)
        ld = torch.zeros(len(J), N, w)
        lb = (torch.randn(len(J), N, w, generator=g) * 2.0).to(BF)
        for j, (L, p) in enumerate(J):
            x = tp[QR.SITES[s][3]][j]
            d = lora(s, L, p, T, x) if lora else R.lora_delta(s, L, p, T, x, RANK, W, yard=yard)
            if d is not None:
                ld[j] = d
        tp[f"ld_{s}"], tp[f"lb_{s}"] = ld, lb
        tp[f"ly_{s}"] = (lb.float() + (place(ld) if place else ld)).to(BF)
    return tp, full


def run(name, T, expect_fail, **kw):
    """expect_fail None: informational (a change below bf16 on this adapter's values may pass)"""
    tp, full = make_taps(T, **kw)
    lines, fl = QR.check_taps(R, tp, T, RANK, W, full)
    good = expect_fail is None or bool(fl) == expect_fail
    need(good, f"gate self-test {name}")
    say(f"gate {name}: {'caught' if fl else 'passes'} ({'informational' if expect_fail is None else 'as expected' if good else 'WRONG'})"
        + (f" — {fl[0][:120]}" if fl else ""))
    if expect_fail is None and "entry" in tp:  # how far the planted entry is from the reference's
        tr, _ = make_taps(T)
        c = QR.cmp_stream(tp["entry"][0], tr["entry"][0].float())
        say(f"   (its entry output against the reference's: {100 * c['neq']:.4f} % of values differ, worst {c['ulp']:.2f} ulp)")
    return lines


def e_tanh_gm(p, T_, an, sp):
    """the entry with tanh(gm) (the reference's delta_rms_match form, not this adapter's)"""
    W_ = "workspace_entry."
    gs, gm = R.entry_gates(p, T_)
    af, sf = an.float().reshape(-1, 4, H), sp.float().reshape(-1, 4, H)
    ns = QR._rms(sf) * R.f(W_ + "norm_s.weight").view(4, H)
    na = QR._rms(af) * R.f(W_ + "norm_a.weight").view(4, H)
    s_hat = ns * torch.sqrt(torch.mean(af * af, -1, keepdim=True) + QR.EPS)
    cat = torch.cat([ns.flatten(-2), na.flatten(-2)], -1)
    delta = ((cat @ R.f(W_ + "entry_a").t()) @ R.f(W_ + "entry_b").t()).reshape_as(af)
    return (af + gs * (s_hat - af) + torch.tanh(gm) * delta).reshape(-1, X)


def e_bf16_gemm(p, T_, an, sp):
    """the entry with its two inner products in bf16 (a lower precision than the reference's fp32)"""
    W_ = "workspace_entry."
    gs, gm = R.entry_gates(p, T_)
    af, sf = an.float().reshape(-1, 4, H), sp.float().reshape(-1, 4, H)
    ns = QR._rms(sf) * R.f(W_ + "norm_s.weight").view(4, H)
    na = QR._rms(af) * R.f(W_ + "norm_a.weight").view(4, H)
    s_hat = ns * torch.sqrt(torch.mean(af * af, -1, keepdim=True) + QR.EPS)
    cat = torch.cat([ns.flatten(-2), na.flatten(-2)], -1).to(BF)
    mid = (cat @ R.f(W_ + "entry_a").t().to(BF))
    delta = (mid @ R.f(W_ + "entry_b").t().to(BF)).float().reshape_as(af)
    return (af + gs * (s_hat - af) + gm * delta).reshape(-1, X)


def l_nogate(s, L, p, T_, x):
    fa = R.lora_fold(s, L, p, T_, RANK, W)
    if fa is None:
        return None
    a_, b_ = fa
    if p:
        pre = R.lora_prefix(L, p) + QR.SITES[s][0]
        b_ = b_ / (1.0 + R.f(pre + ".pass_delta")[p - 1] + R.f(pre + ".rem_delta")[T_ - 1 - p]).unsqueeze(0)
    return (x.float() @ a_.t()) @ b_.t()


def l_qkv_flat(s, L, p, T_, x):
    if s != "qkv":
        return R.lora_delta(s, L, p, T_, x, RANK, W)
    fa = R.lora_fold(s, L, p, T_)
    if fa is None:
        return None
    return (x.float() @ fa[0].t()) @ fa[1][RANK * 5120:(RANK + 1) * 5120].t()


with torch.no_grad():
    for T in (2, 3):
        lines = run(f"T={T} reference engine (fp32 deltas)", T, False)
        if T == 2:
            for x in lines:
                say("   " + x)
        run(f"T={T} reference engine (the reference's bf16 serving LoRA)", T, False, yard=True)
    run("entry gm tanh'd", 2, None, entry_fn=e_tanh_gm)
    run("entry s_prev = anchor", 2, True, entry_fn=lambda p, T_, an, sp: R.entry(p, T_, an, an))
    run("entry inner products in bf16", 2, None, entry_fn=e_bf16_gemm)
    run("mixer m_prev = its own input (layer tap) not s_{p-1}", 2, True, mixer_m=lambda p, T_, L, x, m: R.mixer(p, T_, L, x, x))
    run("coda reads pass 0's exit", 2, True, coda_src=QR.kidx(2, 31, 0))
    run("LoRA without the pass gates", 2, True, lora=l_nogate)
    run("qkv rank 1 rows as one flat half (not [Q|K|V] blocks)", 2, True, lora=l_qkv_flat)
    run("delta added one column off", 2, True, place=lambda d: torch.roll(d, 1, -1))
    run("T=3 LoRA pass/rem slots swapped", 3, True,
        lora=lambda s, L, p, T_, x: R.lora_delta(s, L, (T_ - p) if p else p, T_, x, RANK, W))
    run("T=3 LoRA pass/rem slots swapped, bf16 deltas (below the reference's own rounding)", 3, None,
        lora=lambda s, L, p, T_, x: R.lora_delta(s, L, (T_ - p) if p else p, T_, x, RANK, W, yard=True))
    run("T=3 entry pass/rem slots swapped", 3, True, entry_fn=lambda p, T_, an, sp: R.entry(T_ - p, T_, an, sp))
    run("T=3 mixer pass/rem slots swapped", 3, True, mixer_m=lambda p, T_, L, x, m: R.mixer(T_ - p, T_, L, x, m))

    # the adapter's parts at T=2 (the gate's sensitivity on real values)
    tg, gm = R.entry_gates(1, 2)
    g, dk = R.mixer_gates(1, 2, 16)
    pr = torch.stack([(R.f(k)[0] + R.f(k.replace("pass_delta", "rem_delta"))[0]).abs().mean()
                      for k in raw if k.endswith("pass_delta")])
    say(f"adapter at T=2: entry |tanh gs| mean {tg.abs().mean():.3f} max {tg.abs().max():.3f} · |gm| mean "
        f"{gm.abs().mean():.4f} max {gm.abs().max():.4f} · mixer L16 |g| {g.abs().mean():.4f} |dk| {dk.abs().mean():.4f} · "
        f"LoRA |pass_delta[0] + rem_delta[0]| a site: mean {pr.mean():.3f} max {pr.max():.3f}")

say(f"{'PASS' if not fails else 'FAIL: ' + '; '.join(fails)} · {time.time() - t0:.0f} s")
sys.exit(1 if fails else 0)
