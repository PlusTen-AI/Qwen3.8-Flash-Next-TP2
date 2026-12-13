#!/usr/bin/env python3
"""moe_a4_check.py — P4300 moe_pf_a4 (kernels/moe/p4300_moe_pf_a4.cuh) on one GPU with rank 0's weights, no golden:
the A4 MoE call against a reference of b12x's A4 prefill rule written from the sources (the kernel file's header), and
its time against the W4A16 call. In the dev container (tools/agent.sh <name> --gpu python3 engine/tests/moe_a4_check.py).
Rows (synthetic: the checkpoint's calibrated input range is ~±10): Gaussian σ 1; one-hot rows (one 16-group of x non-zero:
FC1's fp32 sum is then one exact group term, so g / u / h are exact); rows with values past the saturating scale; tiny
rows (block scales round to 0: all codes 0); a zero row.
  x      the kernel's x codes / scales (decoded through its layout) == the reference rule on every row: exact
  h      the kernel's h codes / scales == the rule applied to the reference h (FC1 from the reference x codes, fp64 sums,
         fp32 · α, bf16, silu_and_mul as the engine's): exact on the one-hot rows' pairs; share elsewhere (an fp32 sum
         order can move a bf16 rounding)
  y      routed = bf16(Σ_k bf16(acc · w·α_down)) from the kernel's own h codes, fp64 sums: share bitwise, max rel
  rows   the A4 rows of an M=200 call == the same rows in M=1 calls and in an M=8192 call, == a rerun: bitwise
  ms     W4A16 vs A4 call at M = --perf-m (CUDA graph, best; stages by events), layers --layers
Exit 1 when an exact check fails."""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import names  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--layers", default="0,23,47")
ap.add_argument("--perf-m", default="8192,2048")
ap.add_argument("--ref-rows", type=int, default=24)
a = ap.parse_args()
LAYERS = [int(x) for x in a.layers.split(",")]
CK = "model.language_model.layers"
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False

table = ext.rank_table(a.model, 0, 2, "qa4")
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/core/weights.cc", "src/model/patches.cc"], log="/tmp/qa4-build.log")
w = ext.load("loader", ["src/core/weights.cc"], log="/tmp/qa4-build.log")
m.open(a.model, table, 0)
w.open(a.model, table, 0)
PI = m.a4_perm()
assert PI == [8, 10, 0, 2, 9, 11, 1, 3, 12, 14, 4, 6, 13, 15, 5, 7], PI
ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64, device=dev)
fails = []


def kmap(K):
    """storage nibble u of a row (byte u // 2, high nibble when u odd) → its k"""
    u = torch.arange(K)
    s, j, n = u // 64, (u % 64) // 8, u % 8
    wd = torch.tensor(ORDER)[j]
    pos = 8 * (wd & 1) + n
    return (64 * s + 16 * (wd >> 1) + torch.tensor(PI)[pos]).to(dev)


KM = {2560: kmap(2560), 320: kmap(320)}


def decode(codes_u8, scales_i32, K):
    """kernel layout → codes [N, K] (k order, int64) and group scales [N, K / 16] (uint8 as int64)"""
    b = codes_u8.long()
    nib = torch.stack([b & 15, b >> 4], -1).flatten(1)
    out = torch.empty_like(nib)
    out[:, KM[K]] = nib
    sc = scales_i32[:, :K // 64].contiguous().view(torch.uint8).long()
    return out, sc


def rule(v, gs):
    """b12x quantize_block_fp4 on rows v [N, K] (fp32 CPU), gs fp32 [N, 1] or scalar → codes [N, K], scales [N, K / 16]"""
    N, K = v.shape
    x = v.view(N, K // 16, 16)
    gs = torch.as_tensor(gs, dtype=torch.float32)
    if gs.dim() == 1:
        gs = gs.view(-1, 1)
    amax = x.abs().amax(-1)
    sf = torch.minimum((amax * gs) / 6.0, torch.tensor(448.0))
    sb = sf.to(torch.float8_e4m3fn)
    q = sb.float()
    zero = (q == 0) | (gs == 0)
    vs = torch.where(zero, torch.zeros_like(q), q / gs)
    mag = x.abs()
    th = [vs * c for c in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)]
    c = ((mag > th[0][..., None]).long() + (mag >= th[1][..., None]).long() + (mag > th[2][..., None]).long() +
         (mag >= th[3][..., None]).long() + (mag > th[4][..., None]).long() + (mag >= th[5][..., None]).long() +
         (mag > th[6][..., None]).long())
    c = torch.where(zero[..., None], torch.zeros_like(c), c)
    c = torch.where((c != 0) & (x < 0), c | 8, c)
    return c.view(N, K), sb.view(torch.uint8).long()


def chain_check(v32, gs):
    """the rule as b12x's if/elif chain (quantize_and_pack_16) on a sample, against rule(): the counting form's premise"""
    N, K = v32.shape
    c, sb = rule(v32, gs)
    x = v32.view(N, K // 16, 16)
    q = sb.to(torch.uint8).view(torch.float8_e4m3fn).float()
    vs = q / torch.as_tensor(gs, dtype=torch.float32)
    bad = 0
    for i in range(min(N, 8)):
        for gi in range(K // 16):
            t = [(vs[i, gi] * cc).item() for cc in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)]  # fp32 products
            for k in range(16):
                val = x[i, gi, k].item()
                mg = abs(val)
                if q[i, gi] == 0:
                    n = 0
                elif t[0] < mg < t[1]:
                    n = 1
                elif t[1] <= mg <= t[2]:
                    n = 2
                elif t[2] < mg < t[3]:
                    n = 3
                elif t[3] <= mg <= t[4]:
                    n = 4
                elif t[4] < mg < t[5]:
                    n = 5
                elif t[5] <= mg <= t[6]:
                    n = 6
                elif mg > t[6]:
                    n = 7
                else:
                    n = 0
                if n and val < 0:
                    n |= 8
                bad += n != int(c[i, 16 * gi + k])
    return bad


def wdq(p):
    """this rank's NVFP4 weight p (codes · e4m3 scale, no weight_scale_2), fp64 cuda [N, K]; and weight_scale_2"""
    b, shape, _, _ = w.slice(p + ".weight")
    b = b.view(shape[0], -1).to(dev).long()
    codes = torch.stack([b & 15, b >> 4], -1).flatten(1)
    s, sh, _, _ = w.slice(p + ".weight_scale.nvfp4_csf_fixed")
    s = s.view(sh[0], -1).to(dev).view(torch.float8_e4m3fn).double()
    g = w.slice(p + ".weight_scale_2")[0].view(torch.float32).item()
    return LUT[codes] * s.repeat_interleave(16, 1), g


def bf(x):
    return x.to(torch.bfloat16)


def silu_mul(g, u):  # the engine's silu_mul on bf16 values (fp32: g / (1 + exp(-g)) → bf16, × u → bf16)
    g32, u32 = g.float(), u.float()
    return bf(bf(g32 / (1.0 + torch.exp(-g32))).float() * u32)


def rows_for(M, seed, sat):
    """sat: the amplitude whose groups saturate the scale (amax · g1 / 6 = 448)"""
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    X = torch.randn(M, 2560, device=dev, generator=gen)
    k = 0
    for i in range(0, 48, 4):  # one-hot rows: one 16-group, ~calibrated size
        X[k].zero_()
        gi = (37 * i + 11) % 160
        X[k, 16 * gi:16 * gi + 16] = torch.randn(16, device=dev, generator=gen) * (2.0 + i / 8)
        k += 1
    X[k] = X[k] * sat  # past the saturating scale (amax ≈ 3 · sat: amax · g1 / 6 > 448)
    X[k + 1] = X[k + 1] * 1e-6  # block scales round to 0
    X[k + 2].zero_()
    return bf(X).contiguous(), list(range(12)), k


def check_layer(li):
    h = m.upload(0, li)
    g1, sc = m.a4_scales(h)
    sat = 2688.0 / g1  # amax · g1 / 6 = 448 (the widest expert's calibrated amax: input_scale = amax / (448 · 6))
    M = 200
    X, onehot, kx = rows_for(M, 1000 + li, sat)
    out, ids, tw, lg, routed, shared, hsh, nu = m.forward(h, X, True)
    xq, xs, hq, hs, utok = m.a4_last(M)
    again = m.forward(h, X, True)
    if not all(torch.equal(p, q) for p, q in zip((out, routed, shared), (again[0], again[4], again[5]))):
        fails.append(f"l{li} rerun")
    # x: every row
    cx, sx = decode(xq, xs, 2560)
    rc, rs = rule(X.float().cpu(), torch.tensor(g1, dtype=torch.float32))
    xbad = int((cx.cpu() != rc).sum()) + int((sx.cpu() != rs).sum())
    if xbad:
        fails.append(f"l{li} x codes/scales differ ({xbad})")
    cbad = chain_check(X.float().cpu()[:8], torch.tensor(g1, dtype=torch.float32))
    if cbad:
        fails.append(f"l{li} counting form != b12x chain ({cbad})")
    # pairs: sorted by (expert, row) = the kernel's
    pairs = sorted((int(e), r) for r in range(M) for e in ids[r].tolist())
    if [r for _, r in pairs] != utok.tolist():
        fails.append(f"l{li} pair order")
    ch, shq = decode(hq, hs, 320)
    xd = (LUT[rc.to(dev)] * rs.to(dev).to(torch.uint8).view(torch.float8_e4m3fn).double().repeat_interleave(16, 1))
    want = set(onehot) | set(range(12, 12 + a.ref_rows - len(onehot))) | {kx, kx + 1, kx + 2}
    hexact = hn = hgen = hgn = 0
    ybit = yn = 0
    yrel = 0.0
    cache = {}
    ref_routed = torch.zeros(M, 2560, dtype=torch.float32, device=dev)
    done_rows = set()
    by_row = {}
    for pi_, (e, r) in enumerate(pairs):
        if r in want:
            by_row.setdefault(r, []).append((e, pi_))
    for e in sorted({e for r in by_row for e, _ in by_row[r]}):
        if e not in cache:
            pe = f"{CK}.{li}.mlp.experts.{e}."
            cache[e] = (wdq(pe + "gate_proj"), wdq(pe + "up_proj"), wdq(pe + "down_proj"))
    for r, lst in by_row.items():
        ys = []
        for e, pi_ in sorted(lst):
            (wg, _), (wu, _), (wd, _) = cache[e]
            ag, au, g2, ad = (float(x) for x in sc[e])
            accg = (xd[r] @ wg.T).float()
            accu = (xd[r] @ wu.T).float()
            g = bf(accg * torch.tensor(ag, dtype=torch.float32))
            u = bf(accu * torch.tensor(au, dtype=torch.float32))
            hr = silu_mul(g, u)
            hc, hsr = rule(hr.float().view(1, -1).cpu(), torch.tensor(g2, dtype=torch.float32))
            same = bool(torch.equal(hc, ch[pi_:pi_ + 1].cpu()) and torch.equal(hsr, shq[pi_:pi_ + 1].cpu()))
            if r in onehot:
                hn += 1
                hexact += same
            else:
                hgn += 1
                hgen += same
            # FC2 from the kernel's own h
            hd = LUT[ch[pi_]] * shq[pi_].to(torch.uint8).view(torch.float8_e4m3fn).double().repeat_interleave(16)
            acc2 = (hd @ wd.T).float()
            k = ids[r].tolist().index(e)
            wsc = tw[r, k].float() * torch.tensor(ad, dtype=torch.float32)
            ys.append(bf(acc2 * wsc).float())
        s = torch.zeros(2560, dtype=torch.float32, device=dev)
        for y in ys:  # expert-id order, fp32
            s = s + y
        ref_routed[r] = bf(s).float()
        done_rows.add(r)
    rr = sorted(done_rows)
    got = routed[rr].float()
    ref = ref_routed[rr]
    ybit = int((got == ref).sum())
    yn = got.numel()
    yrel = float(((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)))
    if hexact != hn:
        fails.append(f"l{li} one-hot h {hexact}/{hn}")
    # rows: M=1 calls, M=8192 call
    rbad = 0
    for r0 in (0, 3, 12, 100, kx, M - 1):
        o1 = m.forward(h, X[r0:r0 + 1].contiguous(), True)
        rbad += not (torch.equal(o1[0], out[r0:r0 + 1]) and torch.equal(o1[4], routed[r0:r0 + 1]))
    big = torch.cat([rows_for(8192 - M, 77 + li, sat)[0], X]).contiguous()
    ob = m.forward(h, big, True)
    rbad += not (torch.equal(ob[0][-M:], out) and torch.equal(ob[4][-M:], routed))
    if rbad:
        fails.append(f"l{li} rows differ across calls ({rbad})")
    # size of the change: A4 out vs the W4A16 call
    w16 = m.forward(h, X, False)
    d = (out.float() - w16[0].float())
    cos = float(torch.nn.functional.cosine_similarity(out.float().flatten(), w16[0].float().flatten(), dim=0))
    print(f"[a4] layer {li}: g1 {g1:.6g} · x exact {M} rows ({'ok' if not xbad else 'DIFF'}) · h exact one-hot "
          f"{hexact}/{hn} pairs, other rows {hgen}/{hgn} · routed vs reference (kernel h) bitwise {ybit}/{yn} "
          f"({100 * ybit / max(1, yn):.3f}%) max rel {yrel:.2e} · rows M=1 / M=8192 / rerun "
          f"{'identical' if not rbad else 'DIFFERENT'} · A4 vs W4A16 out cos {cos:.6f} max abs {d.abs().max():.3g}",
          flush=True)
    return h


hs_ = {}
for li in LAYERS:
    hs_[li] = check_layer(li)

# time: W4A16 vs A4 per call (same rows, the same process)
for M in [int(x) for x in a.perf_m.split(",") if x]:
    for li in LAYERS:
        h = hs_[li]
        gen = torch.Generator(device=dev)
        gen.manual_seed(11 + li)
        X = bf(torch.randn(M, 2560, device=dev, generator=gen)).contiguous()
        res = {}
        for a4 in (False, True):
            best = None
            for _ in range(5):
                ms = m.prof(h, X, a4)
                best = ms if best is None else [min(p, q) for p, q in zip(best, ms)]
            t = min(m.bench([h], [X], 3, 3, a4) for _ in range(3))
            res[a4] = (t, best)
        (t0, s0), (t1, s1) = res[False], res[True]
        print(f"[ms] layer {li} M={M}: call (graph) W4A16 {t0 / 1e3:.3f} → A4 {t1 / 1e3:.3f} ms · routed up "
              f"{s0[4]:.3f} → {s1[4]:.3f} (A4: + x quant) · routed down + shared up {s0[5]:.3f} → {s1[5]:.3f} · "
              f"router..place {sum(s0[:4]):.3f} / {sum(s1[:4]):.3f} · shared down + combine {s0[6]:.3f} / {s1[6]:.3f}",
              flush=True)

print(f"[a4] {'all exact checks pass' if not fails else 'FAIL: ' + ' · '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
