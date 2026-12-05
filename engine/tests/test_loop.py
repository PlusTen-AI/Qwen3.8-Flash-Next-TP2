"""loop family (src/kernels/loop: the loop adapter's kernels, docs/loop.md) on synthetic data, one GPU:
- each op against a float64 torch reference of its formula: bf16 outputs within 1 bf16 ulp of the exact value (the
  kernels sum in fp32; the shared combine 2: its σ is rounded to bf16 from an fp32 dot), fp32 outputs to 2e-6 of the
  largest value;
- batch invariance: a row alone (M = 1) bitwise the same row of a 32-row call, and a 32-row call's rows bitwise the
  same rows of a 100-row one (the LoRA down's M > 64 grouping).
Run alone (python3 engine/tests/test_loop.py) or through run_tests.py -k loop."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BF, F64 = torch.bfloat16, torch.float64
H, X4, R = 2560, 10240, 128
EPS = 1e-6
ROWS = (0, 7, 31)  # the rows checked alone


def _ulp(got, ref):
    """max |got − ref| in bf16 ulps of ref (ref float64; values below 1e-4 of the largest count at that floor: fp32
    sums of large terms are exact only to an absolute error)"""
    r = torch.maximum(ref.abs(), ref.abs().max() * 1e-4).clamp_min(2.0 ** -120)
    ulp = torch.exp2(torch.floor(torch.log2(r)) - 7)
    return ((got.to(F64) - ref).abs() / ulp).max().item()


def _rel(got, ref):
    return ((got.to(F64) - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def _norm64(x, w):  # per stream: x · (1 / sqrt(mean(x²) + ε)) · w
    x4 = x.to(F64).view(x.shape[0], 4, H)
    ms = (x4 * x4).mean(-1, keepdim=True)
    return (x4 / torch.sqrt(ms + EPS) * w.to(F64).view(1, 4, H)).reshape(x.shape[0], X4), ms


def run(m, say=print):
    torch.manual_seed(1234)
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(7)
    rn = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc  # noqa: E731
    bad = []

    def check(name, ok, msg):
        say(f"{'ok ' if ok else 'BAD'} {name}: {msg}")
        if not ok:
            bad.append(name)

    M = 100
    # ---- mean squares ----------------------------------------------------------------------------------------------
    Xs = rn(M, X4).to(BF)
    ms = torch.zeros(M, 8, device=dev)
    m.ms(Xs, ms, 8)
    ref = (Xs.to(F64).view(M, 4, H) ** 2).mean(-1)
    check("ms", _rel(ms[:, :4], ref) < 2e-6, f"rel {_rel(ms[:, :4], ref):.2e}")

    # ---- mixer ------------------------------------------------------------------------------------------------------
    S = rn(M, X4, sc=2.0).to(BF)
    X = rn(M, X4, sc=3.0).to(BF)
    norm = 1 + rn(X4, sc=0.1)
    A = rn(R, X4, sc=X4 ** -0.5)
    B = rn(X4, R, sc=0.05)
    gam, dk = rn(X4, sc=0.3), rn(X4, sc=0.05)
    msS = torch.zeros(M, 8, device=dev)
    m.ms(S, msS[:, 4:], 8)

    def mixer(rows):
        x = X[rows].clone()
        mm = msS[rows].clone()
        m.mixer(x, S[rows].contiguous(), mm[:, 4:], 8, norm, A, B, gam, dk)
        return x

    u, _ = _norm64(S, norm)
    d = (u @ A.to(F64).t()) @ B.to(F64).t()
    x64 = X.to(F64)
    ref = x64 + dk.to(F64) * x64 + gam.to(F64) * d
    got = mixer(slice(0, M))
    e = _ulp(got, ref)
    check("mixer", e <= 1.0, f"max {e:.2f} ulp, exact {(got.to(F64) == ref.to(BF).to(F64)).float().mean():.4f}")
    g32, g100 = mixer(slice(0, 32)), got
    same = all(torch.equal(mixer(slice(r, r + 1))[0], g32[r]) for r in ROWS) and torch.equal(g32, g100[:32])
    check("mixer rows", same, "row alone = row in 32 = row in 100" if same else "DIFFER")

    # ---- entry ------------------------------------------------------------------------------------------------------
    An = rn(M, X4, sc=2.0).to(BF)
    ns_w, na_w = 1 + rn(X4, sc=0.1), 1 + rn(X4, sc=0.1)
    Ea = rn(R, 2 * X4, sc=(2 * X4) ** -0.5)
    Eb = rn(X4, R, sc=0.05)
    gs, gm = torch.tanh(rn(X4, sc=0.7)), rn(X4, sc=0.3)
    msAS = torch.zeros(M, 8, device=dev)
    m.ms(An, msAS, 8)
    m.ms(S, msAS[:, 4:], 8)

    def entry(rows):
        x = torch.zeros(len(range(M)[rows]), X4, device=dev, dtype=BF)
        mm = msAS[rows].clone()
        m.entry(x, An[rows].contiguous(), S[rows].contiguous(), mm, mm[:, 4:], 8, ns_w, na_w, Ea, Eb, gs, gm)
        return x

    ns, _ = _norm64(S, ns_w)
    na, msa = _norm64(An, na_w)
    sh = (ns.view(M, 4, H) * torch.sqrt(msa + EPS)).reshape(M, X4)
    d = (torch.cat([ns, na], 1) @ Ea.to(F64).t()) @ Eb.to(F64).t()
    a64 = An.to(F64)
    ref = a64 + gs.to(F64) * (sh - a64) + gm.to(F64) * d
    got = entry(slice(0, M))
    e = _ulp(got, ref)
    check("entry", e <= 1.0, f"max {e:.2f} ulp, exact {(got.to(F64) == ref.to(BF).to(F64)).float().mean():.4f}")
    g32 = entry(slice(0, 32))
    same = all(torch.equal(entry(slice(r, r + 1))[0], g32[r]) for r in ROWS) and torch.equal(g32, got[:32])
    check("entry rows", same, "row alone = row in 32 = row in 100" if same else "DIFFER")

    # ---- LoRA down / up (the engine's shapes: GDN in 2560 → 64, out 3072 → 16, shared down 320 → 16, MoE 2560 → 48) ---
    for K, Rk in ((2560, 64), (3072, 16), (320, 16), (2560, 48)):
        x = rn(M, K, sc=1.5).to(BF)
        Al = rn(Rk, K, sc=K ** -0.5).to(BF)

        def down(rows):
            mid = torch.zeros(len(range(M)[rows]), Rk, device=dev, dtype=BF)
            m.lora_down(x[rows].contiguous(), Al, mid)
            return mid

        got = down(slice(0, M))
        ref = x.to(F64) @ Al.to(F64).t()
        e = _ulp(got, ref)
        check(f"lora_down {K}→{Rk}", e <= 1.0, f"max {e:.2f} ulp")
        g32 = down(slice(0, 32))
        same = all(torch.equal(down(slice(r, r + 1))[0], g32[r]) for r in ROWS) and torch.equal(g32, got[:32])
        check(f"lora_down {K}→{Rk} rows", same, "row alone = row in 32 = row in 100" if same else "DIFFER")
    mid = rn(M, 64, sc=2.0).to(BF)
    segs = [(5120, 0), (3072, 16), (24, 32), (24, 48)]  # GDN qkv ‖ z (one output) · b ‖ a (another), as gdn.proj
    Bs = [rn(n, 16, sc=0.05).to(BF) for n, _ in segs]
    y0 = rn(M, 8192).to(BF)
    t0 = rn(M, 48).to(BF)

    def up(rows):
        y, t = y0[rows].clone(), t0[rows].clone()
        m.lora_up(mid[rows].contiguous(), [(Bs[0], 0, y[:, :5120]), (Bs[1], 16, y[:, 5120:]), (Bs[2], 32, t[:, :24]),
                                           (Bs[3], 48, t[:, 24:])])
        return y, t

    y, t = up(slice(0, M))
    m64 = mid.to(F64)
    ry = y0.to(F64) + torch.cat([m64[:, :16] @ Bs[0].to(F64).t(), m64[:, 16:32] @ Bs[1].to(F64).t()], 1)
    rt = t0.to(F64) + torch.cat([m64[:, 32:48] @ Bs[2].to(F64).t(), m64[:, 48:] @ Bs[3].to(F64).t()], 1)
    e = max(_ulp(y, ry), _ulp(t, rt))
    check("lora_up", e <= 1.0, f"max {e:.2f} ulp")
    y32, t32 = up(slice(0, 32))
    same = all(torch.equal(up(slice(r, r + 1))[0][0], y32[r]) and torch.equal(up(slice(r, r + 1))[1][0], t32[r])
               for r in ROWS) and torch.equal(y32, y[:32]) and torch.equal(t32, t[:32])
    check("lora_up rows", same, "row alone = row in 32 = row in 100" if same else "DIFFER")
    Br = rn(512, 16, sc=0.05).to(BF)
    rd = torch.zeros(M, 512, device=dev)
    m.lora_up(mid, [(Br, 0, rd)])
    check("lora_up fp32", _rel(rd, m64[:, :16] @ Br.to(F64).t()) < 2e-6, f"rel {_rel(rd, m64[:, :16] @ Br.to(F64).t()):.2e}")

    # ---- the loop layers' shared expert combine -------------------------------------------------------------------------
    v = rn(M, H).to(BF)
    sg = rn(H, sc=0.02).to(BF)
    dn = rn(M, H, sc=0.5).to(BF)
    bo0 = rn(M, H).to(BF)

    def comb(rows):
        bo = bo0[rows].clone()
        m.shared_combine(v[rows].contiguous(), sg, dn[rows].contiguous(), bo)
        return bo

    got = comb(slice(0, M))
    sig = torch.sigmoid((v.to(F64) @ sg.to(F64)).to(BF).to(F64)).to(BF).to(F64)
    ref = bo0.to(F64) + (sig[:, None] * dn.to(F64)).to(BF).to(F64)
    e = _ulp(got, ref)
    check("shared_combine", e <= 2.0, f"max {e:.2f} ulp, exact {(got.to(F64) == ref.to(BF).to(F64)).float().mean():.4f}")
    g32 = comb(slice(0, 32))
    same = all(torch.equal(comb(slice(r, r + 1))[0], g32[r]) for r in ROWS) and torch.equal(g32, got[:32])
    check("shared_combine rows", same, "row alone = row in 32 = row in 100" if same else "DIFFER")
    torch.cuda.synchronize()
    return bad


def test_loop(ctx):
    m = ctx.ext("loop", ["src/kernels/loop/loop.cu"])
    bad = run(m, ctx.detail)
    return {"ok": not bad, "msg": "every op within its ulp bound, rows bitwise" if not bad else f"failed: {', '.join(bad)}"}


if __name__ == "__main__":
    import ext
    m = ext.load("loop", ["src/kernels/loop/loop.cu"], log=os.environ.get("LOOP_TEST_LOG", "/tmp/build-loop.log"))
    bad = run(m)
    print(f"[test loop] {'passed' if not bad else 'FAILED: ' + ', '.join(bad)}")
    sys.exit(1 if bad else 0)
