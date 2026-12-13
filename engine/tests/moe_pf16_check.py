#!/usr/bin/env python3
"""moe_pf16_check.py — P4301 moe_pf16 (one MoE call over a 16K prompt chunk) and P4502 moe_comb_lanes (the call's shared
down + combine after it, over row ranges) on one GPU with rank 0's weights, no golden. In the dev container
(tools/agent.sh <name> --gpu python3 engine/tests/moe_pf16_check.py). The workspace is reserved for 16,384 rows.
  bits   per layer, A4 and W4A16: the 16,384-row call == its two 8192-row halves called apart (every output bit);
         a deferred call + moe_combine over ranges ([0, 8192, 16384], [0, 5000, 16384], [0, 16384]) == the whole call;
         the same with P2714 off (the base k_sdown); a deferred 8192-row call over [0, 4096, 8192] == its whole call
  ms     the A4 MoE of 16,384 rows: two 8192-row calls vs one call (CUDA graph, best of reps), and the stages of each
         (events: router..place, routed up incl. x quant, routed down + shared up, shared down + combine)
Exit 1 when a bit check fails."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import names  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--layers", default="0,23,47")
ap.add_argument("--parts", default="bits,ms")
a = ap.parse_args()
LAYERS = [int(x) for x in a.layers.split(",")]
PARTS = set(a.parts.split(","))
dev = torch.device("cuda")
N = 16384

table = ext.rank_table(a.model, 0, 2, "qmk")
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/core/weights.cc", "src/model/patches.cc"], log="/tmp/qmk-build.log")
m.open(a.model, table, 0)
m.reserve_rows(N)
P2714 = 2714
fails = []
hs = {li: m.upload(0, li) for li in LAYERS}
print(f"[pf16] workspace {m.rows()} rows · {m.ws_bytes() / 2**20:.1f} MiB", flush=True)


def eq(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16), y.view(torch.int16))


for li in LAYERS if "bits" in PARTS else []:
    h = hs[li]
    gen = torch.Generator(device=dev)
    gen.manual_seed(3 + li)
    X = torch.randn(N, 2560, device=dev, generator=gen).bfloat16().contiguous()
    res = []
    for a4 in (True, False):
        whole = m.forward_plain(h, X) if not a4 else m.forward(h, X, True)[0]
        halves = torch.cat([m.forward(h, X[:8192].contiguous(), a4)[0], m.forward(h, X[8192:].contiguous(), a4)[0]])
        ok = eq(whole, halves)
        for cuts in ([0, 8192, N], [0, 5000, N], [0, N]):
            ok = ok and eq(m.forward_defer(h, X, a4, cuts), whole)
        m.patch_set(P2714, False)
        base = m.forward(h, X, True)[0] if a4 else m.forward_plain(h, X)
        ok = ok and eq(base, whole) and eq(m.forward_defer(h, X, a4, [0, 8192, N]), whole)
        m.patch_set(P2714, True)
        w8 = m.forward(h, X[:8192].contiguous(), a4)[0]
        ok = ok and eq(m.forward_defer(h, X[:8192].contiguous(), a4, [0, 4096, 8192]), w8)
        res.append(f"{'A4' if a4 else 'W4A16'} {'identical' if ok else 'DIFFERENT'}")
        if not ok:
            fails.append(f"l{li} {'a4' if a4 else 'w16'}")
    print(f"[bits] layer {li}: 16384-row call vs halves, deferred + combine (3 splits, P2714 off too, 8192 rows): "
          + " · ".join(res), flush=True)

for li in LAYERS if "ms" in PARTS else []:
    h = hs[li]
    gen = torch.Generator(device=dev)
    gen.manual_seed(11 + li)
    X = torch.randn(N, 2560, device=dev, generator=gen).bfloat16().contiguous()
    X0, X1 = X[:8192].contiguous(), X[8192:].contiguous()
    t2 = min(m.bench([h, h], [X0, X1], 3, 3, True) for _ in range(3)) / 1e3
    t1 = min(m.bench([h], [X], 3, 3, True) for _ in range(3)) / 1e3

    def stages(Y):
        best = None
        for _ in range(5):
            ms = m.prof(h, Y, True)
            best = ms if best is None else [min(p, q) for p, q in zip(best, ms)]
        return [sum(best[:4]), best[4], best[5], best[6]]

    s8a, s8b, s16 = stages(X0), stages(X1), stages(X)
    s8 = [p + q for p, q in zip(s8a, s8b)]
    f = lambda v: " / ".join(f"{x:.3f}" for x in v)  # noqa: E731
    print(f"[ms] layer {li} A4 16384 rows: 2 × 8192 {t2:.3f} → 1 × 16384 {t1:.3f} ms ({t1 - t2:+.3f}) · stages "
          f"router..place / up (+x quant) / down + shared up / shared down + combine: 2 × 8192 {f(s8)} → {f(s16)}",
          flush=True)

print(f"[pf16] {'all bit checks pass' if not fails else 'FAIL: ' + ' · '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
