#!/usr/bin/env python3
"""test_delta.py — the delta-rule library (engine/src/kernels/delta: decode / verify / commit) against a reference
build. This engine's own test binding of its delta-rule family (gdn: Qwen, kda: GLM — the one this engine has) is built
twice: from this tree, and with the family's kernel files from another revision (--old: a folder laid out like
engine/src that holds that revision's kernels/<family>/ files, first on the include path). Random weights and inputs
(no checkpoint); every output of plain, verify, commit and verify-with-pending (core, o, S, conv state, records)
compared bitwise; then µs of the verify step with pending rows (1 + DRAFTS rows, c=1 and c=4) and of the commit, old vs new.

  python3 engine/tests/test_delta.py --old /work/old-src     (inside the dev container, one GPU)

Both modules are loaded into one process with hidden symbols (each binds to its own kernels and patch table)."""
import argparse
import os
import sys
import time

import torch
from torch.utils import cpp_extension

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

ROOT = ext.ROOT  # engine/
dev = "cuda"
FAM = {  # family → (kernel file, binding sources besides it); MODEL: a new user of the library adds its line
    "gdn": ("kernels/gdn/gdn.cu", ["src/core/weights.cc", "src/model/patches.cc"]),
    "kda": ("kernels/kda/kda.cu", ["src/core/weights.cc", "src/model/patches.cc"]),
}


def build(fam, tag, inc):
    """The family's binding + kernel file under include roots `inc` (first wins), module <short>_delta_<tag>."""
    kfile, extra = FAM[fam]
    src = [os.path.join(ROOT, "tests", "bind", f"{fam}.cpp"), os.path.join(inc[0], kfile)] + \
        [os.path.join(ROOT, s) for s in extra]
    name = f"{ext.nm.SHORT}_delta_{tag}"
    bdir = os.path.join(ext.CACHE, f"delta_{tag}")
    os.makedirs(bdir, exist_ok=True)
    log = os.path.join(ext.CACHE, f"delta_{tag}.log")
    t = time.time()
    import contextlib
    import io
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            m = cpp_extension.load(name=name, sources=src, extra_include_paths=inc, build_directory=bdir,
                                   extra_cflags=["-O3", "-std=c++17", "-fvisibility=hidden"] + ext.NAMES,
                                   extra_cuda_cflags=ext.FLAGS + ["-Xcompiler", "-fvisibility=hidden"],
                                   with_cuda=True, verbose=True)
    finally:
        with open(log, "w") as f:
            f.write(buf.getvalue())
    print(f"[delta] built {name} ({fam}, {os.path.relpath(src[1], os.path.dirname(ROOT))}) · {time.time() - t:.0f} s")
    return m


def bits(t):
    return t.contiguous().view(torch.uint8)


class Check:
    def __init__(self):
        self.bad = 0

    def same(self, what, a, b):
        ok = torch.equal(bits(a), bits(b))
        if not ok:
            d = (bits(a) != bits(b)).nonzero()
            self.bad += 1
            print(f"[delta] DIFF {what}: {d.shape[0]} bytes differ (first at {d[0].tolist()})")
        return ok

    def case(self, name, outs_new, outs_old):
        ok = all([self.same(f"{name}.{k}", outs_new[k], outs_old[k]) for k in outs_new])
        print(f"[delta] {name}: {'bitwise equal' if ok else 'DIFFERS'} ({', '.join(outs_new)})")


def rnd(gen, *s, sc=1.0):
    return torch.randn(*s, generator=gen, device=dev) * sc


# ---- gdn (Qwen: 24 v-heads, 8 k-heads, qkvz [M, 8192] | ba [M, 48]) ------------------------------------------------
def gdn(mods, gen, ck, drafts):
    N = 8
    cw, A = rnd(gen, 5120, 4, sc=0.3).bfloat16(), -torch.exp(torch.rand(24, generator=gen, device=dev) * 2.7)
    dt, nw = rnd(gen, 24, sc=0.5), (1 + rnd(gen, 128, sc=0.1)).bfloat16()
    for m in mods.values():
        m.set_weights(0, cw, A, dt, nw)
        m.set_patch(False, 32)  # P2503 off: plain = the library kernel at any rows
    S0, cv0 = rnd(gen, N, 24, 128, 128, sc=0.02), rnd(gen, N, 3, 5120).bfloat16()
    rec0 = torch.zeros(N, mods["new"].rec_bytes(), dtype=torch.uint8, device=dev)

    def inputs(T):
        M = sum(T)
        return rnd(gen, M, 8192, sc=0.5).bfloat16(), rnd(gen, M, 48).bfloat16(), [0] + list(torch.tensor(T).cumsum(0))

    def run(case, fn):
        res = {}
        for k, m in mods.items():
            st = {"S": S0.clone(), "conv": cv0.clone(), "rec": rec0.clone()}
            res[k] = fn(m, st)
        ck.case(case, res["new"], res["old"])

    x, ba, ss = inputs([1, 7, 20])  # 20 rows: two on-chip chunks

    def plain(m, st):
        core, o = (torch.empty(x.shape[0], 3072, dtype=torch.bfloat16, device=dev) for _ in range(2))
        m.run(0, x, ba, st["S"], st["conv"], [0, 1, 2], [int(v) for v in ss], core, o)
        return {"core": core, "o": o, "S": st["S"], "conv": st["conv"]}
    run("plain B3 T1/7/20", plain)

    xs, bs, sss = inputs([1 + drafts, 16])
    xp, bp, ssp = inputs([1 + drafts, 1])

    def spec(m, st):
        core = torch.empty(xs.shape[0], 3072, dtype=torch.bfloat16, device=dev)
        m.run_spec(0, xs, bs, st["S"], st["conv"], st["rec"], [0, 3], [int(v) for v in sss], core)
        return {"core": core, "S": st["S"], "conv": st["conv"], "rec": st["rec"]}
    run(f"verify B2 T{1 + drafts}/16", spec)

    def commit(m, st):
        spec(m, st)
        m.commit(st["S"], st["conv"], st["rec"], [0, 3], [3, 16])
        return {"S": st["S"], "conv": st["conv"]}
    run("verify + commit n 3/16", commit)

    def pend(m, st):  # double-buffered (Qwen's two parities): pending in rows 0, 3; new rows into 4, 5
        spec(m, st)
        core = torch.empty(xp.shape[0], 3072, dtype=torch.bfloat16, device=dev)
        m.run_spec_pending(0, xp, bp, st["S"], st["conv"], st["rec"], [0, 3], [4, 5], [0, 3], [3, 16],
                           [int(v) for v in ssp], core)
        return {"core": core, "S": st["S"], "conv": st["conv"], "rec": st["rec"]}
    run(f"verify + pending 3/16 T{1 + drafts}/1", pend)

    for k, m in mods.items():
        us = [m.bench_spec_pending(0, B, 1 + drafts, 3, 200, 8, 1) for B in (1, 4)]
        cm = m.bench_commit(36, 1, 3, 50)
        print(f"[delta] µs {k}: verify+pending 3, {1 + drafts} rows: B1 {us[0]:.2f} · B4 {us[1]:.2f} "
              f"(graph, one layer) · commit 36 layers n 3 B1 {cm:.2f}")


# ---- kda (GLM: 32 heads 1:1, qkv [M, 12288] | β [M, 32] | g, z [M, 4096]) -------------------------------------------
def kda(mods, gen, ck, drafts):
    N = 8
    cw = rnd(gen, 12288, 4, sc=0.3).bfloat16().float()
    al, dt = torch.rand(32, generator=gen, device=dev) * 2.7, rnd(gen, 4096, sc=0.5)
    nw = (1 + rnd(gen, 128, sc=0.1)).bfloat16()
    for m in mods.values():
        m.set_weights(cw, al, dt, nw)
    sb, rb = mods["new"].state_bytes(), mods["new"].rec_bytes()
    bl0 = torch.zeros(N, sb, dtype=torch.uint8, device=dev)
    bl0[:, :32 * 128 * 128 * 4].view(torch.float32).copy_(rnd(gen, N, 32 * 128 * 128, sc=0.02))
    bl0[:, 32 * 128 * 128 * 4:].view(torch.bfloat16).copy_(rnd(gen, N, 3 * 12288).bfloat16())
    rec0 = torch.zeros(N, rb, dtype=torch.uint8, device=dev)

    def inputs(T):
        M = sum(T)
        return ([rnd(gen, M, 12288, sc=0.5).bfloat16(), rnd(gen, M, 32).bfloat16(), rnd(gen, M, 4096).bfloat16(),
                 rnd(gen, M, 4096).bfloat16()], [0] + [int(v) for v in torch.tensor(T).cumsum(0)])

    def run(case, fn):
        res = {}
        for k, m in mods.items():
            res[k] = fn(m, {"bl": bl0.clone(), "rec": rec0.clone()})
        ck.case(case, res["new"], res["old"])

    x, ss = inputs([1, 6, 12])  # 12 rows: two on-chip chunks

    def plain(m, st):
        core, o = (torch.empty(ss[-1], 4096, dtype=torch.bfloat16, device=dev) for _ in range(2))
        m.run(0, *x, st["bl"], [0, 1, 2], ss, core, o)
        return {"core": core, "o": o, "state": st["bl"]}
    run("plain B3 T1/6/12", plain)

    xs, sss = inputs([1 + drafts, 16])
    xp, ssp = inputs([1 + drafts, 3])

    def spec(m, st):
        core = torch.empty(sss[-1], 4096, dtype=torch.bfloat16, device=dev)
        m.verify(*xs, st["bl"], st["rec"], [0, 3], [0, 3], [0, 3], [0, 0], sss, core)
        return {"core": core, "state": st["bl"], "rec": st["rec"]}
    run(f"verify B2 T{1 + drafts}/16", spec)

    def commit(m, st):
        spec(m, st)
        m.commit(st["bl"], st["rec"], [0, 3], [0, 3], [3, 16])
        return {"state": st["bl"]}
    run("verify + commit n 3/16", commit)

    def pend(m, st):  # in place (GLM's records): pending rows 4 / 12 (two pending chunks of 8), new rows over them
        spec(m, st)
        core = torch.empty(ssp[-1], 4096, dtype=torch.bfloat16, device=dev)
        m.verify(*xp, st["bl"], st["rec"], [0, 3], [0, 3], [0, 3], [4, 12], ssp, core)
        return {"core": core, "state": st["bl"], "rec": st["rec"]}
    run(f"verify + pending 4/12 T{1 + drafts}/3", pend)

    for k, m in mods.items():
        us = [m.bench(0, B, 1 + drafts, 3, 8, 200) for B in (1, 4)]
        print(f"[delta] µs {k}: verify+pending 3, {1 + drafts} rows: B1 {us[0]:.2f} · B4 {us[1]:.2f} "
              "(graph, one layer)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True, help="engine/src-like folder: the reference revision's kernels/<family>/")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    src = os.path.join(ROOT, "src")
    fams = [f for f, (k, _) in FAM.items() if os.path.exists(os.path.join(src, k))]
    if len(fams) != 1:
        raise SystemExit(f"[delta] this engine has {len(fams)} delta-rule families ({', '.join(fams) or 'none'})")
    fam = fams[0]
    if not os.path.exists(os.path.join(a.old, FAM[fam][0])):
        raise SystemExit(f"[delta] --old {a.old}: no {FAM[fam][0]}")
    import model  # server/model.py (ext put server/ on the path): DRAFTS
    mods = {"new": build(fam, "new", [src]), "old": build(fam, "old", [os.path.abspath(a.old), src])}
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    ck = Check()
    {"gdn": gdn, "kda": kda}[fam](mods, gen, ck, model.DRAFTS)
    torch.cuda.synchronize()
    print(f"[delta] {fam}: {'ALL BITWISE EQUAL' if ck.bad == 0 else f'{ck.bad} OUTPUTS DIFFER'}")
    sys.exit(1 if ck.bad else 0)


if __name__ == "__main__":
    main()
