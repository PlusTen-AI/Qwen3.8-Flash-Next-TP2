#!/usr/bin/env python3
"""gate_loop.py — the loop adapter's gate (docs/loop.md): the engine (TP=2, both ranks) with the adapter on, every adapter
part recomputed from the engine's own taps by tools/ref/qwen_loop_ref.py (the reference code's math: jasontitus/
loopedqwen-next, cross-checked with alesha-pro/Strata; the taps: its docstring and tap_spec()), so a mistake shows at its
layer and part; then what only the whole engine shows. Run through tools/tp2.sh (it appends --rank and --head-ip):
  Q38_TREE=<t> tools/tp2.sh gate-loop python3 engine/tests/gate_loop.py [--passes 1,2,3]
Needs the binding's set_taps(rows) / taps() (without them only C, D, T=1 and the NLL lines run) and, for one load,
loop_passes(T) (1 ≤ T ≤ the init's passes; without it each T runs in a process of its own: the engine's device
memory goes only with its process).
Prompt: golden/prompts.json "code" (558 tokens, the chat template, thinking). Per T of --passes:
  A  one prefill step over the prompt, taps at --taps rows: the stock chain (an instance's input = the previous output,
     bitwise; the coda reads the last pass's exit), each pass's entry, the 16 mixers (an extra pass's layer inputs), and
     every LoRA site of every pass and of the coda — the delta from the site's own input (fp32 reference, the
     reference's bf16 serving path as the yardstick) and where it was added (ly = bf16(lb + ld))
  B  --decode greedy decode steps with taps (row 0): the same checks on the decode kernels and the passes' caches
  C  the cached path: the prompt less 16 as one step, then 16 single prompt-kind steps (slot 1) — logits against A,
     bitwise (prompt kind like A's rows: P4300 runs prompt rows' routed experts W4A4, decode rows' W4A16)
  D  greedy MTP rounds against plain greedy decoding from the prompt's end (--greedy tokens): identical
  T=1  the stock model: the MTP rounds' tokens = golden.json spec_tokens (the same calls as golden/qwen_golden.py)
  across T  the prelude's and pass 0's streams of A bitwise the same for every T; the prompt's next-token NLL, KL and
     top-1 agreement against T=1 (sanity: a broken loop costs nats; FAIL above +0.25 nats a token)
Each rank checks its own taps (row-parallel LoRA inputs gathered over gloo) and writes <out>/gate_loop-r<rank>.txt;
rank 0 prints. Exit 1 on any FAIL."""
import argparse
import datetime
import json
import os
import sys
import time

# the reference's fp32 matmuls in fp32: the NGC image sets TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 (float32 matmul precision
# "high"), so on the GPU every multi-row fp32 GEMM ran in TF32 — 12-06: step A's entry / mixers (18 rows) off by 10-140
# ulp in ~1 % of values while the same engine rows in step B (1 row: cuBLAS gemv, fp32) were within 0.5 ulp
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools", "ref")]
import ext  # noqa: E402
import iface  # noqa: E402
import names  # noqa: E402
import qwen_loop_ref as QR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--adapter", default="/work/loop/ckpt_final.safetensors", help="the adapter as the container sees it")
ap.add_argument("--passes", default="1,2,3")
ap.add_argument("--prompts", default=os.path.join(ROOT, "golden", "prompts.json"))
ap.add_argument("--golden", default=os.path.join(ROOT, "golden", "golden.json"))
ap.add_argument("--name", default="code")
ap.add_argument("--taps", type=int, default=16, help="tap rows of step A (every n/taps-th row and the last)")
ap.add_argument("--decode", type=int, default=3)
ap.add_argument("--greedy", type=int, default=24)
ap.add_argument("--out", default="/work/results/gate_loop")
ap.add_argument("--device", default="cuda", help="where the reference computes")
ap.add_argument("--child", type=int, default=-1, help="(internal) run only the k-th T of --passes in this process")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
R0 = a.rank == 0
PASSES = sorted({int(x) for x in a.passes.split(",")})
if a.child < 0 and len(PASSES) > 1:
    # One process per T, one after another (both ranks alike): the engine's close() leaves its device weights to the
    # process (model.cc ~Engine: "device memory goes with the process"), so a second init in the same process needs a
    # second copy of the weights — 12-06: T=1 left 51 GiB free, T=2's init ran out of memory in ple_upload (hc.cu:354).
    # What the later T compare against (T=1's logits, streams, greedy tokens, the checks so far) is carried in
    # <out>/carry-r<rank>.pt from one child to the next.
    import subprocess
    for k in range(len(PASSES)):
        rc = subprocess.run([sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--child", str(k)]).returncode
        if rc and (rc != 1 or k < len(PASSES) - 1):
            print(f"[gate-loop] rank {a.rank}: the T={PASSES[k]} process stopped (exit {rc})", flush=True)
            sys.exit(2)
    sys.exit(rc)
K = max(a.child, 0)  # this process's first T: PASSES[K] (its ports: + 10 K)
RUN = PASSES[K:K + 1] if a.child >= 0 else PASSES
CARRY = os.path.join(a.out, f"carry-r{a.rank}.pt")
L_, D_ = iface.LAST, iface.DECODE
SLOTS, CTX, MAX_ROWS, LOGIT_ROWS = 2, 73728, 16384, 640  # golden/qwen_golden.py's ctx and rows (its spec_tokens)
t0 = time.time()
log = []


def say(m, keep=True):
    if keep:
        log.append(m)
    if R0:
        print(f"[gate-loop] {m}", flush=True)


ids = json.load(open(a.prompts))[a.name]
n = len(ids)
golden_spec = None
if os.path.exists(a.golden):
    st = json.load(open(a.golden)).get("stages", {})
    golden_spec = st.get("spec_tokens", {}).get("values")
sel = sorted(set(range(0, n, max(1, n // a.taps))) | {n - 1})

# gloo between the two ranks (the row-parallel LoRA sites' inputs; nothing else crosses). On the host network the
# node's hostname resolves to loopback, so gloo would offer 127.0.0.1 to the other rank: bind it to the interface
# NCCL uses (tools/tp2.sh sets NCCL_SOCKET_IFNAME on each rank from the probe)
if os.environ.get("NCCL_SOCKET_IFNAME") and not os.environ.get("GLOO_SOCKET_IFNAME"):
    os.environ["GLOO_SOCKET_IFNAME"] = os.environ["NCCL_SOCKET_IFNAME"]
import torch.distributed as dist  # noqa: E402
dist.init_process_group("gloo", init_method=f"tcp://{a.head_ip}:{a.port + 97 + 10 * K}", rank=a.rank, world_size=2,
                        timeout=datetime.timedelta(minutes=30))


def gather_full(tp):
    """{"lx_o", "lx_down"}: both ranks' halves side by side (rank 0 first)"""
    out = {}
    for k in ("lx_o", "lx_down"):
        if k not in tp:
            continue
        x = tp[k].cpu().float().contiguous()  # (gloo moves fp32; bf16 → fp32 → bf16 is exact)
        parts = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(parts, x)
        out[k] = torch.cat(parts, -1).to(torch.bfloat16).to(tp[k].device)
    return out


E = ext.load("engine", ext.engine_sources(), log=f"{a.out}/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
import model as M  # noqa: E402  (server/model.py: reads Q38_LOOP_ADAPTER / Q38_LOOP_PASSES at init_extra)
HAS_TAPS = hasattr(E, "set_taps") and hasattr(E, "taps")
SWITCH = hasattr(E, "loop_passes")
say(f"rank {a.rank} · engine built {time.time() - t0:.0f} s · taps {'yes' if HAS_TAPS else 'NO (adapter checks skipped)'}"
    f" · loop_passes {'yes' if SWITCH else 'no (a process per T)'} · prompt {a.name} {n} tokens · tap rows {len(sel)}")
R = QR.LoopRef(a.adapter, device=a.device)
inits = 0


def start(T):
    global inits
    os.environ["Q38_LOOP_ADAPTER"] = a.adapter
    os.environ["Q38_LOOP_PASSES"] = str(T)
    cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port + 10 * (K + inits), SLOTS, CTX, MAX_ROWS, LOGIT_ROWS)
    E.init(cfg)
    ext.after_init(E, M)
    inits += 1
    say(f"init T={T} (extra loop_adapter {cfg['extra'].get('loop_adapter')!r}, loop_passes {cfg['extra'].get('loop_passes')})"
        f" · {time.time() - t0:.0f} s")


fails = []
stream0 = {}   # T → A's x_out of the prelude and pass 0 at the tap rows (cpu)
logitsA = {}   # T → A's logits (T=1 kept on the GPU for KL)
plain_tok = {}
if K > 0:  # the earlier T's processes: their checks, log, and what this T compares against
    cr = torch.load(CARRY, map_location="cpu", weights_only=False)
    fails += cr["fails"]
    log[:0] = cr["log"]
    stream0.update(cr["stream0"])
    plain_tok.update(cr["plain_tok"])
    logitsA.update(cr["logitsA"])  # (moved to the engine's logits' device where used)
    del cr


def taps_step(kind, toks, pos, slot, ss, rows, T, what):
    """one step with taps at `rows`; checks them; returns the step's logits (all rows)"""
    if HAS_TAPS:
        E.set_taps(rows)
    lg = E.step(kind, toks, pos, slot, ss, True, [])
    if not HAS_TAPS:
        return lg, None
    raw = E.taps()
    E.set_taps([])
    tp, bad = QR.decode_taps(raw, T)
    full = gather_full(tp)  # (both ranks call it whatever they found: the gather pairs up)
    if bad:
        say(f"T={T} {what}: taps not as requested — {'; '.join(bad[:8])}")
        fails.append(f"T={T} {what} taps: {bad[0]}")
        return lg, None
    lines, fl = QR.check_taps(R, tp, T, a.rank, 2, full)
    for x in lines:
        say(f"T={T} {what} {x}", keep=True)
    fails.extend(f"T={T} {what} {f}" for f in fl)
    return lg, tp


Tmax = max(PASSES)
if SWITCH:
    start(Tmax)
for T in RUN:
    if SWITCH:
        E.loop_passes(T)
    else:
        if inits:
            E.close()
        start(T)
    for s in range(SLOTS):
        E.reset(s)
    # A: one prefill step with taps
    t = time.time()
    lgA, tpA = taps_step(L_, ids, list(range(n)), [0], [0, n], sel, T, "A")
    say(f"T={T} A: {n} rows in one step {time.time() - t:.1f} s")
    if tpA is not None:
        stream0[T] = tpA["x_out"][:QR.CORE[1]].cpu()
    # B: greedy decode steps with taps (row 0)
    tok, p = int(lgA[-1].argmax()), n
    for i in range(a.decode):
        lg, _ = taps_step(D_, [tok], [p], [0], [0, 1], [0], T, f"B{i}")
        tok, p = int(lg[-1].argmax()), p + 1
    # C: the cached path on slot 1 against A — the last 16 prompt rows as single prompt-kind (LAST) steps: A's rows are
    # prompt rows, and P4300 moe_pf_a4 (on) runs prompt rows' routed experts W4A4, decode rows' W4A16 — a DECODE step
    # here would compare two expert forms (and leave slot 1's last 16 cache rows in the other form for D)
    cut = n - 16
    E.step(L_, ids[:cut], list(range(cut)), [1], [0, cut], False, [])
    lgC = torch.stack([E.step(L_, [ids[q]], [q], [1], [0, 1], False, [])[-1] for q in range(cut, n)])
    same = torch.equal(lgC.view(torch.int32), lgA[cut:n].view(torch.int32))
    dC = (lgC - lgA[cut:n]).abs().max().item()
    say(f"T={T} C: cached path (one step of {cut}, 16 single prompt-kind steps) against A: bitwise {same} · max |Δ| "
        f"{dC:.3g}")
    if not same:
        fails.append(f"T={T} C cached path max |Δ| {dC:.3g}")
    # D: plain greedy (slot 1 on from C) against greedy MTP rounds (slot 0 again)
    tok, plain = int(lgC[-1].argmax()), []
    for i in range(a.greedy):
        plain.append(tok)
        tok = int(E.step(D_, [tok], [n + i], [1], [0, 1], False, [])[-1].argmax())
    plain.append(tok)
    plain_tok[T] = plain
    E.reset(0)
    E.step(L_, ids, list(range(n)), [0], [0, n], False, [])
    E.spec_stats(True)
    spec = [E.spec_begin(0, 0.0, 1234, 0)]
    rounds, spec12 = 0, None
    while len(spec) < a.greedy + 1 or rounds < 12:
        spec += E.spec_round([0], True, [])[0]
        rounds += 1
        if rounds == 12:
            spec12 = list(spec)  # (golden/qwen_golden.py's spec_tokens: spec_begin + 12 rounds)
    stt = E.spec_stats(True)
    ok = spec[:a.greedy + 1] == plain
    say(f"T={T} D: {rounds} MTP rounds → {len(spec)} tokens · first {a.greedy + 1} = plain greedy {ok} · accepted "
        f"{stt['accepted'] / max(1, stt['verified']):.3f} of drafts · {stt['emitted'] / max(1, stt['rounds']):.2f} a round")
    if not ok:
        k = next(i for i, (x, y) in enumerate(zip(spec, plain)) if x != y)
        fails.append(f"T={T} D spec ≠ plain greedy at token {k}")
    if T == 1 and golden_spec is not None:
        g = spec12 == golden_spec
        say(f"T=1 golden: spec_begin + 12 MTP rounds = golden.json spec_tokens ({len(golden_spec)} tokens) {g}")
        if not g:
            fails.append("T=1 ≠ golden spec_tokens (the stock model)")
    # across T: NLL, KL, top-1 against T = 1 (or the first T run)
    lp = torch.log_softmax(lgA[:-1].float(), -1)
    nll = -lp.gather(1, torch.tensor(ids[1:], device=lp.device)[:, None]).mean().item()
    base = PASSES[0]
    if T == base:
        logitsA[T] = lgA
        say(f"T={T} prompt next-token NLL {nll:.4f}")
    else:
        lb_ = logitsA[base].to(lgA.device)
        lq = torch.log_softmax(lb_[:-1].float(), -1)
        kl = (lq.exp() * (lq - lp)).sum(-1)
        top = (lgA[:-1].argmax(-1) == lb_[:-1].argmax(-1)).float().mean().item()
        nb = -lq.gather(1, torch.tensor(ids[1:], device=lq.device)[:, None]).mean().item()
        div = next((i for i, (x, y) in enumerate(zip(plain_tok[T], plain_tok[base])) if x != y), None)
        say(f"T={T} vs T={base}: NLL {nll:.4f} vs {nb:.4f} (Δ {nll - nb:+.4f}) · KL mean {kl.mean().item():.4f} max "
            f"{kl.max().item():.3f} · top-1 agree {top:.3f} · greedy differs from token {div}")
        if nll - nb > 0.25:
            fails.append(f"T={T} NLL +{nll - nb:.3f} nats against T={base}")
        if T in stream0 and base in stream0:
            eq = torch.equal(stream0[T].view(torch.int16), stream0[base].view(torch.int16))
            say(f"T={T} vs T={base}: prelude + pass 0 streams at the tap rows bitwise {eq}")
            if not eq:
                bad = [L for L in range(QR.CORE[1]) if not torch.equal(stream0[T][L].view(torch.int16),
                                                                         stream0[base][L].view(torch.int16))]
                fails.append(f"T={T} pass-0/prelude streams differ from T={base} from L{bad[0]}")
    del lgA, lgC
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if 0 <= a.child < len(PASSES) - 1:  # a later T's process follows: carry, then exit (the verdict is the last one's)
    torch.save({"fails": fails, "log": log, "stream0": stream0, "plain_tok": plain_tok,
                "logitsA": {t: v.cpu() for t, v in logitsA.items()}}, CARRY)
    say(f"rank {a.rank}: T={RUN[0]} done · {time.time() - t0:.0f} s · next T in a new process", keep=False)
    E.close()
    dist.destroy_process_group()
    sys.stdout.flush()
    os._exit(0)
if a.child > 0 and os.path.exists(CARRY):
    os.remove(CARRY)
verdict = "PASS" if not fails else f"FAIL ({len(fails)})"
say(f"rank {a.rank}: {verdict} · {time.time() - t0:.0f} s")
for f in fails:
    say(f"  FAIL {f}")
with open(os.path.join(a.out, f"gate_loop-r{a.rank}.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
E.close()
dist.destroy_process_group()
sys.stdout.flush()
os._exit(0 if not fails else 1)
