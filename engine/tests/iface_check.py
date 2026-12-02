#!/usr/bin/env python3
"""iface_check.py — the binding's iface 1 calls (docs/iface.md) against this engine's own (0.1.7) ones: the speculative
stages of the unification's golden run (qwen_golden.py: spec_tokens, copy_tokens, after_copy, sampled_tokens, batch1,
batch2) made the way the common scheduler makes them — fill(PROMPT, all but the last prompt row, next token) with the
MTP head over those rows, step(LAST, the last row), spec_begin(…, draft), spec_round(slots, draft_next, caps),
spec_copy(slot, copy, cap, follow, draft_next) — where qwen_golden.py runs the whole prompt in one step and the head
over it in spec_begin. The engine gives a row the same bits however a sequence's rows are split over steps and head
passes (model.h), so every stage must be the golden one: greedy tokens, the copy round, and the sampled tokens (they
depend on the drafts, so on the head's bits too). Run as qwen_golden.py (both ranks, tools/tp2.sh … --rank R):
  python3 engine/tests/iface_check.py --golden /work/golden/golden.json --rank R
Rank 0 prints each stage against golden.json's values and exits 1 if any differs."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "server"), os.path.join(HERE, "..", "..", "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import qlog  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--golden", default="/work/golden/golden.json")
ap.add_argument("--prompts", default="/work/golden/prompts.json")
ap.add_argument("--model", default="/models/Qwen3.8-Flash-Next-FP4-Local")
ap.add_argument("--table", default="/work/results/tables/Qwen3.8-Flash-Next-FP4-Local.tsv")
a = ap.parse_args()
R0 = a.rank == 0
eng = ext.load("engine", ext.engine_sources(), log=f"/work/results/build-iface{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
D = 4  # qwen_golden.py's depth (serve.toml server.draft_depth)
cfg = iface.cfg(a.model, a.table, a.rank, 2, os.environ["Q38_HEAD_IP"], 29611, 4, 73728, 16384, 128,
                draft={"kind": "mtp", "n": D}, extra={"yarn_factor": 4.0, "yarn_ramp": 262144})
iface.check_facts(eng.init(cfg), 2)
eng.draft_init("mtp", {"depth": D})
P = json.load(open(a.prompts))
code, ko = P["code"], P["ko"]
res = {}


def read(toks, slot, temp, top_k=0, top_p=1.0):
    """a prompt as the common scheduler reads it with checkpoints on: all but its last row (with the head, the next
    token given), then the last row alone, the first token and the first drafts"""
    L = len(toks)
    eng.reset(slot)
    eng.fill(iface.PROMPT, toks[:L - 1], list(range(L - 1)), [slot], [0, L - 1], [toks[L - 1]])
    eng.step(iface.LAST, toks[L - 1:], [L - 1], [slot], [0, 1], False, [])
    return eng.spec_begin(slot, temp, 1234, 0, top_k, top_p, 0.0, 1.0, 0.0, 0.0, True)


out = [read(code, 1, 0.0)]
for _ in range(12):
    out += eng.spec_round([1], True, [0])[0]
res["spec_tokens"] = out
if eng.patch_on("copy_draft"):
    res["copy_tokens"] = eng.spec_copy(1, code[20:35], 0, 0, True)
ac = []
for _ in range(2):
    ac += eng.spec_round([1], True, [0])[0]
res["after_copy"] = ac
s2 = [read(ko, 2, 1.0, 20, 0.95)]
for _ in range(8):
    s2 += eng.spec_round([2], True, [0])[0]
res["sampled_tokens"] = s2
b1, b2 = [], []
for _ in range(4):
    r = eng.spec_round([1, 2], True, [0, 0])
    b1 += r[0]
    b2 += r[1]
res["batch1"], res["batch2"] = b1, b2
bad = 0
if R0:
    G = json.load(open(a.golden))["stages"]
    for k, v in res.items():
        same = G[k].get("values") == v
        bad += not same
        (qlog.ok if same else qlog.error)("iface", f"{k}: {'same as golden' if same else 'DIFFERENT'} · {v}")
    st = eng.spec_stats(False)
    qlog.info("iface", f"spec_stats {dict(st)} · verified (last) {eng.spec_verified()}")
    (qlog.ok if not bad else qlog.error)("iface", "every stage the golden one" if not bad else f"{bad} stage(s) differ")
sys.stdout.flush()
os._exit(1 if bad else 0)
