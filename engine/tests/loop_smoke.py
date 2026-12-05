#!/usr/bin/env python3
"""loop_smoke.py — the loop adapter on (docs/loop.md), both ranks (tools/tp2.sh … appends --rank R --head-ip IP):
init with the adapter (its init facts), one prompt read, n greedy tokens by plain decode steps on slot 0 and by the
server's speculative rounds on slot 1 (verify steps over every pass's GDN records, commit, the MTP drafter) — every
logits row finite, the same tokens both ways; rank 0 prints the facts, the tokens and their text. Exit 1 on a failure.
  python3 engine/tests/loop_smoke.py --table <tsv> [--adapter /work/loop/ckpt_final.safetensors] [--passes 2]"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "server"), os.path.join(HERE, "..", "..", "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import qlog  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--model", default="/models/Qwen3.8-Flash-Next-FP4-Local")
ap.add_argument("--table", required=True)
ap.add_argument("--adapter", default="/work/loop/ckpt_final.safetensors")
ap.add_argument("--passes", type=int, default=2)
ap.add_argument("--n", type=int, default=24)
a = ap.parse_args()
R0 = a.rank == 0
eng = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-loop-smoke{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
D = 4
cfg = iface.cfg(a.model, a.table, a.rank, 2, a.head_ip, 29611, 2, 16384, 2048, 128, draft={"kind": "mtp", "n": D},
                extra={"yarn_factor": 4.0, "yarn_ramp": 262144, "loop_adapter": a.adapter, "loop_passes": a.passes})
facts = eng.init(cfg)
iface.check_facts(facts, 2)
eng.draft_init("mtp", {"depth": D})
from tokenizers import Tokenizer  # noqa: E402
tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
text = ("<|im_start|>user\nWhat is the capital of France, and what river runs through it? Answer in one sentence."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
ids = tok.encode(text, add_special_tokens=False).ids
L = len(ids)
bad = []


def finite(lg, what):
    if not torch.isfinite(lg).all():
        bad.append(f"{what}: {int((~torch.isfinite(lg)).sum())} non-finite logits")


def read(slot):
    eng.reset(slot)
    eng.fill(iface.PROMPT, ids[:L - 1], list(range(L - 1)), [slot], [0, L - 1], [ids[L - 1]])


# slot 0: plain greedy steps
read(0)
lg = eng.step(iface.LAST, ids[L - 1:], [L - 1], [0], [0, 1], False, [])
finite(lg, "prompt")
plain = [int(lg[0].argmax())]
torch.cuda.synchronize()
t0 = time.time()
for i in range(a.n - 1):
    lg = eng.step(iface.DECODE, [plain[-1]], [L + i], [0], [0, 1], False, [])
    finite(lg, f"decode {i}")
    plain.append(int(lg[0].argmax()))
torch.cuda.synchronize()
dt_plain = (time.time() - t0) / max(1, a.n - 1)
# slot 1: the server's speculative rounds (greedy)
read(1)
eng.step(iface.LAST, ids[L - 1:], [L - 1], [1], [0, 1], False, [])
spec = [eng.spec_begin(1, 0.0, 1234, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
rounds = 0
while len(spec) < a.n and rounds < 4 * a.n:
    spec += eng.spec_round([1], True, [0])[0]
    rounds += 1
spec = spec[:a.n]
if spec != plain:
    bad.append(f"speculative tokens differ from plain greedy: {spec} vs {plain}")
if R0:
    lf = {k: v for k, v in dict(facts).items() if k.startswith("loop_")}
    qlog.info("loop smoke", f"facts {lf}")
    qlog.info("loop smoke", f"prompt {L} tokens · plain decode {dt_plain * 1000:.1f} ms a token (incl. first graphs) · "
                            f"{a.n} tokens in {rounds} rounds")
    qlog.info("loop smoke", f"tokens {plain}")
    qlog.info("loop smoke", f"text {tok.decode(plain, skip_special_tokens=False)!r}")
    for b in bad:
        qlog.error("loop smoke", b)
    (qlog.ok if not bad else qlog.error)("loop smoke", "finite logits, speculative = plain greedy" if not bad else
                                         f"{len(bad)} failure(s)")
sys.stdout.flush()
os._exit(1 if bad else 0)
