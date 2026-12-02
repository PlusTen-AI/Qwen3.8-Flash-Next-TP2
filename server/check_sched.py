"""Scheduler policy with a fake engine (no GPU, no model; plain Python): which prompt reads the next prefill chunk
(a short prompt cuts in, long ones take turns), the shared checkpoint pool kept by recency (a busy slot's checkpoint
makes room — the soak's finding 2: a long text asked again with another question while agent slots were busy came back
cold) and saved over without unmap / map at the cap, server.decode_chunk pieces. Run: python3 server/check_sched.py"""
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "tools")]
import scheduler as S  # noqa: E402

EOS = 2


class FakeEngine:
    """records prefill steps (slot, first position, rows); a request decodes `marker - 1000` rounds (its prompt's first
    token is the marker), then EOS; checkpoints remember their token counts. pool=N: a shared KV pool of N chunks (a
    slot maps tokens // 100 + 1 chunks as it grows, a pool checkpoint CK chunks while it holds one; ckpt_share maps the
    holder's chunks below the count again — n // 100, counted once — and copies one)"""
    CK = 28

    def __init__(self, pool=0, slots=4):
        self.steps, self.rounds, self.ck, self.pos = [], {}, {}, {}
        self.total, self.slots, self.held, self.mapped = pool, slots, {}, set()
        self.share = {}  # slot → (holder, chunks it maps from the holder)
        self.log, self.drops, self.maps = [], [], 0  # ("P", slot, pos, rows) / ("R",) in call order; (cid, keep); maps

    # ---- the KV pool (rank 0's queries) ----
    def kv_need(self, n):
        return n // 100 + 1

    def kv_total(self):
        return self.total

    def kv_held(self, s):
        return self.held.get(s, 0)

    def kv_free(self):
        return (self.total - sum(self.held.values()) + sum(k for _, k in self.share.values())
                - self.CK * len(self.mapped))

    def kv_full(self, n):
        return n // 100

    def kv_sole(self, s):
        out = sum(k for d, k in self.share.values() if d == s)
        return max(0, self.held.get(s, 0) - self.share.get(s, (0, 0))[1] - out)

    def ckpt_share(self, s, cid):
        n, d = self.ck[cid]
        assert d != s and not self.held.get(s) and self.pos.get(d, 0) >= n, (s, cid, n, d)
        assert self.kv_free() >= 1, "the server shared without room for the copy"
        self.share[s] = (d, self.kv_full(n))
        self.held[s] = self.kv_full(n) + 1
        self.pos[s] = n
        return n

    def ckpt_chunks(self):
        return self.CK

    def _map_ck(self, cid):
        if self.total and cid >= self.slots and cid not in self.mapped:
            assert self.kv_free() >= self.CK, "the server took a checkpoint without room"
            self.mapped.add(cid)
            self.maps += 1

    def _grow(self, s, n):
        if self.total:
            need = self.kv_need(n)
            assert need - self.held.get(s, 0) <= self.kv_free(), "the server grew a slot without room"
            self.held[s] = max(self.held.get(s, 0), need)

    def reset(self, s):
        self.held[s] = 0
        self.share.pop(s, None)
        for t in [t for t, (d, _) in self.share.items() if d == s]:  # the other holder keeps those chunks alone
            del self.share[t]
        for c in [c for c, v in self.ck.items() if v[1] == s]:
            self.mapped.discard(c)
            del self.ck[c]

    def ckpt_drop(self, cid, keep=False):  # keep: forgotten, its chunks stay mapped for a save over them
        self.drops.append((cid, keep))
        if not keep:
            self.mapped.discard(cid)
        self.ck.pop(cid, None)

    def patch_on(self, name):
        return True  # P011 last_row_in_chunk (the default)

    def step(self, ids, pos, slots, cu, *a):
        s = slots[0]
        if pos[0] == 0:
            self.rounds[s] = max(0, ids[0] - 1000)
        self._grow(s, pos[-1] + 1)
        self.steps.append((s, pos[0], len(ids)))
        self.log.append(("P", s, pos[0], len(ids)))
        self.pos[s] = pos[-1] + 1
        time.sleep(0.005)  # a chunk takes time: requests arrive while a long read is going
        snaps = a[2] if len(a) > 2 else []
        if len(a) > 1 and a[1] >= 0:  # P011: the slot's own snapshot before that row
            self.ck[s] = (pos[0] + a[1], s)
        for row, cid in snaps:
            self._map_ck(cid)
            self.ck[cid] = (pos[0] + row, s)

    def ckpt_save(self, s, cid):
        self._map_ck(cid)
        self.ck[cid] = (self.pos[s], s)

    def ckpt_load(self, s, cid):
        self.pos[s] = self.ck[cid][0]
        return self.ck[cid][0]

    def snapshot(self, s):
        pass

    def spec_first(self, s, *a):
        return EOS if self.rounds.get(s, 0) == 0 else 7

    def spec_round(self, slots):
        self.log.append(("R",))
        out = []
        for s in slots:
            self._grow(s, self.pos[s] + 8)
            self.pos[s] += 1
            self.rounds[s] = self.rounds.get(s, 0) - 1
            out.append([EOS] if self.rounds[s] <= 0 else [7])
            time.sleep(0.002)
        return out

    def __getattr__(self, name):  # reset, ckpt_drop, mtp_step, spec_rest, spec_depth, set_mrope, ...: nothing to do
        return lambda *a, **k: None


def serve(sched):
    t = threading.Thread(target=sched.run, daemon=True)
    t.start()
    return t


def req(prompt, label):
    done = threading.Event()

    def push(toks, fin):
        if fin:
            done.set()
    r = S.Req(prompt, 64, 1.0, 20, 0.95, 0, push, label)
    r.done = done
    return r


def text(marker, n, seed):
    return [marker] + [10 + (seed * 7919 + i * 31) % 5000 for i in range(n - 1)]


bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print(("ok   " if ok else "FAIL ") + what)


# 1. prefill order: a long read (10 chunks) and a short prompt arriving after its first chunk; then two long ones
eng = FakeEngine()
sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4")
long_a = req(text(1000, 10 * 1024, 1), "long")
sc.submit(long_a)
th = serve(sc)
while not any(s == 0 for s, _, _ in eng.steps):
    time.sleep(0.001)
short = req(text(1000, 300, 2), "short")
sc.submit(short)
short.done.wait(5)
long_a.done.wait(5)
order = [s for s, _, _ in eng.steps]
k = order.index(1)
check(short.done.is_set() and k <= 2, f"short prompt cut in after ≤ 2 long chunks (after {k}), order {order[:6]}…")
eng.steps.clear()
a, b = req(text(1000, 4 * 1024, 3), "a"), req(text(1000, 4 * 1024, 4), "b")
sc.submit(a)
sc.submit(b)
a.done.wait(5)
b.done.wait(5)
order = [s for s, _, _ in eng.steps]
sa, sb = a.slot.i, b.slot.i  # a's last chunk fits in one chunk while b still needs two: a cuts in
check(order == [sa, sb, sa, sb, sa, sa, sb, sb], f"two long reads take turns, a rest that fits in one chunk cuts in: {order}")
sc.drain(time.time() + 5)
th.join(5)

# 2. checkpoints kept by recency: 2 pool buffers both held by a busy slot; a long text read on another slot still gets
# its tail checkpoint (the busy slot's oldest makes room), so the same text with another question reuses it
for fixed in (True, False):
    eng = FakeEngine()
    sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", checkpoints=2)
    if not fixed:  # the old rule: only idle slots' checkpoints make room
        def old_alloc(s, avoid=(), more=0, sc=sc):
            if not sc.ck_free:
                idle = [c for c, o in sc.ck_owner.items() if sc.slots[o].req is None]
                if not idle:
                    return None
                cid = min(idle, key=lambda c: sc.ck_time[c])
                del sc.slots[sc.ck_owner[cid]].ck[cid]
                sc._ck_free(cid)
            cid = sc.ck_free.pop()
            sc.ck_owner[cid], sc.ck_time[cid] = s.i, time.time()
            return cid
        sc._ck_alloc = old_alloc
    th = serve(sc)
    agent = req(text(1000 + 400, 3000, 5), "agent")  # decodes 400 rounds: busy throughout
    sc.submit(agent)
    while not agent.slot or agent.state != "decode":
        time.sleep(0.001)
    held = [len(s.ck) - 1 for s in sc.slots]
    doc = text(1000, 3000, 6)
    q1 = req(doc, "doc+q1")
    sc.submit(q1)
    q1.done.wait(5)
    q2 = req(doc[:2900] + text(1000, 100, 7)[1:] + [11], "doc+q2")
    sc.submit(q2)
    q2.done.wait(5)
    busy = agent.state != "done"
    label = "global LRU" if fixed else "old rule (idle slots only)"
    want = 3000 - S.CKPT_TAIL  # the tail checkpoint (or the later chunk boundary, 2048 — both precede the new question)
    ok = (want <= q2.cached <= 2900) if fixed else (q2.cached == 0)
    check(ok and busy, f"{label}: agent held {held[agent.slot.i]} pool checkpoints while busy · same text + another "
                       f"question reused {q2.cached} (want {f'{want}…2900' if fixed else 0})")
    st, free, ev = sc.ck_status()
    check(isinstance(free, int) and all(len(x) == 4 for x in st), f"ck_status: {[(i, b, n, [(c, m) for c, m, _ in ck]) for i, b, n, ck in st if ck]}")
    sc.drain(time.time() + 5)
    th.join(5)

# 3. checkpoints in the shared KV pool: their room is free pool memory. Agents keep their slots busy and take a
# checkpoint every turn; with room the long text's checkpoint stays (64 buffers, none dropped), with little room the
# least recently used checkpoints go and the long text's own is dropped only when it is the oldest
for room, want_reuse in ((4000, True), (400, False)):
    eng = FakeEngine(pool=room)
    sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", checkpoints=64, kv=eng, output_reserve=64)
    th = serve(sc)
    doc = text(1000, 6000, 8)
    q1 = req(doc, "doc+q1")
    sc.submit(q1)
    q1.done.wait(5)
    turns = []
    for t in range(12):  # agent turns on the other slots: each a longer prompt → a tail checkpoint per turn
        rs = [req(text(1000 + 2, 3000 + 400 * t, 20 + a)[:2600 + 400 * t] + text(1000, 400, 40 + t)[1:], f"a{a}t{t}")
              for a in range(2)]
        for r in rs:
            sc.submit(r)
        for r in rs:
            r.done.wait(5)
        turns.append(eng.kv_free())
    q2 = req(doc[:5900] + text(1000, 100, 9)[1:] + [11], "doc+q2")
    sc.submit(q2)
    q2.done.wait(5)
    st, free, ev = sc.ck_status()
    held = sum(len(ck) for _, _, _, ck in st)
    ok = (q2.cached >= 6000 - S.CKPT_TAIL) if want_reuse else (eng.kv_free() >= 0)
    check(ok, f"pool {room} chunks: {held} checkpoints held ({held * eng.CK} chunks), {ev} dropped for room · same text "
              f"+ another question reused {q2.cached} · free {eng.kv_free()} (never negative: room asked first)")
    sc.drain(time.time() + 5)
    th.join(5)

# 5. a long text sent 4 at once while one slot holds it (a benchmark's "4 at once" after "1 at once", or agents that
# share a long context): the first continues on that slot, the other three take its checkpoint while it is busy —
# its caches mapped again, nothing read again (one row each). With another token right after the slot's checkpoint
# (the MTP head's cache there would be wrong) neither the slot itself nor the others take that checkpoint: the
# longest one below it instead (the last chunk boundary), the first on the slot, the other three shared.
for same in (True, False):
    eng = FakeEngine(pool=4000)
    sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", checkpoints=16, kv=eng, output_reserve=64)
    th = serve(sc)
    doc = text(1000, 6000, 10)
    first = req(doc, "alone")
    sc.submit(first)
    first.done.wait(5)
    n0 = len(eng.steps)
    ask = doc if same else doc[:5998] + [12, doc[5999]]  # the token after the slot's own checkpoint (5998) differs
    rs = [req(list(ask), f"x{i}") for i in range(4)]
    for r in rs:
        sc.submit(r)
    for r in rs:
        r.done.wait(5)
    rows = [k for _, _, k in eng.steps[n0:]]
    how = sorted(r.reuse for r in rs)
    cached = sorted(r.cached for r in rs)
    if same:
        ok = how == ["own", "shared", "shared", "shared"] and cached == [5998] * 4 and rows == [2] * 4
    else:
        ok = (how == ["checkpoint", "shared", "shared", "shared"] and len(set(cached)) == 1
              and 6000 - S.CKPT_TAIL <= cached[0] < 5998 and max(rows) <= S.CKPT_TAIL)
    ok &= all(r.done.is_set() for r in rs)
    check(ok, f"{'same text' if same else 'another token after its checkpoint'} 4 at once: {how} · reused {cached} · rows read "
              f"{rows} · free {eng.kv_free()} of {eng.total}")
    sc.drain(time.time() + 5)
    th.join(5)
    for i in range(4):  # emptied slots give every chunk back, shared ones once
        eng.reset(i)
    check(eng.kv_free() == eng.total - eng.CK * len(eng.mapped), f"after: free {eng.kv_free()} · {len(eng.mapped)} "
                                                                   f"checkpoints mapped")

# 6. the next turn continues from the slot's history only when the prompt's next token is the one the MTP head's
# cache at its last position was written with (the reply's last token): another one → an earlier checkpoint
for nxt_same in (True, False):
    eng = FakeEngine(pool=4000)
    sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", checkpoints=16, kv=eng, output_reserve=64)
    th = serve(sc)
    first = req(text(1002, 3000, 11), "turn 1")
    sc.submit(first)
    first.done.wait(5)
    h, tail = list(first.slot.hist), first.slot.tail
    turn2 = req(h + [tail if nxt_same else tail + 77] + text(1000, 200, 12)[1:], "turn 2")
    sc.submit(turn2)
    turn2.done.wait(5)
    ok = (turn2.reuse == "cur" and turn2.cached == len(h)) if nxt_same else (turn2.reuse != "cur" and turn2.cached < len(h))
    check(ok and tail == EOS, f"next turn, {'the reply' if nxt_same else 'another'}'s last token next: {turn2.reuse} "
                              f"{turn2.cached} of {len(h)} (tail {tail})")
    sc.drain(time.time() + 5)
    th.join(5)

# 7. server.decode_chunk: while a reply decodes, a long prompt's chunks are read in pieces (≥ MIN_PIECE rows, the
# chunk's rest ≥ MIN_PIECE) with a decode round between two; the chunk ends (the boundary checkpoint) and the planned
# checkpoints land where whole chunks put them; with nothing decoding, or decode_chunk 0, the chunks are whole
IM = 5  # <|im_start|> of the fake prompts: the last message starts at the second-to-last one


def piece_run(dchunk, talk):
    eng = FakeEngine(pool=4000)
    sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 2048, "4", im_start=IM, checkpoints=16, kv=eng, output_reserve=64,
                     decode_chunk=dchunk)
    th = serve(sc)
    talker = None
    if talk:
        talker = req(text(1000 + 400, 800, 60), "talker")  # decodes 400 rounds: throughout the read
        sc.submit(talker)
        while talker.state != "decode":
            time.sleep(0.001)
    doc = text(1000, 7000, 61)
    doc[3000] = doc[5500] = IM
    n0 = len(eng.log)
    reader = req(doc, "reader")
    sc.submit(reader)
    reader.done.wait(5)
    log = eng.log[n0:]
    i = reader.slot.i
    at = [j for j, e in enumerate(log) if e[0] == "P" and e[1] == i]
    steps = [(log[j][2], log[j][3]) for j in at]
    gaps = [sum(1 for e in log[a + 1:b] if e[0] == "R") for a, b in zip(at, at[1:])]
    ck = sorted(reader.slot.ck.values())
    busy = talker is not None and talker.state != "done"
    sc.drain(time.time() + 5)
    th.join(5)
    return steps, gaps, ck, reader.slot.hist == doc and reader.done.is_set(), busy


whole, _, ck0, ok0, _ = piece_run(0, True)
steps, gaps, ck1, ok1, busy = piece_run(512, True)
alone, _, ck2, ok2, _ = piece_run(512, False)
rows = [n for _, n in steps]
contig = all(p == q + m for (p, _), (q, m) in zip(steps[1:], steps))
check(ok0 and ok1 and ok2 and busy and [n for _, n in whole] == [2048, 2048, 2048, 856] and rows == [512] * 12 + [856]
      and contig and min(gaps) >= 1, f"decode_chunk 512 while a reply decodes: pieces {rows} (whole: "
      f"{[n for _, n in whole]}) · decode rounds between pieces {min(gaps)}…{max(gaps)}")
check([n for _, n in alone] == [2048, 2048, 2048, 856] and ck0 == ck1 == ck2 and 3000 in ck1 and 7000 - S.CKPT_TAIL in ck1
      and 6144 in ck1, f"nothing decoding: whole chunks {[n for _, n in alone]} · checkpoints the same with or without "
      f"pieces {ck1} (last message, end − {S.CKPT_TAIL}, last chunk end, the slot's own)")

# 8. every pool buffer holds a checkpoint: a new one is saved over the least recently used (a busy agent's) — the engine
# forgets it but keeps its chunks mapped (no unmap, no map again); its old holder's reset leaves it alone; the reuse is
# the one test 2 gets; the pool is never overdrawn and every chunk comes back at the end
eng = FakeEngine(pool=4000)
sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", checkpoints=2, kv=eng, output_reserve=64)
th = serve(sc)
agent = req(text(1000 + 400, 3000, 5), "agent")
sc.submit(agent)
while not agent.slot or agent.state != "decode":
    time.sleep(0.001)
held, maps, nd = sum(1 for c in agent.slot.ck if c >= 4), eng.maps, len(eng.drops)
doc = text(1000, 3000, 6)
q1 = req(doc, "doc+q1")
sc.submit(q1)
q1.done.wait(5)
drops, maps1 = eng.drops[nd:], eng.maps
q2 = req(doc[:2900] + text(1000, 100, 7)[1:] + [11], "doc+q2")
sc.submit(q2)
q2.done.wait(5)
busy = agent.state != "done"
sc.drain(time.time() + 5)
th.join(5)
check(busy and held == 2 and maps == 2 and maps1 == 2 and len(drops) == sc.ck_evicted == 2 and all(k for _, k in drops)
      and 3000 - S.CKPT_TAIL <= q2.cached <= 2900,
      f"at the cap: {sc.ck_evicted} saved over the busy agent's (drops {drops}, chunks mapped {maps} → {maps1} times) · "
      f"same text + another question reused {q2.cached}")
old = {c: o for c, o in sc.ck_owner.items()}
cid = sc._ck_alloc(sc.slots[agent.slot.i])  # the loop has stopped: the next save over the oldest, by hand
ok = cid is not None and cid in eng.mapped and old[cid] != agent.slot.i
eng.reset(old[cid])  # its old holder emptied before the save: the forgotten buffer stays mapped
ok &= cid in eng.mapped
eng.ckpt_save(agent.slot.i, cid)
ok &= eng.maps == maps1
for i in range(4):
    eng.reset(i)
check(ok and not eng.mapped and eng.kv_free() == eng.total, f"the old holder's reset leaves a forgotten buffer mapped "
                                                            f"for its save · after: free {eng.kv_free()} of {eng.total}")

# 9. P168 copy rounds: a reply that rewrites a passage of its prompt with an edit (the fake target writes a fixed reply;
# an MTP round keeps 0–2 drafts, a copy round its copied tokens while they are the reply's). Copy on and off give the
# same reply, to its end token and cut by max_tokens; copy rounds verify ≤ copy_rows rows, never a token past the
# reply's end or past max_tokens; the slot's history is the prompt and the reply.
import copy_draft  # noqa: E402


class ScriptEngine(FakeEngine):
    def __init__(self, reply, limit):
        super().__init__()
        self.reply, self.limit, self.n, self.k, self.copies = reply, limit, {}, 0, []

    def spec_first(self, s, *a):
        self.n[s] = 1
        return self.reply[0]

    def spec_round(self, slots):
        out = []
        for s in slots:
            self.k += 1
            m = 1 + self.k % 3
            out.append(self.reply[self.n[s]:self.n[s] + m])
            self.n[s] += m
        return out

    def spec_copy(self, s, c):
        n = self.n[s]
        assert len(c) + 1 <= 16 and EOS not in c and n + len(c) + 1 <= self.limit, (n, c)
        na = 0
        while na < len(c) and c[na] == self.reply[n + na]:
            na += 1
        self.copies.append(len(c) + 1)
        self.n[s] += na + 1
        return c[:na] + [self.reply[n + na]]


passage = text(1000, 200, 60)[1:]
prompt = text(1000, 300, 61) + passage + [EOS] + text(1000, 100, 62)[1:]
edit = passage[:80] + [4001, 4002, 4003] + passage[83:]
reply = [3001, 3002, 3003, 3004, 3005] + edit + [EOS] + text(1000, 40, 63)[1:]  # tokens after EOS: never emitted
res = {}
for on in (False, True):
    for limit in (len(reply), 150):
        eng = ScriptEngine(reply, limit)
        sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", copy=on)
        th = serve(sc)
        got = []
        r = req(prompt, "rewrite")
        r.max_tokens, r.temp = limit, 0.0
        r.push = lambda t, f, r=r, got=got: (got.extend(t), f and r.done.set())
        sc.submit(r)
        r.done.wait(5)
        sc.drain(time.time() + 5)
        th.join(5)
        n_hist = len(prompt) + r.n_out - 1
        res[on, limit] = (got, r.slot.hist[:n_hist] == prompt + (got + [EOS])[:r.n_out - 1], eng.copies, r.cpn)
want_full, want_cut = reply[:reply.index(EOS)], reply[:150]
same = (res[False, len(reply)][0] == res[True, len(reply)][0] == want_full and
        res[False, 150][0] == res[True, 150][0] == want_cut)
cps = res[True, len(reply)][2] + res[True, 150][2]
n = res[True, len(reply)][3]
check(same and all(x[1] for x in res.values()) and cps and max(cps) <= 16 and not res[False, len(reply)][2],
      f"copy rounds: same reply as without ({len(want_full)} tokens, and cut at max_tokens 150) · {n[0]} copy rounds, "
      f"{n[1]} whole, {n[3]} tokens of {n[2]} rows (≤ 16 a round) · histories = prompt + reply")

# the copy index after a replaced history (a checkpoint loaded, a reset, another slot's prefix): the same as one built
# over the new history from scratch
import random  # noqa: E402
g, ok = random.Random(5), True
for case in range(6):
    old = [g.randrange(50) for _ in range(3000)]
    cut = g.choice([0, 2, 900, 2000, 2998, 3000])
    new = old[:cut] + [g.randrange(50) for _ in range(g.randrange(0, 1500))]
    x = copy_draft.Index()
    x.sync(old, 1 << 20)
    x.sync(list(new), 1 << 20)
    y = copy_draft.Index()
    y.sync(new, 1 << 20)
    ok &= x.n == y.n == len(new) and x.tab == y.tab and x.prev == y.prev
check(ok, "copy index: a replaced history (taken back to the shared prefix, or started over) = built from scratch")

# 4. vision tower items in slices between engine calls: every block once and in order, replies keep flowing meanwhile,
# a prompt being read takes turns with it
sys.path.insert(0, HERE)
import types  # noqa: E402
from media import TowerJobs  # noqa: E402


class TowerEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.calls = []

    def tower_begin(self, jid, grids, shape):
        self.calls.append(("begin", jid))

    def tower_blocks(self, k0, k1):
        self.calls.append(("blocks", k0, k1))
        time.sleep(0.004 * (k1 - k0))  # 4 ms a block

    def tower_end(self, jid):
        self.calls.append(("end", jid))
        jobs.finish(jid, "emb")

    def spec_round(self, slots):
        self.calls.append(("round",))
        return super().spec_round(slots)

    def step(self, ids, pos, slots, cu, *a):
        self.calls.append(("chunk",))
        return super().step(ids, pos, slots, cu, *a)


eng = TowerEngine()
jobs = TowerJobs(27)
S.TOWER_SLICE_S, S.TOWER_S_PER_ROW = 0.02, 4e-5  # small slices for the test: 5 blocks (20 ms) at a time
sc = S.Scheduler(eng, {EOS}, 4, 1 << 20, 1024, "4", tower_jobs=jobs)
th = serve(sc)
talker = req(text(1000 + 300, 800, 50), "talker")  # decodes 300 rounds
sc.submit(talker)
while talker.state != "decode":
    time.sleep(0.001)
m = types.SimpleNamespace(grid=(1, 10, 10), pixels=types.SimpleNamespace(shape=(100, 1536)))
out = []
t = threading.Thread(target=lambda: out.append(jobs.run(m)))
t.start()
t.join(10)
blocks = [c for c in eng.calls if c[0] == "blocks"]
covered = [k for _, k0, k1 in blocks for k in range(k0, k1)]
i0 = next(i for i, c in enumerate(eng.calls) if c[0] == "begin")
i1 = next(i for i, c in enumerate(eng.calls) if c[0] == "end")
rounds_between = sum(1 for c in eng.calls[i0:i1] if c[0] == "round")
check(out == ["emb"] and covered == list(range(27)) and len(blocks) > 1 and rounds_between >= len(blocks) - 1,
      f"tower item: {len(blocks)} slices {[(k0, k1) for _, k0, k1 in blocks]} · every block once, in order · "
      f"{rounds_between} decode rounds in between")
eng.calls.clear()
reader = req(text(1000, 6 * 1024, 51), "reader")  # 6 prefill chunks
sc.submit(reader)
while reader.state == "wait":
    time.sleep(0.001)
t = threading.Thread(target=lambda: out.append(jobs.run(m)))
t.start()
t.join(10)
reader.done.wait(10)
order = "".join("T" if c[0] == "blocks" else "P" for c in eng.calls if c[0] in ("blocks", "chunk"))
check(len(out) == 2 and out[1] == "emb" and reader.done.is_set() and "TP" in order and "PT" in order,
      f"with a prompt being read: item done, prompt done, turns {order}")
sc.drain(time.time() + 5)
th.join(5)

print("PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
