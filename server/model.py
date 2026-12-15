"""The model's part of the server process (server/main.py, server/control.py, checks/ and engine/tests read it; the
rest of server/ is model-independent — docs/iface.md §2). Import has no side effects, stdlib only."""
import hashlib
import json
import os
import sys
import time
import types

NAME = "Qwen3.8-Flash-Next"  # the banner's engine name

# the model's positions: 262,144 (config.json text_config) × the YaRN factor (serve.model.toml [model] yarn_factor, at
# most 4) — server.context is checked against 262,144 × the factor set (init_extra)
MAX_CONTEXT = 1048576
YARN_BASE = 262144

# ranks the engine builds for (its model code splits heads / vocabulary in halves)
WORLDS = (2,)

# the checkpoint's MTP layer, chained: decode.drafts drafts a round at most (0.1.7's server.draft_depth), 1 … 15 (the GDN
# layers' 16 verify rows of a sequence). P684 spec_adapt (engine/src/model/mtp.cc): a round of ≤ 2 sequences drafts
# each sequence's chain until the product of its drafts' own probabilities falls below the rule's threshold (0.40 a
# draft; greedy ones too, P809 — one rule for every temperature), up to decode.drafts (13); rounds of ≥ 3 sequences and
# a request's first drafts SPEC_FIXED (4). The binding verifies min(drafts, cap − 1) of them (a sampled sequence's drawn
# drafts all, the cap cutting what it emits) and leaves as many new ones.
DRAFTS = 13
# P684's rule (core/spec.h SpecRule), handed to draft_init as th / fixed / solo (docs/iface.md §2 draft_args) — the
# engine's own defaults (model/mtp.cc kRuleFixed / kRuleSolo / kRuleTh) are the same numbers, so passing them changes
# nothing; a [decode] spec_fixed / spec_solo / spec_th setting overrides them, Q38_SPEC_TH wins over th
SPEC_FIXED = 4     # drafts in rounds of more than SPEC_SOLO sequences and a request's first drafts
SPEC_SOLO = 2      # the stopping rule runs in rounds of at most this many sequences
SPEC_TH = 0.40     # the threshold for every draft t2 … t16 (core/spec.h kSpecRuleMax 16)
# P684 by round size (model/mtp.cc chain, Engine::th_seqs): [decode] spec_th_seqs = the threshold for every draft in a
# round of 1, 2, … sequences (the last for larger rounds); empty (the default) = SPEC_TH in rounds of ≤ SPEC_SOLO, fixed
# in larger ones, as before. With spec_solo ≥ the slots every round size drafts by its own threshold: SPEC_TH_SEQS_RULE
# (the drafter rule's form, 12-13 width table of results/runs/2026-12-13-qwen-compare/qmd/run1.log, θ_B = λ_B · ΔT_B,
# th_B = θ_B / r, r 0.75 — λ_B the round's tokens a ms of all its sequences, ΔT_B one more verify row at B + half a
# chain step (a sequence lengthens the chain only when it is the longest): B 1–2 0.40 as measured (P684), B 4: λ 0.20
# (code / prose 207 / 200 tok/s), row 1.1 ms (B 4 × 4 → 5 rows 47.1 → 52.7 ms), step 1.6 ms (6.5 ms for 4) → 0.38 /
# 0.75 = 0.51; B 8 (estimate, not measured: λ ~0.27, row ~0.85 ms, step ~2 ms) → 0.68; B 3, 5–7 between). Not the
# default: chosen against today's values by c 4 / c 8 rounds on the GPU (conc_prof variants solo= / ths=)
SPEC_TH_SEQS_RULE = (0.40, 0.40, 0.46, 0.51, 0.55, 0.60, 0.64, 0.68)
DRAFTS_RANGE = (1, 15)
DRAFTER = "mtp"
VERIFY_ROWS = 16   # rows of one sequence in a verify step at most (kGdnRecRows): decode.copy_rows ≤ 16
# the round's verify count follows the server's caps (the binding's rule: min(depth, cap − 1)); no confidence head
PROB_DRAFTS = False
INIT_CALLS = ()    # (the MTP head is made at init: cfg.draft)


def _rule(dc):
    """P684's rule from serve.model.toml [decode] (spec_th: one threshold for every draft, t2 … t16; spec_fixed;
    spec_solo; spec_th_seqs: by round size), the constants above when not set → (th list, fixed, solo, th_seqs)"""
    th = float(dc.get("spec_th", SPEC_TH))
    ts = [float(x) for x in dc.get("spec_th_seqs", [])]
    if any(not 0.0 <= x <= 1.0 for x in ts):
        raise ValueError(f"decode.spec_th_seqs: thresholds 0 … 1, got {ts}")
    return [th] * 15, int(dc.get("spec_fixed", SPEC_FIXED)), int(dc.get("spec_solo", SPEC_SOLO)), ts


def draft_args(S):
    """draft_init's args (docs/iface.md §2; engine/tests/bind/engine.cpp): the drafts a round at most (depth =
    decode.drafts) and P684's rule — th = [t2, t3, …], fixed, solo (_rule above; Q38_SPEC_TH wins over th). S None
    (tests): the binding's defaults (init's cfg.draft, model/mtp.cc's rule)."""
    if S is None:
        return {}
    dc = S["decode"]
    th, fixed, solo, ts = _rule(dc)
    return {"depth": int(dc.get("drafts", DRAFTS)), "th": th, "fixed": fixed, "solo": solo, "th_seqs": ts}


def verify_note(S):
    """the start line's words for how a round's drafts are verified (main.py)"""
    dc, pt = S["decode"], S.get("patches", {})
    nd = int(dc.get("drafts", DRAFTS))
    if not pt.get("spec_adapt", True):
        return "every one verified"
    _, fixed, solo, ts = _rule(dc)
    by = f" (by round size: {' / '.join(f'{x:g}' for x in ts)})" if ts else ""
    more = f", more sequences {min(nd, fixed)}" if solo < S["server"]["slots"] else ""
    return f"rounds of ≤ {solo} sequences by the stopping rule up to {nd}{by} (P684){more}"


def init_extra(S):
    """init's cfg.extra: YaRN (serve.model.toml [model]), rank0_gib (kv_pool_init: what rank 0 keeps beyond
    memory_free_gib — 0, as 0.1.7: the vision tower's peak is already held when the pool is taken), the loop adapter
    (loop_adapter: its file in the container, "" = off; loop_passes — loop() below). S None (tests): the serving YaRN,
    the loop from the tests' environment. Refuses a context past 262,144 × the YaRN factor. Rank 0 of the server says
    the loop's line when it is on."""
    f, passes, note = loop(S)
    lp = {"loop_adapter": f, "loop_passes": passes}
    if S is None:
        return {"yarn_factor": 4.0, "yarn_ramp": YARN_BASE, "rank0_gib": 0.0, **lp}
    md, ctx = S["model"], S["server"]["context"]
    if ctx > YARN_BASE * max(1.0, float(md["yarn_factor"])):
        import qlog
        qlog.fail("serve", f"server.context {ctx:,} is past 262,144 × model.yarn_factor {md['yarn_factor']} — raise "
                           "the factor (4 for 1,048,576) or lower the context")
    if note and getattr(getattr(sys.modules.get("__main__"), "a", None), "rank", None) == 0:
        import qlog
        g, tb, sb = loop_memory(S)
        qlog.ok("loop", f"on · {note} · each node +{g:.1f} GiB, +{tb:,} B a token, +{sb / 2**20:.0f} MiB a slot")
    return {"yarn_factor": float(md["yarn_factor"]), "yarn_ramp": int(md["yarn_ramp"]), "rank0_gib": 0.0, **lp}


# ---- the loop adapter (serve.model.toml [loop]; docs/loop.md) -------------------------------------------------------
# A community fine-tune of this checkpoint: the middle layers 16 … 31 run `passes` times (LoRA and per-pass deltas, a
# gated workspace between the passes), LoRA on 32 … 39. Off (loop.adapter ""): the official model, bit for bit — the
# engine never reads the file. On: every request goes through it (no second model ID, no per-request switch).
# Where the files are: in the checkpoint folder (e.g. <paths.weights>/loop/), so they follow cluster.weights_on as the
# checkpoint's own files do — "both": each rank checks and reads its own copy; "head" / "worker": only that node has
# them, its rank checks them here and its engine reads them, the other rank's engine takes the bytes at init
# (engine/src/model/loop.cc adapter_file) and that rank checks nothing (the launcher's Q38_WEIGHTS_FROM: no checkpoint
# here). loop.adapter relative to the checkpoint folder ("loop/ckpt_final.safetensors" → /models/<checkpoint>/loop/… in
# the container) or a full path inside it; a path under /work (the container's paths.work) for development and the
# tests. Its .json (loop_config, sha256) beside it. ./start.sh download fetches both there when loop.adapter is set
# (download_extra below; nothing when it is off). (server/control.py's EXTRA_FILES hook is for a file that is normally
# there — a missing one turns a patch off, warned at every start — not for an option that is off by default.)
LOOP_PASSES = (1, 8)  # loop.passes: 1 … the adapter's max_passes (its .json; 2 = what it was tuned for)
# the release this engine follows (repo, commit, file, bytes, sha256): the start line names it when the file is this one
LOOP_RELEASE = ("sliderforthewin/Looped-Qwen3.8-Flash-Next", "a54edcdd16e8336bb41bb128c9a1451f8b56bc1b",
                "ckpt_final.safetensors", 280990760, "43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81")
# its .json at that commit (file, sha256; it names the .safetensors' sha256 above) — ./start.sh download (download_extra)
LOOP_JSON = ("ckpt_final.json", "b456965c35dcf15d9330eb2aafbd81dbe297bd7e0803e3c0b5e1231e9c89282e")
# the adapter's .json loop_config this engine runs (the release's v3 schema)
LOOP_SCHEMA = {"mode": "gated_workspace", "core_start": 16, "core_end": 32, "hidden_size": 2560, "hc_count": 4}
WORK_MOUNT = "/work"  # paths.work in every container (server/control.py run, tools/agent.sh, tools/tp2.sh)
_loop_seen = {}       # (adapter, passes, its container path, here) → loop()'s answer: the file is hashed once a process


def _running_settings():
    """The running server's settings (server/main.py's S, loaded before its start check reads the memory hooks), None
    elsewhere (the tests, the tools, the launcher)."""
    S = getattr(sys.modules.get("__main__"), "S", None)
    return S if isinstance(S, dict) and "loop" in S else None


def _ckpt_dir(S):
    """The checkpoint folder in the container: server/main.py's --model (the tests' too), else /models/<the name of
    paths.weights> (server/control.py's mount); "" when unknown."""
    m = getattr(getattr(sys.modules.get("__main__"), "a", None), "model", None)
    if m:
        return os.path.normpath(m)
    return f"/models/{os.path.basename(S['paths']['weights'].rstrip('/'))}" if S else ""


def _loop_fail(msg):
    import qlog
    r = getattr(getattr(sys.modules.get("__main__"), "a", None), "rank", None)
    qlog.fail("loop", (f"rank {r}: " if r is not None else "") + msg)


def _loop_place(raw, cd, hw, what):
    """loop.adapter (raw, set) → (its path relative to the checkpoint folder, "" for a development path under /work; its
    path in the container). cd: the checkpoint folder in the container, hw: paths.weights on the host ("" unknown)."""
    if raw.startswith("~"):
        _loop_fail(f"{what}adapter {raw}: ~ is not the host's home in the containers — write it relative to the "
                   "checkpoint folder (e.g. loop/ckpt_final.safetensors) or in full")
    n = os.path.normpath(raw)

    def inside(d):
        return bool(d) and (n == d or n.startswith(d + os.sep))
    if os.path.isabs(n) and inside(cd):  # (as the container sees it)
        return os.path.relpath(n, cd), n
    if os.path.isabs(n) and inside(WORK_MOUNT):  # (development, the tests)
        return "", n
    if os.path.isabs(n) and inside(hw):  # a full host path inside paths.weights
        return os.path.relpath(n, hw), os.path.join(cd, os.path.relpath(n, hw))
    if os.path.isabs(n) or n == ".." or n.startswith(".." + os.sep) or not cd:
        _loop_fail(f"{what}adapter {raw} is not inside the checkpoint folder ({hw or cd or '?'}): the containers see "
                   "that folder and nothing else beside it — put the adapter's files there (e.g. its loop/) and write "
                   "the path relative to it")
    return n, os.path.join(cd, n)


def download_extra(S):
    """./start.sh download (server/control.py): the loop adapter's release (LOOP_RELEASE, its .safetensors and .json)
    at loop.adapter in the checkpoint folder, the .json beside it — [] when the loop is off (or a development path
    under /work). → [(repo, revision, file, dest relative to the checkpoint folder, sha256)]"""
    raw = S["loop"]["adapter"].strip()
    if not raw:
        return []
    hw = os.path.normpath(S["paths"]["weights"])
    rel, _ = _loop_place(raw, f"/models/{os.path.basename(hw)}", hw, "loop.")
    if not rel:
        return []
    repo, rev, name, _, oid = LOOP_RELEASE
    return [(repo, rev, name, rel, oid), (repo, rev, LOOP_JSON[0], os.path.splitext(rel)[0] + ".json", LOOP_JSON[1])]


def loop(S=None):
    """The loop adapter as the engine takes it: (its .safetensors as the container sees it, "" = off; passes; the start
    line's words, "" when off). S: the settings (loop.adapter, loop.passes); None: the tests' environment —
    Q38_LOOP_ADAPTER (relative to the checkpoint folder, or a path in the container), Q38_LOOP_PASSES. Refuses passes
    outside 1 … 8, a path outside the checkpoint folder (and /work); on a node with the checkpoint's files also passes
    past the adapter's max_passes, a missing file or .json, another loop_config, and a file whose sha256 is not the one
    its .json names (a broken copy). A node without them (cluster.weights_on, Q38_WEIGHTS_FROM) checks no file: its
    engine takes the bytes from the other rank."""
    if S is None:
        raw, p, what = os.environ.get("Q38_LOOP_ADAPTER", ""), os.environ.get("Q38_LOOP_PASSES", "2"), "Q38_LOOP_"
    else:
        raw, p, what = S["loop"]["adapter"], S["loop"]["passes"], "loop."
    try:
        passes = int(p)
    except ValueError:
        _loop_fail(f"{what}passes {p!r} is not a number")
    if not LOOP_PASSES[0] <= passes <= LOOP_PASSES[1]:
        _loop_fail(f"{what}passes must be {LOOP_PASSES[0]} … {LOOP_PASSES[1]}, got {passes}")
    raw = raw.strip()
    if not raw:
        return "", passes, ""
    _, f = _loop_place(raw, _ckpt_dir(S), os.path.normpath(S["paths"]["weights"]) if S else "", what)
    here = not os.environ.get("Q38_WEIGHTS_FROM")  # this node has the checkpoint's files (cluster.weights_on)
    key = (raw, passes, f, here)
    if key in _loop_seen:
        return _loop_seen[key]
    if not here:
        note = (f"{raw}{'' if raw == f else ' (' + f + ')'} · on the node with the checkpoint (cluster.weights_on), "
                f"checked and read there · layers {LOOP_SCHEMA['core_start']} … {LOOP_SCHEMA['core_end'] - 1} × "
                f"{passes} pass{'es' if passes > 1 else ''}")
        _loop_seen[key] = (f, passes, note)
        return _loop_seen[key]
    js = os.path.splitext(f)[0] + ".json"
    for x in (f, js):
        if not os.path.isfile(x):
            _loop_fail(f"{what}adapter {raw}: {x} not found on this node (the container's view of the checkpoint "
                       "folder; the .safetensors and its .json where the checkpoint's weight files are — both nodes "
                       "with cluster.weights_on both)")
    try:
        with open(js) as fh:
            meta = json.load(fh)
        lc = meta["loop_config"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        _loop_fail(f"{js}: not the adapter's .json ({e})")
    off = {k: lc.get(k) for k, v in LOOP_SCHEMA.items() if lc.get(k) != v}
    if off:
        _loop_fail(f"{js}: loop_config {off} — this engine runs {LOOP_SCHEMA}")
    mx = int(lc.get("max_passes", LOOP_PASSES[1]))
    if passes > mx:
        _loop_fail(f"{what}passes {passes}: the adapter takes at most {mx} (its .json max_passes)")
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    h = h.hexdigest()
    if meta.get("sha256") and h != meta["sha256"]:
        _loop_fail(f"{f}: sha256 {h[:12]} is not the {str(meta['sha256'])[:12]} its .json names — a broken or partial "
                   "copy")
    rel_txt = (f"{LOOP_RELEASE[0]} @ {LOOP_RELEASE[1][:7]}" if h == LOOP_RELEASE[4] else
               f"not {LOOP_RELEASE[0]} @ {LOOP_RELEASE[1][:7]}, the release this engine was checked with")
    note = (f"{raw}{'' if raw == f else ' (' + f + ')'} · sha256 {h[:12]} ({rel_txt}) · layers "
            f"{lc['core_start']} … {lc['core_end'] - 1} × {passes} pass{'es' if passes > 1 else ''}")
    _loop_seen[key] = (f, passes, note)
    return _loop_seen[key]


def loop_memory(S=None):
    """What the loop adds on one rank: (GiB, bytes a token, bytes a slot) — zeros when off. S None: the running
    server's settings, else the tests' environment (loop())."""
    f, passes, _ = loop(S if S is not None else _running_settings())
    if not f:
        return 0.0, 0, 0
    return LOOP_GIB, (passes - 1) * LOOP_TOKEN_BYTES, (passes - 1) * LOOP_SLOT_BYTES


def wrap(eng, rank, S):
    """Each rank's engine with its half of the vision tower (vision.enabled; server/media.py start: the tower's slices
    run in the engine's call order on both ranks), else the engine itself."""
    if not S["vision"]["enabled"]:
        return eng
    import media
    a = getattr(sys.modules.get("__main__"), "a", None)  # (server/main.py's --model: the checkpoint in the container)
    model_dir = getattr(a, "model", None) or f"/models/{os.path.basename(S['paths']['weights'].rstrip('/'))}"
    return media.start(eng, rank, S, model_dir)


# memory per rank (the start check in main.py). The /proc/meminfo field the start check, the KV pool (the engine's
# kv_pool_init) and the memory watch (its mem_free) read: MemAvailable — the driver takes page cache back for CUDA
# memory on GB10, so with the pool mapped MemFree may sit near zero while nothing is short (0.1.7's rule)
MEM_FIELD = "MemAvailable"
# the rank's half of the weights (tensors/*.safetensors 95.2 GiB / 2) + 17 GiB of workspaces, runtime and the server at
# a 16,384-row chunk (0.1.7's check: measured ~16.6)
ENGINE_GIB = 95.2 / 2 + 17
CHUNK_GIB = 1.0    # + this much per 4096 chunk rows above 16,384 (estimate)
TOKEN_BYTES = 17472.0  # 13 attention caches × 1,344 B per token per rank (QSA K‖V + indexer keys, MTP head's)
SLOT_BYTES = 0     # (the GDN state is in ENGINE_GIB's 17, as 0.1.7 counted it)
MEM_GROUPS = []
NEED_MEM_GIB = 100  # MemAvailable (GiB) a node needs before a start (./start.sh check)
WEIGHT_GLOBS = ("tensors/*.safetensors",)  # the checkpoint's weight files
# the loop adapter on (loop.adapter set; loop_memory below), per rank: each pass past the first keeps caches of its own
# for the core layers 16 … 31 — their 4 QSA layers' rows a token (4 × 1,344 B) and their 12 GDN layers' state, conv
# history and verify records a slot (12 × (1.5 MiB + 30 KiB + 2 × 427,520 B) = 29,503,488 B, the engine's
# loop_slot_bytes); once: the adapter's tensors and the passes' workspaces — the engine's loop_gib, 0.43 GiB at a
# 2,048-row chunk (measured), ~1.03 at 16,384 (computed), scaled with the chunk above (docs/loop.md §memory)
LOOP_TOKEN_BYTES = 4 * 1344
LOOP_SLOT_BYTES = 12 * (24 * 128 * 128 * 4 + 5120 * 3 * 2 + 2 * 427520)
LOOP_GIB = 1.05    # at a 16,384-row chunk


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (+ the loop adapter's when it is on)."""
    return (ENGINE_GIB + max(0, chunk - 16384) * CHUNK_GIB / 4096
            + loop_memory()[0] * max(1.0, chunk / 16384))


class _Hooks(types.ModuleType):
    """server/main.py's start check (before init) and the tests read model.TOKEN_BYTES / SLOT_BYTES: the module's own
    values above (the plain model's) plus the loop's extra passes when it is on — the running server's settings, else
    the tests' environment (loop_memory). Properties of this module's class, so the names stay plain module values
    for everything else (docs/iface.md §2's hooks)."""
    TOKEN_BYTES = property(lambda m: TOKEN_BYTES + loop_memory()[1])
    SLOT_BYTES = property(lambda m: SLOT_BYTES + loop_memory()[2])


sys.modules[__name__].__class__ = _Hooks


# (server/control.py) download variants and the files they share: none (0.1.7's download: paths.weights_repo only)
VARIANTS = {}
SHARED = {}

# (checks/server_check.py) the media the model reads; the 448×224 test image's prompt rows (16-px patches, 2×2 merged:
# 14 × 28 / 4)
MEDIA = ("image", "video")
IMAGE_ROWS = 98
# the template's own ways to turn thinking off besides enable_thinking false / reasoning_effort none: the same effort
# in chat_template_kwargs
THINK_OFF = (("kwargs reasoning_effort none", {"chat_template_kwargs": {"reasoning_effort": "none"}}),)
# a next turn reads the first prompt's last row again (P146's checkpoint before it): the template re-renders the
# reply's think block from its reasoning text
REUSE_SHORT = 1

# tests (engine/tests): no reference prompts.json in this repo (pass --prompts), the drafter's stage names, thinking
PROMPTS_FALLBACK = ""
DRAFT_PREFIXES = ("mtp",)
CHAT_THINKING = True


def metrics(sched):
    """0.1.7's own /metrics names (server/app.py adds them; bench_lite and the site's bench tools read them): drafter rounds by
    (sequences, depth), the shared prefix checkpoints (free buffers, dropped / saved over for room, and each one's
    tokens and idle seconds by the slot that holds it; buffer = the engine's id, slots + k)."""
    out = []
    for (B, k), v in sorted(dict(sched.kstats).items()):
        for name, x in zip(("rounds", "tokens", "engine_ms", "wall_ms", "wall_rounds"), list(v)):
            out.append(f'q38_round_{name}_total{{b="{B}",k="{k}"}} {x}')
    out.append(f"q38_checkpoints_free {len(sched.ck_free)}")
    out.append(f"q38_checkpoints_evicted_total {sched.ck_evicted}")
    now, n = time.time(), len(sched.slots)
    for s in sched.slots:
        for k, (p, _) in sorted(list(s.ck.items())):
            out.append(f'q38_checkpoint_tokens{{slot="{s.i}",buffer="{n + k}"}} {p}')
            out.append(f'q38_checkpoint_idle_seconds{{slot="{s.i}",buffer="{n + k}"}} {now - sched.ck_t.get(k, now):.1f}')
    return "".join(x + "\n" for x in out)
