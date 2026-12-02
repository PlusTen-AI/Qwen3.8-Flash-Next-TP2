"""The model's part of the server process (server/main.py, server/control.py, checks/ and engine/tests read it; the
rest of server/ is model-independent — docs/iface.md §2). Import has no side effects, stdlib only."""
import os
import sys
import time

NAME = "Qwen3.8-Flash-Next"  # the banner's engine name

# the model's positions: 262,144 (config.json text_config) × the YaRN factor (serve.model.toml [model] yarn_factor, at
# most 4) — server.context is checked against 262,144 × the factor set (init_extra)
MAX_CONTEXT = 1048576
YARN_BASE = 262144

# ranks the engine builds for (its model code splits heads / vocabulary in halves)
WORLDS = (2,)

# the checkpoint's MTP layer, chained: decode.drafts drafts a round (0.1.7's server.draft_depth), 1 … 15 (the GDN layers'
# 16 verify rows of a sequence); the binding verifies min(drafts, cap − 1) of them and leaves as many new ones
DRAFTS = 4
DRAFTS_RANGE = (1, 15)
DRAFTER = "mtp"
VERIFY_ROWS = 16   # rows of one sequence in a verify step at most (kGdnRecRows): decode.copy_rows ≤ 16
# the round's verify count follows the server's caps (the binding's rule: min(depth, cap − 1)); no confidence head
PROB_DRAFTS = False
INIT_CALLS = ()    # (the MTP head is made at init: cfg.draft)


def draft_args(S):
    """draft_init's args: the drafts a round (decode.drafts). S None (tests): the binding's default (4)."""
    return {} if S is None else {"depth": int(S["decode"].get("drafts", DRAFTS))}


def init_extra(S):
    """init's cfg.extra: YaRN (serve.model.toml [model]), the shared prefix-checkpoint buffers made at init
    (server.checkpoints; the server's ckpt_init takes them all), rank0_gib (kv_pool_init: what rank 0 keeps beyond
    memory_free_gib — 0, as 0.1.7: the vision tower's peak is already held when the pool is taken). S None (tests):
    the serving YaRN, 8 checkpoint buffers. Refuses a context past 262,144 × the YaRN factor."""
    if S is None:
        return {"yarn_factor": 4.0, "yarn_ramp": YARN_BASE, "checkpoints": 8, "rank0_gib": 0.0}
    md, ctx = S["model"], S["server"]["context"]
    if ctx > YARN_BASE * max(1.0, float(md["yarn_factor"])):
        import qlog
        qlog.fail("serve", f"server.context {ctx:,} is past 262,144 × model.yarn_factor {md['yarn_factor']} — raise "
                           "the factor (4 for 1,048,576) or lower the context")
    return {"yarn_factor": float(md["yarn_factor"]), "yarn_ramp": int(md["yarn_ramp"]),
            "checkpoints": int(S["server"]["checkpoints"]), "rank0_gib": 0.0}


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


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + max(0, chunk - 16384) * CHUNK_GIB / 4096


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
