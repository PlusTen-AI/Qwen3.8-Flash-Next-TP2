"""media.py — images and videos of chat requests (the common frame's media hooks, docs/iface.md §2) and the vision
tower's place in the engine's call order.

Request side (rank 0, a media worker thread of the HTTP front: chat_model.Chat.encode_chat): items() fetches each
(kind, url) (data: URLs; http(s):// only with vision.fetch_urls), keeps the request's limits and decodes and
preprocesses what the embeddings cache does not have (vision.py — the reference's pixels; at most
vision.max_concurrent requests at once); each such item becomes a tower job, queued (one job per file: a second
request with the same file shares it). prompt() expands the template's placeholders and builds the mRoPE positions
(vision.expand) → the prompt ids with their Plan (.media): positions, media rows, items, and the spans the scheduler
compares for prefix reuse (one per image / video temporal group, by the file's sha256: the placeholder ids are the
same for any picture).
Scheduler side (rank 0's scheduler thread, every engine call through the command link so rank 1 replays it):
  place(eng, slot, plan)  a request took the slot: its RoPE positions and media rows (set_mrope, set_media), or back to
                          plain positions for a prompt without media on a slot that had some
  idle(eng, budget_s)     once a loop pass: the head tower job runs for about budget_s (its blocks in slices, so the
                          replies keep flowing while a picture is encoded — tower_begin / tower_blocks / tower_end on
                          both ranks, Calls), and a prompt read past its last media row gives its embeddings back
                          (set_media(slot, []): the binding drops them after the engine stream's work)
  feed(eng, plan, c0, c1, slot)  before the first prompt chunk with media rows: the plan's jobs finished (the queue's
                          order: the jobs before them first), the embeddings concatenated in row order and given to
                          the engine (media_src, rank 0 only)
  release(item)           (the frame's call after a chunk, for an item whose rows all lie before its end) the item's
                          embeddings let go once its plan was fed: feed gives the engine every item's rows at the plan's
                          first chunk with media rows, which can come after an earlier item's rows were passed (a prefix
                          reused past them), so an item not fed yet keeps them. Items never hold pixels (a job does,
                          until the tower's end); key (digest) and m (grid) stay
The tower is split over both ranks (vision_tower.TP, its own NCCL on cluster.nccl_port + 2) and runs only in the
engine's call order, so its collectives never overlap the engine's. Its peak working memory (and, on rank 0, the
embeddings cache's and one request's embeddings') is taken at start (Tower.profile, start()) before the KV pool.
Embeddings are kept by file (kind + sha256 of the bytes) up to vision.cache_mb, least recently used dropped first: a
picture sent again (every turn of a conversation resends it) skips decoding and the tower. Bad input → ValueError
(400)."""
import base64
import binascii
import bisect
import collections
import dataclasses
import hashlib
import os
import threading
import time
import urllib.request

import torch

import qlog
import vision

CFG = None    # S["vision"] when the tower runs here (rank 0, start()); None: images / videos are refused
TOWER = None  # rank 0's half of the vision tower
TOWER_S_PER_ROW = 4.3e-6  # first guess of one block's time per patch row (4096² picture: 65,536 rows, 0.28 s a block)

_lock = threading.Lock()  # the job queue and the cache (media worker threads and the scheduler thread)
_jobs = collections.OrderedDict()  # job id → Job, oldest first (rank 0)
_pending = {}                      # (kind, sha256) → its queued Job
_cache, _cache_bytes = collections.OrderedDict(), 0  # (kind, sha256) → (vision.Media without pixels, embeddings)
_sem = threading.BoundedSemaphore(1)  # requests decoded at once (vision.max_concurrent, start())
_ids = 0
_slots = {}    # slot → its placed plan's state (place / feed / idle)
_dirty = set()  # slots whose engine holds RoPE positions / media rows of a plan
stats = {"requests": 0, "items": 0, "tokens": 0, "tower_s": 0.0, "cache_hits": 0}


@dataclasses.dataclass
class Job:
    id: int
    key: tuple
    m: vision.Media        # with its pixels until the tower took them
    out: torch.Tensor = None
    k: int = -1            # next block (−1: not begun)
    n: int = 1             # blocks a slice
    t: float = 0.0         # tower seconds


@dataclasses.dataclass
class Item:
    kind: str
    m: vision.Media        # without pixels (what expand needs: kind, grid, timestamps)
    key: tuple
    emb: torch.Tensor = None  # [tokens, 2560] bf16 (cache hit, or the job's when done)
    job: Job = None
    fed: bool = False      # its plan's embeddings are with the engine, or all its plan's rows lay in a reused prefix

    @property
    def digest(self):
        return f"{self.key[0]}:{self.key[1]}"


@dataclasses.dataclass(frozen=True)
class Span:
    item: int   # index in Plan.items
    group: int  # temporal group (image: 0)
    row: int    # prompt row of its first media token
    n: int      # its media tokens


class Plan:
    """A prompt's media: items in order, spans (the scheduler's prefix comparison), mRoPE positions pos3 [n·3] + delta,
    rows = the media tokens' positions in embedding-row order."""

    def __init__(self, items, spans, pos3, delta, rows):
        self.items, self.spans, self.pos3, self.delta, self.rows = items, spans, pos3, delta, rows


class Prompt(list):
    """Prompt ids with their Plan (.media); `+` keeps it (a forced tool-call prefix)."""
    media = None

    def __add__(self, other):
        p = Prompt(list.__add__(self, other))
        p.media = self.media
        return p


# ---- the tower on both ranks (server/model.py wrap) -----------------------------------------------------------------
class Calls:
    """What each rank's engine calls go to (rank 0 through link.Mirror, rank 1 by link.replay): the engine's calls, and
    the vision tower's slices — so the tower's collectives (its own NCCL communicator) never overlap the engine's."""

    def __init__(self, eng, tower, head):
        self.eng, self.tower, self.head = eng, tower, head

    def __getattr__(self, name):
        return getattr(self.eng, name)

    def tower_begin(self, jid, grids, shape):
        px = None
        if self.head:
            with _lock:
                px = _jobs[jid].m.pixels
        self.tower.job_begin(grids, shape, px)

    def tower_blocks(self, k0, k1):
        self.tower.job_blocks(k0, k1)

    def tower_end(self, jid):
        out = self.tower.job_end()
        if self.head:
            _done(jid, out)


def start(eng, rank, S, model_dir):
    """Each rank's half of the vision tower (vision.enabled; after the engine's init, before the KV pool): connected to
    the other rank, its peak memory held (rank 0: with the embeddings' room) → the Calls the server drives."""
    global CFG, TOWER, _sem
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # the tower's memory: segments grow
    try:  # in place instead of piling up per input size (its peak is taken here, before the KV pool)
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    except (AttributeError, RuntimeError):
        pass
    import names
    from vision_tower import TP, Tower
    vs = S["vision"]
    head = os.environ.get(names.env("HEAD_IP"), "")
    peer = os.environ.get(names.env("PEER_IP"), "") or os.environ.get(names.env("PEER_IPS"), "").split(",")[0]
    t0 = time.time()
    tower = Tower(model_dir, "cuda", tp=TP.connect(rank, head, peer, None, S["cluster"]["nccl_port"] + 2))
    if rank:
        peak, _ = tower.profile()
        qlog.ok("vision", f"rank {rank} · tower half {tower.nbytes() / 2**30:.2f} GiB · peak {peak:.1f} GiB held · "
                          f"{time.time() - t0:.1f} s")
        return Calls(eng, tower, False)
    # held beside the tower's working memory: the embeddings cache and one request's embeddings (pieces + their cat)
    hold = float(vs["cache_mb"]) * 2**20 + 2 * int(vs["max_media_tokens"]) * tower.out_hidden * 2
    peak, ps = tower.profile(hold_bytes=hold)
    CFG, TOWER, _sem = dict(vs), tower, threading.BoundedSemaphore(max(1, int(vs["max_concurrent"])))
    qlog.ok("vision", f"tower over 2 ranks · {tower.nbytes() / 2**30:.2f} GiB here · peak {peak:.1f} GiB held (largest "
                      f"picture and video with the embeddings' room, {ps:.1f} s) · {time.time() - t0:.1f} s · up to "
                      f"{vs['max_items']} images / videos and {vs['max_media_tokens']:,} media tokens per request · "
                      f"{vs['max_concurrent']} decoded at a time · URLs {'on' if vs['fetch_urls'] else 'off (data: only)'}")
    return Calls(eng, tower, True)


# ---- request side (a media worker thread) ---------------------------------------------------------------------------
def fetch(url):
    cap = int(float(CFG["max_item_mb"]) * 2**20)
    if url.startswith("data:"):
        head, sep, data = url.partition(",")
        if not sep or ";base64" not in head:
            raise ValueError("a media data: URL must be base64 (data:<type>;base64,...)")
        if len(data) > cap * 4 // 3 + 4:
            raise ValueError(f"a media file is larger than {CFG['max_item_mb']} MB")
        try:
            raw = base64.b64decode(data, validate=False)
        except (binascii.Error, ValueError):
            raise ValueError("invalid base64 in a media data: URL") from None
    elif url.startswith(("http://", "https://")):
        if not CFG["fetch_urls"]:
            raise ValueError("this server does not fetch media URLs (vision.fetch_urls); send the file as a data: URL")
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = r.read(cap + 1)
        except OSError as e:
            raise ValueError(f"could not fetch {url[:100]}: {e}") from None
    else:
        raise ValueError("media URLs must be data: URLs" + ("" if not CFG["fetch_urls"] else " or http(s)://"))
    if len(raw) > cap:
        raise ValueError(f"a media file is larger than {CFG['max_item_mb']} MB")
    return raw


def items(parts):
    """[(kind, url)] → [Item]: from the embeddings cache, a queued job of the same file, or decoded and preprocessed
    now and queued for the tower (after the request's limits)."""
    if CFG is None:
        raise ValueError("this server does not read images or videos (vision.enabled is off)")
    if len(parts) > int(CFG["max_items"]):
        raise ValueError(f"{len(parts)} images / videos in one request; this server allows {int(CFG['max_items'])} "
                         "(vision.max_items)")
    out, new = [], []
    with _sem:
        for kind, url in parts:
            raw = fetch(url)
            key = (kind, hashlib.sha256(raw).hexdigest())
            with _lock:
                hit, job = _cache.get(key), _pending.get(key)
                if hit is not None:
                    _cache.move_to_end(key)
                    stats["cache_hits"] += 1
            if hit is not None:
                out.append(Item(kind, hit[0], key, emb=hit[1]))
            elif job is not None:
                out.append(Item(kind, dataclasses.replace(job.m, pixels=None), key, job=job))
            else:
                m = vision.load_image(raw) if kind == "image" else vision.load_video(raw)
                out.append(Item(kind, m, key))
                new.append(out[-1])
    n = sum(it.m.tokens for it in out)
    if n > int(CFG["max_media_tokens"]):
        raise ValueError(f"the images and videos of this request take {n:,} tokens; this server allows "
                         f"{int(CFG['max_media_tokens']):,} (vision.max_media_tokens)")
    for it in new:
        it.job = _queue(it.key, it.m)
        it.m = dataclasses.replace(it.m, pixels=None)
    stats["requests"] += 1
    stats["items"] += len(out)
    stats["tokens"] += n
    return out


def _queue(key, m):
    global _ids
    with _lock:
        j = _pending.get(key)
        if j is None:
            _ids += 1
            j = _jobs[_ids] = _pending[key] = Job(_ids, key, m)
        return j


def prompt(ids, its, tok):
    """The template's ids with each placeholder expanded (vision.expand) → Prompt with its Plan."""
    out, pos3, delta, rows = vision.expand(ids, [it.m for it in its], tok)
    if sum(it.m.tokens for it in its) != len(rows):
        raise ValueError(f"media rows {len(rows)} ≠ the items' tokens {sum(it.m.tokens for it in its)}")
    spans, j = [], 0
    for i, it in enumerate(its):
        g = it.m.group_tokens
        for k in range(it.m.grid[0] if it.kind == "video" else 1):
            spans.append(Span(i, k, rows[j], g))
            j += g
    p = Prompt(out)
    p.media = Plan(its, spans, pos3, delta, rows)
    return p


def _keep(key, m, e):
    global _cache_bytes
    cap = int(float(CFG["cache_mb"]) * 2**20)
    nb = e.numel() * e.element_size()
    if nb > cap or key in _cache:
        return
    _cache[key] = (m, e)
    _cache_bytes += nb
    while _cache_bytes > cap:
        _, (_, old) = _cache.popitem(last=False)
        _cache_bytes -= old.numel() * old.element_size()


def _done(jid, out):
    """(Calls.tower_end, rank 0) the job's embeddings: to its items (job.out) and the cache; its pixels let go"""
    with _lock:
        j = _jobs.pop(jid)
        _pending.pop(j.key, None)
        j.out = out
        light = dataclasses.replace(j.m, pixels=None)
        j.m = light
        _keep(j.key, light, out)
    stats["tower_s"] += j.t


# ---- scheduler side (rank 0's scheduler thread) ---------------------------------------------------------------------
@dataclasses.dataclass
class _Slot:
    plan: Plan
    fed: bool = False      # the embeddings given to the engine (media_src)
    emb: torch.Tensor = None


def place(eng, slot, plan):
    """A request took the slot: its prompt's RoPE positions and media rows — or, without media, plain positions again
    when the slot had some (both ranks)."""
    _slots.pop(slot, None)
    if plan is None:
        if slot in _dirty:
            eng.set_mrope(slot, [], 0)
            eng.set_media(slot, [])
            _dirty.discard(slot)
        return
    eng.set_mrope(slot, plan.pos3, plan.delta)
    eng.set_media(slot, plan.rows)
    _dirty.add(slot)
    _slots[slot] = _Slot(plan)


def _slice(eng, want):
    """the head job: its input first, then blocks for about `want` seconds, the merger after the last block"""
    with _lock:
        j = next(iter(_jobs.values()))
    depth = TOWER.depth
    t0 = time.perf_counter()
    if j.k < 0:
        eng.tower_begin(j.id, [tuple(j.m.grid)], tuple(j.m.pixels.shape))
        j.k, j.n = 0, max(1, min(depth, int(want / (j.m.pixels.shape[0] * TOWER_S_PER_ROW))))
        j.t += time.perf_counter() - t0
        t0 = time.perf_counter()
    if j.k < depth:
        k1 = min(depth, j.k + j.n)
        eng.tower_blocks(j.k, k1)
        dt = max(time.perf_counter() - t0, 1e-3)
        j.t += dt
        j.n = max(1, min(depth, round((k1 - j.k) * want / dt)))
        j.k = k1
    if j.k >= depth:
        t0 = time.perf_counter()
        eng.tower_end(j.id)
        j.t += time.perf_counter() - t0


def idle(eng, budget_s):
    """The scheduler loop's gap: embeddings of prompts read past their last media row given back; the head job for
    about budget_s → whether jobs remain."""
    direct = getattr(eng, "eng", eng)  # (rank 0's own: a read)
    for s, st in list(_slots.items()):
        if st.fed and st.emb is not None and direct.history(s) > st.plan.rows[-1]:
            eng.set_media(s, [])  # (both ranks: the rows' state; the binding drops the embeddings after the stream)
            st.emb = None
    if not _jobs:
        return False
    _slice(eng, budget_s)
    return bool(_jobs)


def feed(eng, plan, c0, c1, slot=None):
    """Before the prompt chunk [c0, c1) of the slot: at the first chunk with media rows, the plan's embeddings (its
    jobs finished first — and the ones queued before them) to the engine (rank 0: media_src)."""
    st = _slots.get(slot)
    if st is None or st.plan is not plan or st.fed:
        return
    i = bisect.bisect_left(plan.rows, c0)
    if i >= len(plan.rows):  # every media row in the reused prefix: nothing to give, the items' embeddings not needed
        for it in plan.items:
            it.fed = True
        return
    if plan.rows[i] >= c1:
        return
    for it in plan.items:
        if it.emb is None:
            while it.job.out is None:
                _slice(eng, 1e9)
            it.emb = it.job.out
    emb = torch.cat([it.emb for it in plan.items]) if len(plan.items) > 1 else plan.items[0].emb.contiguous()
    torch.cuda.current_stream().synchronize()  # done before the engine's stream reads it
    getattr(eng, "eng", eng).media_src(slot, emb)
    st.fed, st.emb = True, emb
    for it in plan.items:
        it.fed = True


def release(item):
    """The frame's media.release (scheduler._media_fed: after a chunk, an item whose prompt rows all lie before its end):
    its embeddings (and its job, which holds them too) let go once its plan was fed — the slot keeps the concatenation
    until idle gives it back. An item not fed yet keeps them: feed still reads every item of the plan (the frame's own
    rule would drop item.emb here, and a cached item has no job to take it from again)."""
    if item.fed:
        item.emb = item.job = None
