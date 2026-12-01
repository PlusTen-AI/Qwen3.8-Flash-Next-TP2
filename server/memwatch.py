"""Memory watch (rank 0): both nodes' MemAvailable every MEM_POLL_S seconds — rank 0 reads its own in a thread of its
own, rank 1 sends its over the command link (link.report → link.watch → peer()). Below server.memory_floor_gib on
either node no new request is placed (one [mem] warn line; /health "low memory"); running requests go on; placing
resumes when both are above it again (the scheduler is woken then). The pool keeps another process from taking the
memory it was sized for only as long as nothing else grows: this stops new requests before the node runs out.
MemAvailable, not MemFree: the KV pool is sized by it (engine kv_pool_init, server.memory_free_gib) — the driver takes
page cache back for CUDA memory on GB10, so with the pool mapped MemFree may sit near zero while nothing is short.

Also the KV pool numbers for /health and /metrics: a snapshot the scheduler thread takes every loop iteration (snap) —
the HTTP thread never calls the engine. The scheduler reads only `low` (Scheduler.mem; None: no watch)."""
import math
import threading
import time

import qlog

MEM_POLL_S = 5.0  # seconds between two readings (rank 1 sends its own at the same period)


def mem_available_gib():
    """This node's MemAvailable (GiB); NaN if /proc/meminfo has none."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return math.nan


class MemWatch:
    def __init__(self, floor_gib, poll_s=MEM_POLL_S, read=mem_available_gib):
        self.floor, self.poll_s, self.read = float(floor_gib), poll_s, read
        self.gib = [math.nan, math.nan]  # MemAvailable rank 0, rank 1 (GiB; NaN until the first reading)
        self.low = False
        self.wake = None  # wakes the scheduler loop (attach)
        self.pool = None  # (chunks, used, promised) — the scheduler thread's snapshot; None: no shared pool

    def attach(self, sched):
        """The scheduler gates placing on `low` and takes the pool snapshots; recovery wakes its loop."""
        sched.mem = self
        self.wake = lambda: sched.inbox.put(None)

    def peer(self, gib):
        """rank 1's reading (the link watcher thread)"""
        self.gib[1] = float(gib)

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="memwatch").start()

    def _run(self):
        while True:
            self.check()
            time.sleep(self.poll_s)

    def check(self):
        """read rank 0, judge both against the floor (a node not read yet does not count)"""
        try:
            self.gib[0] = float(self.read())
        except (OSError, ValueError):
            pass
        f = [x for x in self.gib if not math.isnan(x)]
        low = self.floor > 0 and bool(f) and min(f) < self.floor
        if low != self.low:
            g = " · ".join(f"rank{i} " + ("?" if math.isnan(x) else f"{x:.1f}") for i, x in enumerate(self.gib))
            if low:
                qlog.warn("mem", f"MemAvailable {g} GiB — below the floor {self.floor:g} GiB "
                                 "(server.memory_floor_gib): new requests wait", key=("mem low", time.time()))
            else:
                qlog.ok("mem", f"MemAvailable {g} GiB — above the floor again: requests are placed")
        was, self.low = self.low, low
        if (low or was) and self.wake is not None:  # recovery: place the waiting; while low: drop cancelled ones
            self.wake()

    # ---- scheduler thread ----------------------------------------------------------------------------------------
    def snap(self, sched):
        kv = sched.kv
        if kv is not None:
            t = kv.kv_total()
            self.pool = (t, t - kv.kv_free(), sched._kv_promised())

    # ---- HTTP thread (snapshots only) ----------------------------------------------------------------------------
    def health(self):
        out = {"memory": {"available_gib": [None if math.isnan(x) else round(x, 2) for x in self.gib],
                          "floor_gib": self.floor, "admitting": not self.low}}
        if self.pool is not None:
            t, u, p = self.pool
            out["kv_pool"] = {"chunks": t, "used": u, "promised": p}
        return out

    def metrics(self):
        txt = ""
        if self.pool is not None:
            t, u, p = self.pool
            txt += ("# TYPE q38_kv_pool_chunks gauge\nq38_kv_pool_chunks {}\n"
                    "# TYPE q38_kv_pool_chunks_used gauge\nq38_kv_pool_chunks_used {}\n"
                    "# TYPE q38_kv_pool_chunks_promised gauge\nq38_kv_pool_chunks_promised {}\n").format(t, u, p)
        for i, g in enumerate(self.gib):
            if not math.isnan(g):
                txt += f'q38_mem_available_gib{{rank="{i}"}} {g:.3f}\n'
        return txt + f"q38_mem_low {int(self.low)}\n"
