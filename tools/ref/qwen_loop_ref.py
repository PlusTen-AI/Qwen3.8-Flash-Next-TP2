#!/usr/bin/env python3
"""qwen_loop_ref.py — the loop adapter's own math as its reference code computes it: for the engine's gate
(engine/tests/gate_loop.py) and the loop kernels' unit tests. torch only — no engine, no reference code at run time.

Adapter: sliderforthewin/Looped-Qwen3.8-Flash-Next @ a54edcd (ckpt_final.safetensors + .json, alesha-pro's v3 schema).
Reference (CLAUDE.md §1: the adapter maker's code): jasontitus/loopedqwen-next @ 8288d80 —
  vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py:212-239 (the v3 config), 675-677 (pass indices), 972-1105 (the
  serving forward); vllm_looped_qwen4_exp/layers.py:114-130 (entry), 178-188 (mixer), 192-278 and 361-390 (LoRA fold,
  TP slices, the bf16 add). Cross-check: alesha-pro/Strata @ aebf1cf (feat/looped-qwen4exp)
  vllm_looped_qwen38/vllm_looped_qwen38/layers.py:152-234 and 634-668, modeling_looped_qwen4_exp.py:824-1003 — the same
  formulas (TP 1). tools/ref/qwen_loop_ref_check.py compares this file with both on synthetic inputs.

The forward with the adapter, T = passes (trunk() below; docs/loop.md):
  prelude L0…15 → anchor (the materialised 4-stream) · pass 0 = the stock L16…31 → s_0 · for p = 1…T−1:
  x = entry_p(anchor, s_{p−1}); for L = 16…31: x = mixer_{p,L}(x, s_{p−1}); x = L with pass-p LoRA and its own caches
  (materialised); s_p = x · coda L32…47 from s_{T−1} (LoRA on 32…39 without pass gates) → final HC mixer.
  T = 1: the stock model (no coda LoRA). LoopCD (omega) is 0 in this adapter: off.
Numerics: entry and mixer in fp32 from the bf16 streams, one bf16 rounding of the output. LoRA delta =
(x Aᵀ) B_effᵀ with B_eff = B · 2 · (1 + pass_delta[p−1] + rem_delta[T−1−p]) (2 = alpha 32 / rank 16; coda: gate 1).
The reference serves A and B_eff in bf16 (mid = bf16(x Aᵀ), y = bf16(y + mid B_effᵀ)): lora_delta(yard=True) is that
path — the gate's yardstick for the engine's delta.

The gate's taps (tap_spec(): the names and widths the engine binding's taps() returns) and check_taps(): per rank, every
adapter part recomputed from the engine's own inputs, so a mistake shows at its layer and part.
  x_in / x_out [K][n] (bf16 4×2560)  the stream layer instance k's attention HC module mixes from (after the pending
                                     combine; an extra pass's core layer: after its mixer) / its materialised output;
                                     K = 48 + 16 (T − 1) instances in execution order (instances())
  entry [T − 1][n]                   the workspace entry's output of pass p = 1 … T − 1
  lx_attn / lx_o / lx_mlp / lx_down  [J][n] the LoRA inputs on this rank (attention projections · out_proj / o_proj,
                                     this rank's half · router and shared gate / up · shared down, this rank's half);
                                     J = 16 (T − 1) + 8 LoRA'd instances (lora_instances())
  ld_<s> (fp32) / lb_<s> / ly_<s>    [J][n] site s on this rank (SITES; site_width()): the delta as computed, before the
                                     add · the output without the LoRA · with it. Row-parallel sites: this rank's share
                                     (x_r A_rᵀ) B_effᵀ added into its partial before the all-reduce (or the full delta
                                     after a reduce of the mids: check_taps takes either)"""
import json
import os

import torch

EPS = 1e-6           # every RMS in the adapter (rms_norm_eps; layers.py RMS_EPS)
H, HC = 2560, 4      # hidden, hyper-connection streams
X = H * HC           # a stream row: 10,240 values
NL = 48              # decoder layers
CORE = (16, 32)      # the looped layers [16, 32)
PLE_LAYER = 1        # the base model adds the per-layer embedding to X before this layer's mixer (model.cc ple.apply):
#                      its input is the previous output + PLE, not chained (the same in every T: across T checks it)
BF = torch.bfloat16

# LoRA sites: name → (adapter leaf, layer kind, TP rule, input tap, the full output's column blocks (TP slices each))
SITES = {
    "qkv": ("linear_attn.in_proj_qkv", "gdn", "col", "lx_attn", (2048, 2048, 6144)),
    "z": ("linear_attn.in_proj_z", "gdn", "col", "lx_attn", (6144,)),
    "b": ("linear_attn.in_proj_b", "gdn", "col", "lx_attn", (48,)),
    "a": ("linear_attn.in_proj_a", "gdn", "col", "lx_attn", (48,)),
    "out": ("linear_attn.out_proj", "gdn", "row", "lx_o", (H,)),
    "q": ("self_attn.q_proj", "qsa", "col", "lx_attn", (12288,)),
    "k": ("self_attn.k_proj", "qsa", "col", "lx_attn", (512,)),
    "v": ("self_attn.v_proj", "qsa", "col", "lx_attn", (512,)),
    "o": ("self_attn.o_proj", "qsa", "row", "lx_o", (H,)),
    "router": ("mlp.gate", "mlp", "rep", "lx_mlp", (512,)),
    "sh_gate": ("mlp.shared_expert.gate_proj", "mlp", "col", "lx_mlp", (640,)),
    "sh_up": ("mlp.shared_expert.up_proj", "mlp", "col", "lx_mlp", (640,)),
    "sh_down": ("mlp.shared_expert.down_proj", "mlp", "row", "lx_down", (H,)),
}
IN_WIDTH = {"lx_attn": H, "lx_o": 6144, "lx_mlp": H, "lx_down": 640}  # full input widths (row sites: halved by TP)


def is_qsa(L):
    return L % 4 == 3


def site_width(s, world=2):
    """this rank's output width of site s (col: its slice of every block; row and rep: the whole output)"""
    _, _, tp, _, blocks = SITES[s]
    return sum(blocks) // world if tp == "col" else sum(blocks)


def in_width(tap, world=2):
    return IN_WIDTH[tap] // world if tap in ("lx_o", "lx_down") else IN_WIDTH[tap]


# ---- the execution order -------------------------------------------------------------------------------------------
def instances(T):
    """layer instances in execution order: (layer, pass) — pass 0 for the prelude, pass 0 of the core and the coda"""
    out = [(L, 0) for L in range(CORE[1])]
    for p in range(1, T):
        out += [(L, p) for L in range(*CORE)]
    return out + [(L, 0) for L in range(CORE[1], NL)]


def kidx(T, L, p=0):
    """index of instance (L, p) in instances(T)"""
    if L >= CORE[1]:
        return CORE[1] + 16 * (T - 1) + (L - CORE[1])
    if p == 0:
        return L
    return CORE[1] + 16 * (p - 1) + (L - CORE[0])


def lora_instances(T, coda=8):
    """the LoRA'd instances in execution order: every extra pass's core layers, then the coda's first `coda` layers
    (pass 0 = no pass gates). T = 1: none (the stock model)."""
    if T < 2:
        return []
    out = []
    for p in range(1, T):
        out += [(L, p) for L in range(*CORE)]
    return out + [(L, 0) for L in range(CORE[1], CORE[1] + coda)]


def tap_spec(T, world=2):
    """the gate's taps for T passes: name → (slots, dtype, values a row) — the module docstring says what each holds"""
    K, J = len(instances(T)), len(lora_instances(T))
    sp = {"x_in": (K, BF, X), "x_out": (K, BF, X)}
    if T > 1:
        sp["entry"] = (T - 1, BF, X)
        for t in IN_WIDTH:
            sp[t] = (J, BF, in_width(t, world))
        for s in SITES:
            w = site_width(s, world)
            sp[f"ld_{s}"], sp[f"lb_{s}"], sp[f"ly_{s}"] = (J, torch.float32, w), (J, BF, w), (J, BF, w)
    return sp


def decode_taps(raw, T, world=2):
    """the binding's taps() (uint8 [slots][n][bytes]) → typed views [slots][n][values]; (views, problems)"""
    out, bad = {}, []
    for name, (S, dt, w) in tap_spec(T, world).items():
        t = raw.get(name)
        if t is None:
            bad.append(f"{name} missing")
            continue
        esz = 2 if dt == BF else 4
        if t.dim() != 3 or t.shape[0] != S or t.shape[2] != w * esz:
            bad.append(f"{name} {tuple(t.shape)} ≠ [{S}][n][{w * esz}]")
            continue
        out[name] = t.contiguous().view(dt)
    return out, bad


# ---- the adapter ---------------------------------------------------------------------------------------------------
def _rms(x):
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + EPS)


class LoopRef:
    """The adapter's tensors and the reference's config (v3 rules, modeling_looped_qwen4_exp.py:212-239)."""

    def __init__(self, path, device="cpu", tensors=None, meta=None):
        if tensors is None:
            from safetensors.torch import load_file
            tensors = load_file(path, device=str(device))
        if meta is None:
            with open(os.path.splitext(path)[0] + ".json") as f:
                meta = json.load(f)
        self.t, self.meta = tensors, meta
        lc = meta.get("loop_config", meta)
        self.cs, self.ce = int(lc.get("core_start", 16)), int(lc.get("core_end", 32))
        if (self.cs, self.ce) != CORE or int(lc.get("hc_count", HC)) != HC or int(lc.get("hidden_size", H)) != H:
            raise ValueError(f"loop_config {lc}: this reference is for core 16…31, 4 × 2560 streams")
        self.mixer_layers = tuple(int(x) for x in lc.get("mixer_layers", range(self.cs, self.ce)))
        self.mixer_source = str(lc.get("mixer_source", "core_exit"))
        self.s_hat_mode = str(lc.get("s_hat_mode", "mul_ref_rms"))
        self.delta_rms_match = bool(lc.get("delta_rms_match", False))
        if (self.mixer_layers != tuple(range(*CORE)) or self.mixer_source != "core_exit" or self.s_hat_mode != "mul_ref_rms"
                or self.delta_rms_match):
            raise ValueError(f"loop_config {lc}: not the v3 gated workspace this reference implements")
        self.omega = float(lc.get("loop_cd_omega", 0.0))
        self.cd_ref = str(lc.get("loop_cd_ref", "prev"))
        self.coda = int(lc.get("coda_lora_layers", 8))
        self.alpha = float(lc.get("lora_alpha", 32.0))
        self.per_pass = bool(lc.get("per_pass_conditioning", True))
        tmax = lc.get("max_trained_passes", meta.get("T_max", lc.get("T_max", int(lc.get("max_passes", 8)) + 1)))
        self.max_slot = max(0, int(tmax) - 2)  # VllmLoopNextRuntimeConfig.max_trained_slot
        self.max_passes = int(lc.get("max_passes", 8))
        self._f = {}

    def f(self, key):
        """a tensor in fp32 (cached)"""
        if key not in self._f:
            self._f[key] = self.t[key].float()
        return self._f[key]

    def to(self, device):
        self.t = {k: v.to(device) for k, v in self.t.items()}
        self._f = {}
        return self

    # p_idx = p − 1, rem_idx = T − 1 − p, clamped to the trained slots (layers.py clamp_slot)
    def clamp(self, idx, n):
        return max(0, min(int(idx), min(n - 1, self.max_slot)))

    def _fold(self, base, pas, rem, p, T):
        g = self.f(base).clone()
        if self.per_pass and pas in self.t:
            n = self.t[pas].shape[0]
            g = g + self.f(pas)[self.clamp(p - 1, n)] + self.f(rem)[self.clamp(T - 1 - p, n)]
        return g

    def entry_gates(self, p, T):
        """(tanh(gs), gm) of pass p — [4][2560] fp32 (gm is not tanh'd: delta_rms_match off)"""
        W = "workspace_entry."
        gs = self._fold(W + "g_state_base", W + "g_state_pass", W + "g_state_rem", p, T)
        gm = self._fold(W + "g_mix_base", W + "g_mix_pass", W + "g_mix_rem", p, T)
        return torch.tanh(gs).view(HC, H), gm.view(HC, H)

    def mixer_gates(self, p, T, L):
        """(g, dk) of the mixer before core layer L in pass p — [4][2560] fp32"""
        P = f"core_steps.{L - self.cs}.mixer."
        g = self._fold(P + "gamma", P + "gamma_pass", P + "gamma_rem", p, T)
        dk = self._fold(P + "delta_kappa", P + "dkappa_pass", P + "dkappa_rem", p, T)
        return g.view(HC, H), dk.view(HC, H)

    def entry(self, p, T, anchor, s_prev):
        """the workspace entry of pass p (layers.py:114-130): fp32 [N][10240] from the bf16 anchor (L15 out) and
        s_{p−1} (the previous pass's L31 out)"""
        W = "workspace_entry."
        gs, gm = self.entry_gates(p, T)
        af = anchor.float().reshape(-1, HC, H)
        sf = s_prev.float().reshape(-1, HC, H)
        ns = _rms(sf) * self.f(W + "norm_s.weight").view(HC, H)
        na = _rms(af) * self.f(W + "norm_a.weight").view(HC, H)
        s_hat = ns * torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + EPS)  # mul_ref_rms
        cat = torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1)
        delta = ((cat @ self.f(W + "entry_a").t()) @ self.f(W + "entry_b").t()).reshape_as(af)
        return (af + gs * (s_hat - af) + gm * delta).reshape(-1, X)

    def mixer(self, p, T, L, x, m_prev):
        """the cross-pass mixer before core layer L in pass p (layers.py:178-188): fp32 [N][10240] from the bf16 stream
        x (the entry's output for L16, else the previous layer's output) and m_prev = s_{p−1} (core_exit)"""
        P = f"core_steps.{L - self.cs}.mixer."
        g, dk = self.mixer_gates(p, T, L)
        u = (_rms(m_prev.float().reshape(-1, HC, H)) * self.f(P + "norm.weight").view(HC, H)).flatten(-2)
        delta = ((u @ self.f(P + "mix_a").t()) @ self.f(P + "mix_b").t()).reshape(-1, HC, H)
        x4 = x.float().reshape(-1, HC, H)
        return (x4 + dk * x4 + g * delta).reshape(-1, X)

    def loopcd(self, s_last, s_ref):
        """LoopCD-Hidden, 'global' rms mode (v3; modeling:1071-1089): identity at omega 0 (this adapter)"""
        if self.omega == 0.0:
            return s_last
        mf, rf = s_last.float(), s_ref.float()
        e = mf + self.omega * (mf - rf)
        e = e * (torch.sqrt(torch.mean(mf * mf, -1, keepdim=True) + EPS) / torch.sqrt(torch.mean(e * e, -1, keepdim=True) + EPS))
        return e.to(s_last.dtype)

    def lora_prefix(self, L, p):
        if CORE[0] <= L < CORE[1] and p >= 1:
            return f"core_steps.{L - self.cs}.layer."
        if CORE[1] <= L < CORE[1] + self.coda and p == 0:
            return f"coda.{L - CORE[1]}."
        return None

    def lora_fold(self, s, L, p, T, rank=0, world=1):
        """(A_r [r][in_r], B_eff,r [out_r][r]) fp32 of site s at instance (L, p) on this rank (layers.py:192-278), None
        when the adapter has no LoRA there. col: B_eff's rows of this rank in each block; row: A's columns."""
        leaf, kind, tp, _, blocks = SITES[s]
        pre = self.lora_prefix(L, p)
        if pre is None or kind != "mlp" and kind != ("qsa" if is_qsa(L) else "gdn"):
            return None
        pre += leaf
        if pre + ".lora_a" not in self.t:
            return None
        a, b = self.f(pre + ".lora_a"), self.f(pre + ".lora_b")
        r = a.shape[0]
        scale = (self.alpha / r) if (r > 0 and self.alpha > 0) else 1.0
        gate = torch.ones(r, dtype=torch.float32, device=a.device)
        if p >= 1 and self.per_pass and pre + ".pass_delta" in self.t:
            n = self.t[pre + ".pass_delta"].shape[0]
            gate = gate + self.f(pre + ".pass_delta")[self.clamp(p - 1, n)] + self.f(pre + ".rem_delta")[self.clamp(T - 1 - p, n)]
        beff = b * (gate.unsqueeze(0) * scale)
        if world > 1 and tp == "col":
            parts, off = [], 0
            for nb in blocks:
                per = nb // world
                parts.append(beff[off + rank * per: off + (rank + 1) * per])
                off += nb
            beff = torch.cat(parts, 0)
        elif world > 1 and tp == "row":
            per = a.shape[1] // world
            a = a[:, rank * per:(rank + 1) * per]
        return a, beff

    def lora_delta(self, s, L, p, T, x, rank=0, world=1, yard=False):
        """the delta of site s on rows x (bf16 [N][in_r]) — fp32 [N][out_r]; row sites at world 2: this rank's share
        (x_r A_rᵀ) B_effᵀ. yard: the reference's serving path (A, B_eff in bf16, mid and delta rounded to bf16)."""
        fa = self.lora_fold(s, L, p, T, rank, world)
        if fa is None:
            return None
        a, beff = fa
        if yard:
            mid = x.to(BF) @ a.t().to(BF)
            return (mid @ beff.t().to(BF)).float()
        return (x.float() @ a.t()) @ beff.t()


def trunk(R, T, h0, layer_fn, taps=None):
    """the forward with the adapter (modeling:972-1105) on the materialised streams: h0 [N][10240] bf16 (the embedding
    × 4), layer_fn(L, p, h) → the instance's materialised output (bf16). taps (dict) gets x_in / x_out [K][N][X] and
    entry [T−1][N][X] as the gate defines them. Returns the final stream (the final HC mixer's input)."""
    xi, xo, en = [], [], []
    h = h0
    for L in range(CORE[0]):
        xi.append(h)
        h = layer_fn(L, 0, h)
        xo.append(h)
    anchor = h
    for L in range(*CORE):
        xi.append(h)
        h = layer_fn(L, 0, h)
        xo.append(h)
    s_prev = s_pen = h
    for p in range(1, T):
        if p == T - 1:
            s_pen = s_prev
        h = R.entry(p, T, anchor, s_prev).to(h0.dtype)
        en.append(h)
        for L in range(*CORE):
            h = R.mixer(p, T, L, h, s_prev).to(h0.dtype)
            xi.append(h)
            h = layer_fn(L, p, h)
            xo.append(h)
        s_prev = h
    h = R.loopcd(s_prev, s_pen) if T > 1 else s_prev
    for L in range(CORE[1], NL):
        xi.append(h)
        h = layer_fn(L, 0, h)
        xo.append(h)
    if taps is not None:
        taps["x_in"], taps["x_out"] = torch.stack(xi), torch.stack(xo)
        if en:
            taps["entry"] = torch.stack(en)
    return h


# ---- comparisons ---------------------------------------------------------------------------------------------------
def ulp_bf16(v):
    """bf16 spacing at |v| (fp32 tensor)"""
    a = v.abs().float()
    _, e = torch.frexp(a)
    return torch.where(a > 0, torch.ldexp(torch.ones_like(a), e - 8), torch.full_like(a, 2.0 ** -133))


def cmp_stream(eng, ref):
    """an engine bf16 stream against the fp32 reference: worst |Δ| in bf16 ulps of the reference (+ 1e-6 of the row's
    RMS for cancellation), the share of values ≠ bf16(reference), rel L2. ok: ≤ 1 ulp and ≤ 1 % differ (an fp32 engine
    in another order differs in ~0.01 %; bf16 or TF32 inner products, a wrong gate or source in percent)."""
    e, r = eng.float(), ref.float()
    rb = r.to(BF).float()
    slack = 1e-6 * torch.sqrt(torch.mean(r * r, dim=-1, keepdim=True))
    worst = ((e - r).abs() / (ulp_bf16(rb) + slack)).max().item()
    frac = (e != rb).float().mean().item()
    rel = ((e - r).norm() / r.norm().clamp_min(1e-30)).item()
    return {"ok": worst <= 1.0 and frac <= 0.01, "ulp": worst, "neq": frac, "rel": rel}


FP32_TIER = 1e-5  # a site whose best instance's delta error is below this computes in fp32: held to FP32_TOL
FP32_TOL = 1e-4   # (an fp32 engine in another order: ~1e-7; this adapter's pass gates move a delta by ~3e-3)


def cmp_delta(eng, ref, yard):
    """an engine LoRA delta (fp32 tap) against the fp32 reference; yard = the reference's own bf16 serving path (rel L2
    of each). check_taps judges a site by its tier: an fp32 site (best rel ≤ FP32_TIER) needs rel ≤ FP32_TOL — then a
    wrong pass slot or gate shows (this adapter's pass_delta + rem_delta are ~0.3 % of the gate); a bf16 site, as the
    reference serves it, needs rel ≤ 2 × the yardstick — there a pass-gate mistake is below the reference's own rounding."""
    e, r = eng.float(), ref.float()
    n = r.norm().clamp_min(1e-30)
    return {"rel": ((e - r).norm() / n).item(), "yard": ((yard.float() - r).norm() / n).item()}


def cmp_add(ly, lb, ld):
    """the add's placement: ly against bf16(lb + ld) — ok: ≤ 1 ulp everywhere (+ 2⁻⁸ |ld|: a fused add, or one of a
    bf16-rounded delta); a delta added elsewhere or not at all is off by about |ld|"""
    want = (lb.float() + ld.float()).to(BF).float()
    d = (ly.float() - want).abs()
    worst = (d / (ulp_bf16(want) + ld.float().abs() * 2.0 ** -8)).max().item()
    return {"ok": worst <= 1.0, "ulp": worst, "neq": (d > 0).float().mean().item()}


# ---- the gate's checks on one step's taps --------------------------------------------------------------------------
def check_taps(R, tp, T, rank=0, world=2, full=None):
    """every adapter part of one step's taps (decode_taps views), recomputed from the engine's own inputs.
    full: {"lx_o", "lx_down"} both ranks' inputs side by side (gate_loop gathers them) — row sites then also take a
    full delta. Returns (lines, failures)."""
    lines, fails = [], []
    inst = instances(T)
    xi, xo = tp["x_in"], tp["x_out"]
    # 1. the stock chain (bitwise): an instance's input is the previous one's output — the coda's first reads s_{T−1}
    nb, bad = 0, []
    for k in range(1, len(inst)):
        L, p = inst[k]
        if p >= 1 or L == PLE_LAYER:
            continue  # an extra pass's core layer reads its mixer's output (3.); the PLE layer adds the PLE first
        prev = kidx(T, CORE[1] - 1, T - 1) if L == CORE[1] else k - 1
        nb += 1
        if not torch.equal(xi[k].view(torch.int16), xo[prev].view(torch.int16)):
            bad.append(f"L{L}")
    lines.append(f"chain: {nb - len(bad)}/{nb} instance inputs = the previous output bitwise" +
                 (f" — differ: {' '.join(bad)}" if bad else ""))
    if bad:
        fails.append("chain " + " ".join(bad))
    if T < 2:
        return lines, fails
    # 2. entries
    for p in range(1, T):
        c = cmp_stream(tp["entry"][p - 1], R.entry(p, T, xo[CORE[0] - 1], xo[kidx(T, CORE[1] - 1, p - 1)]))
        lines.append(f"entry p{p}: worst {c['ulp']:.2f} ulp · {100 * c['neq']:.3f} % ≠ bf16(ref) · rel {c['rel']:.1e}"
                     + ("" if c["ok"] else "  FAIL"))
        if not c["ok"]:
            fails.append(f"entry p{p}")
    # 3. mixers: the pass-p layer L's input stream
    for p in range(1, T):
        m = xo[kidx(T, CORE[1] - 1, p - 1)]
        worst, mbad = None, []
        for L in range(*CORE):
            x = tp["entry"][p - 1] if L == CORE[0] else xo[kidx(T, L - 1, p)]
            c = cmp_stream(xi[kidx(T, L, p)], R.mixer(p, T, L, x, m))
            if worst is None or c["ulp"] > worst[1]["ulp"]:
                worst = (L, c)
            if not c["ok"]:
                mbad.append(f"L{L} ({c['ulp']:.1f} ulp, {100 * c['neq']:.2f} %)")
        L, c = worst
        lines.append(f"mixers p{p}: {16 - len(mbad)}/16 · worst L{L} {c['ulp']:.2f} ulp, {100 * c['neq']:.3f} % ≠" +
                     (f" — FAIL {' '.join(mbad)}" if mbad else ""))
        if mbad:
            fails.append(f"mixers p{p}: " + " ".join(mbad))
    # 4. LoRA sites: the delta from the engine's own input (judged by the site's precision tier), and where it was added
    J = lora_instances(T, R.coda)
    res = {}  # site → [(where, delta cmp, add cmp, full delta)]
    for j, (L, p) in enumerate(J):
        for s, (_, kind, tpr, xin, _) in SITES.items():
            if R.lora_fold(s, L, p, T) is None:
                continue
            x, eng = tp[xin][j], tp[f"ld_{s}"][j]
            c = cmp_delta(eng, R.lora_delta(s, L, p, T, x, rank, world), R.lora_delta(s, L, p, T, x, rank, world, True))
            isfull = False
            if tpr == "row" and full is not None and c["rel"] > 2 * c["yard"]:  # the full delta after a reduce of the mids?
                xf = full[xin][j]
                cf = cmp_delta(eng, R.lora_delta(s, L, p, T, xf), R.lora_delta(s, L, p, T, xf, yard=True))
                if cf["rel"] < c["rel"]:
                    c, isfull = cf, True
            a = cmp_add(tp[f"ly_{s}"][j], tp[f"lb_{s}"][j], eng)
            res.setdefault(s, []).append((f"L{L}" + (f"p{p}" if p else ""), c, a, isfull))
    for s, rs in res.items():
        best = min(c["rel"] for _, c, _, _ in rs)  # (a pass-gate mistake leaves the coda's instances exact)
        fp32 = best <= FP32_TIER
        sb = []
        for where, c, a, _ in rs:
            if c["rel"] > (FP32_TOL if fp32 else 2 * c["yard"]):
                sb.append(f"{where} delta rel {c['rel']:.1e} ({'fp32 tier' if fp32 else 'yardstick ' + format(c['yard'], '.1e')})")
            if not a["ok"]:
                sb.append(f"{where} add {a['ulp']:.1f} ulp ({100 * a['neq']:.2f} % ≠)")
        w = max(rs, key=lambda r: r[1]["rel"])
        au = max(a["ulp"] for _, _, a, _ in rs)
        nfull = sum(1 for r in rs if r[3])
        lines.append(f"lora {s}: {len(rs)} instances · {'fp32' if fp32 else 'bf16'} tier (best rel {best:.1e}) · delta "
                     f"worst rel {w[1]['rel']:.1e} at {w[0]} (yardstick {w[1]['yard']:.1e}) · add worst {au:.2f} ulp" +
                     (f" · {nfull} as full deltas" if nfull else "") + (f" — FAIL {'; '.join(sb[:6])}" if sb else ""))
        if sb:
            fails.append(f"lora {s}: " + "; ".join(sb[:6]))
    return lines, fails
