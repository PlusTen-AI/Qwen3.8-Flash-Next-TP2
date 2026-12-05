# Loop adapter — the forward with it, caches, memory, TP2

A server setting (`serve.model.toml` `[loop]`: `adapter`, `passes`), off by default. Off (`adapter = ""`, or `passes =
1`): the engine never reads the file, allocates nothing for it and runs today's step — bit for bit the official model.
On: every step of every request runs the looped forward below.

Adapter: `sliderforthewin/Looped-Qwen3.8-Flash-Next` @ `a54edcdd`, `ckpt_final.safetensors` (280,990,760 B, 863 FP32
tensors, `__metadata__.format = alesha-v3`) + `ckpt_final.json` (`version 3`, `T_max 9`, `loop_config`: gated_workspace,
core 16 … 31, num_passes 2, max_passes 8, hc 4 × 2560, entry / mixer rank 128, LoRA rank 16 alpha 32, coda 8 layers,
router LoRA 16, per-pass conditioning, `loop_cd_omega 0.0`, `loop_cd_ref prev`).

Reference (the adapter's own serving code; base forward unchanged = this engine's vLLM reference):
- **R** = `jasontitus/loopedqwen-next` @ `8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe`, vLLM plugin
  `vllm_looped_qwen4_exp/` — `M:` = `modeling_looped_qwen4_exp.py`, `L:` = `layers.py`.
- **S** = `alesha-pro/Strata` @ `aebf1cfa9b408e11e967a2c99fe2da5440665908` (branch `feat/looped-qwen4exp`),
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py` — cross-check (TP 1, same formulas: entry `:152-162`, mixer
  `:228-234`).
- Clones (git-ignored): `models/qwen3.8-flash-next/ref/{loopedqwen-next,Strata}`.

## Config the adapter implies (R `M:186-298`, v3 schema `M:212-239`)

| item | value | from |
|---|---|---|
| core | layers 16 … 31 (12 GDN: 16-18, 20-22, 24-26, 28-30; 4 QSA: 19, 23, 27, 31) | json |
| mixer layers / source | every core layer (16 … 31) / `core_exit` (the previous pass's exit) | `M:222-223` |
| entry s_hat | `mul_ref_rms` | `M:224` |
| LoopCD | ω = 0.0 (json; `VLLM_LOOPED_CD_OMEGA` unset) → **no-op** (`M:1074`: only ω ≠ 0) | `M:258-266` |
| delta_rms_match | false (absent from the json) → no tanh on g_mix / γ / δκ, rms term × 0 | `M:249-254`, `M:636-638` |
| coda LoRA | layers 32 … 39 (`coda_lora_layers 8`), rank 16, router LoRA too | `M:228-234`, `M:712-727` |
| max_trained_slot | T_max − 2 = 7; pass-delta rows 7 → slot cap min(7 − 1, 7) = 6 | `M:69-70`, `L:21-30` |
| T | `passes` (1 … 8); T = 1 → the stock forward, no adapter at all (`M:982-995`; coda LoRA needs T > 1, `M:713`) | setting |

Norm weights: v3 stores the multiplier w; R keeps `w − 1` and multiplies by `1 + (w − 1)` (both fp32, `M:135-136`,
`M:153-154`, `L:50-51`) — the engine folds the same at load.

## The forward (R `M:972-1105`), T ≥ 2

X = the 4 HC streams [rows, 4 × 2560] bf16. "Materialize" = `mlp_hyper_connection.combine(X, bo, inj)` (weight-free:
X_s ← bf16(X_s + bo · inj_s)) — `hc_combine` here; a layer called with `bo = None` only mixes (`attn.hc` without a
pending output).

1. **Prelude** L0 … L15 as the base (PLE at L1, deferred HC). Then materialize L15's pending MoE output (`M:1026-1027`):
   **anchor** `A = X` (`M:1028`).
2. **Pass 0**: L16 … L31, the base layers **without LoRA**, base caches; L16 starts from the materialized X (no pending,
   `M:1032-1041`). Materialize after L31: `s_0 = X` (`M:1042-1045`).
3. **Extra passes** p = 1 … T − 1 (`M:1049-1069`), `p_idx = p − 1`, `rem_idx = T − 1 − p` (`M:675-677`), S = s_{p−1}:
   - **entry** `X = E_p(A, S)` (`M:1054`, `L:114-130`), fp32 per row, per stream s (2560 wide), eps 1e-6:
     `ns = (S·rsqrt(mean(S_s²)+ε))·w_s`, `na = (A·rsqrt(mean(A_s²)+ε))·w_a`, `ŝ = ns·sqrt(mean(A_s²)+ε)`
     (mul_ref_rms), `δ = ([ns ‖ na] · entry_aᵀ) · entry_bᵀ` (20480 → 128 → 10240, fp32 GEMMs, `entry_a` fp32),
     `X = bf16((A + tanh(g_s)·(ŝ − A)) + g_m·δ)` with `g_s = (g_state_base + g_state_pass[p_idx]) + g_state_rem[rem_idx]`,
     `g_m` likewise from g_mix_* (`L:102-112`; no tanh on g_m: delta_rms_match false).
   - for each core layer lid = 16 … 31 (offset k = lid − 16):
     - **mixer** `X = M_{p,lid}(X, S)` (`M:1059-1063`, `L:178-188`): `u = (S·rsqrt(mean(S_s²)+ε))·w`,
       `δ = (u · mix_aᵀ) · mix_bᵀ` (10240 → 128 → 10240, fp32), `X = bf16((X + δκ·X) + γ·δ)` with
       `γ = (gamma + gamma_pass[p_idx]) + gamma_rem[rem_idx]`, `δκ` likewise from delta_kappa / dkappa_* (`L:166-175`).
     - the **layer** lid with pass p's LoRA (below) on **pass p's own caches** (its GDN state + conv tail, its QSA K‖V and
       indexer keys: `M:859-919` builds each pass's layer objects under their own prefix `loop_pass_<tag>.layers.<lid>`,
       sharing every base weight by reference, `M:301-354`), called with no pending output; then materialized
       (`M:1064-1067`).
   - `S = X` (`M:1069`).
4. **LoopCD** (`M:1071-1089`): ω = 0 → nothing.
5. **Coda** L32 … L47 + final mixer (`M:1091-1105`) on the base caches; L32 starts from the materialized X (no pending);
   L32 … L39 with the coda LoRA (no pass gate), L40 … L47 plain. The head, sampling and everything after: unchanged.

### LoRA (R `L:191-278` fold, `L:361-390` / `L:602-652` apply; targets `M:357-549`)

Fold at load (fp32, then bf16 — the model dtype, `M:390`, `L:273-277`): `gate = (1 + pass_delta[p_idx]) +
rem_delta[rem_idx]` (core; coda: 1), `B_eff = B · (gate · α/r)` with α/r = 32/16 = 2; `A` and `B_eff` → bf16.
Apply (`_lora_mm_addmm`): `mid = bf16(x · Aᵀ)` (fp32 accumulate), `y = bf16(y_base + mid · B_effᵀ)` (one rounding onto
the base layer's bf16 output). Targets per layer (the base layer's input / output):

| target | x | y | TP2 (as the base weight) |
|---|---|---|---|
| GDN in_proj_qkv / in_proj_z / in_proj_b / in_proj_a | u (attn.hc out) | qkvz / ba | B rows: qkv by segments 2048 ‖ 2048 ‖ 6144 halved, z / b / a halved |
| GDN out_proj · QSA o_proj | core out (this rank's heads) | the out partial | A columns halved (row split) |
| QSA q_proj / k_proj / v_proj | u | qkv | B rows halved (q 12288 → 6144 with its gates, k / v 512 → 256) |
| MoE router `mlp.gate` | v (mlp.hc out) | bf16 router logits | replicated |
| shared expert gate_proj / up_proj | v | g / u (bf16) | B rows halved (640 → 320) |
| shared expert down_proj | h = bf16(bf16(silu(g))·u) | the shared down partial | A columns halved |

No LoRA on the QSA indexer (none in the file); `dflash_bridges.*` are R's DFlash drafter's: not read.

How the engine runs it (rounding positions are free, `CLAUDE.md` §1; every kernel deterministic and row-wise):
- col targets: the base `lin_forward` (bf16 out), then `lora_down` (bf16 MMA, fp32, fixed K split per shape → bf16
  mid) and `lora_up` (16 fp32 FMAs in rank order, `y = bf16(y + Σ)`); one `lora_down` per input over all its targets'
  A rows (GDN 64 = qkv ‖ z ‖ b ‖ a, QSA 48 = q ‖ k ‖ v, MoE 48 = router ‖ gate ‖ up — R's fused `_fused_a_t` too).
- row targets: each rank's `mid_r = bf16(x_r · A_rᵀ)` and `partial_r = bf16(partial_r + mid_r · B_effᵀ)` before the
  existing all-reduce — Σ_r (x_r A_rᵀ) Bᵀ = (x Aᵀ) Bᵀ, no extra collective. (R all-reduces mid first, `L:213-218`; on
  the shared down that adds B·mid on each rank before the MoE's own reduce. The engine follows the single-device
  formula — the one the adapter was trained with.)
- router: `rdelta = mid · B_effᵀ` (fp32 [rows, 512]); the fused MoE kernel forms `logit = bf16(bf16(Σ) + rdelta)`
  before softmax / top-10 (`kernels/moe`: `moe_forward_loop`).
- shared expert: the fused kernel's shared term is switched off (its down weights read as zeros: se = bf16(σ·0) = 0, out
  = bf16(Σ_e y_e) exactly); the shared expert runs as MXFP8 W8A16 Lins of the same tensors (gate ‖ up col, down row) +
  LoRA, `h = bf16(bf16(silu(g))·u)`, then `bo = bf16(bo + bf16(σ · down))`, σ = bf16(sigmoid(bf16(v · w_gate)))
  (`loop_shared_combine`, k_route's dot order) — the fused kernel's formula.

### Prefill vs decode, speculative rows

The same kernels for every M (the loop kernels have one path; the base kernels' M-switches are bitwise per row):
a row's bits do not depend on M or on how its sequence's rows are split over steps, as for the base model. Verify
steps record every GDN layer of every pass (the extra passes' layers are more GDN layers with their own records);
commit / rollback / P2504's replay cover them all.

### What the MTP drafter reads

X after the final mixer of the looped forward (as without the loop). R has no MTP (`M:1146` maps `mtp.` to None; its
drafter is DFlash). Drafts are only proposals: the looped target verifies them, so the output is the looped model's;
only the acceptance rate can change.

## Caches with T passes (`model/model.cc`, `model/loop.cc`)

Each extra pass p owns its caches for the 16 core layers, as more layers of the same kinds (`core/cache`):
- QSA (`qsa.kv` K‖V 1,024 B, `qsa.ik` raw indexer key 256 B, `qsa.ikc` 256 B per 4 tokens): layers 0 … 11 the base,
  12 the MTP head's, then 13 + 4 (p − 1) + j for the core QSA layers 19, 23, 27, 31 (j = 0 … 3).
- GDN state + conv tail (`gdn`, with its verify records): layers 0 … 35 the base, then 36 + 12 (p − 1) + i for the core
  GDN layers (i = 0 … 11).
- Pass 0 and the prelude / coda use the base layers' caches. The KV pool (P125), `need()` / `reserve()`, reset, prefix
  checkpoints (P146: every state's live page and every pooled kind's open row — the extra layers included), commit and
  the P2504 replay take every layer of a kind, so the extra passes' caches go with the sequence like the base ones.
- The PLE window: once (layer 1, prelude).

## §memory (per rank; the init facts `loop_*`)

| what | bytes | fact |
|---|---|---|
| positional caches a token, each extra pass | 4 QSA layers × 1,344 = **5,376 B** (T = 2: 17,472 → 22,848 B a token with the MTP head's) | `loop_token_bytes` = (T − 1) · 5,376 |
| fixed a slot, each extra pass | 12 GDN layers × (state 1,572,864 + conv 30,720 + verify records 2 × 427,520) = 12 × 2,458,624 = **29,503,488 B** (28.1 MiB) | `loop_slot_bytes` = (T − 1) · 29,503,488 |
| of it in each prefix checkpoint | 12 × 1,603,584 = 19,243,008 B (+ the 4 layers' open compressed-key rows), in pool chunks | (the engine's `ckpt_need`) |
| once (adapter, shared-expert copies, the passes' activations and workspaces) | measured at load | `loop_gib` |

The pool's own counts (`kv_need`, `kv_held`, `ckpt_need`) are exact: the per-token figure is the marginal one (each
(kind, layer, slot) array maps whole 2 MiB chunks). `loop_passes` = T (1 when off); off, every `loop_*` is 0.

`loop_gib` holds: the adapter on the device (LoRA A once, B_eff per pass, bf16; entry / mixer matrices once, fp32;
gates per pass): 202.5 MiB at T = 2 (measured); the shared experts of layers 16 … 39 as Lins (gate ‖ up MXFP8, down bf16
exact — K 320 is not an MXFP8 Lin shape): 76.3 MiB; the anchor and S rows and their mean squares (max_rows × 40,992 B:
640 MiB at 16,384 rows); per-call workspaces (mixer partials 64 MiB + min(max_rows, 8192) × 9,760 B: 76 MiB). Measured
0.43 GiB at max_rows 2,048 (smoke); ≈ 1.03 GiB at 16,384 (formula). Tap buffers only while taps are set.

## §taps (the gate's engine side; loop-ref's names)

Binding: `set_taps(rows)` (step-local rows, ≤ 8,192-row steps; `[]` = off) and `taps()` → {stage: CUDA uint8
[instances][n][bytes a row]} of the last step. Taps run the eager plan (no step graphs, no lanes); off, nothing is
read, copied or launched for them (no change to either path's bits). No `loop_passes(T)` call: the gate re-inits per T.
K = 48 + 16 (T − 1) layer instances in execution order (L0 … L31, pass 1's L16 … L31, …, L32 … L47 — `model.cc` vl_);
J = 16 (T − 1) + 8 LoRA'd instances (pass 1's L16 … L31, …, then L32 … L39). Without the loop only `x_in` / `x_out`
(K = 48).

| stage | instances | bytes a row | what |
|---|---|---|---|
| `x_in` | K | 20,480 | X after the instance's `attn.hc` (its pending combine done; extra pass: after its mixer) |
| `x_out` | K | 20,480 | the instance's output materialised: X with its MLP output combined (`hc_combine` on the tap rows; L47: what final.hc combines) |
| `entry` | T − 1 | 20,480 | X after pass p's workspace entry |
| `lx_attn` / `lx_o` / `lx_mlp` / `lx_down` | J | 5,120 / 6,144 / 5,120 / 640 | u · this rank's core out (3072) · v · this rank's h (320) |
| `ld_<s>` | J | 4 w_s | the LoRA delta (fp32) as added on this rank: the same `lora_up` on the tap rows' ranks |
| `lb_<s>` / `ly_<s>` | J | 2 w_s | the site's output before / after the add (bf16) |

Sites s (w_s, this rank's rows in checkpoint order): qkv 5120, z 3072, b 24, a 24, out 2560, q 6144, k 256, v 256,
o 2560, router 512, sh_gate 320, sh_up 320, sh_down 2560; a site the instance lacks stays zero. Row sites (out, o,
sh_down): this rank's share added into its partial before the all-reduce — `lb` / `ly` are the partials, `ld` this
rank's delta. Router: `lb` = the bf16 logits of the same MoE call without the delta (a second call into scratch, taps
only), `ld` = the fp32 delta, `ly` = the logits the routing used.

## §TP2

- Replicated (both ranks, the same bits: inputs are all-reduced rows, kernels deterministic): anchor, S, entry, mixers,
  the router LoRA, materialize.
- Split as the base weights: LoRA B of col targets (rows), LoRA A of row targets (columns), the shared-expert Lins.
- Collectives: none new — the row targets' LoRA partials ride the layer's existing all-reduces (attention out, MoE).
- Per-pass caches split like the base ones (each rank its KV head / GDN heads; indexer keys whole on both ranks).
- Where the files are (`server/model.py` loop, `model/loop.cc` adapter_file): in the checkpoint folder (`[loop]
  adapter` relative to it, e.g. `loop/ckpt_final.safetensors`; `/work/…` for development), so they follow
  `cluster.weights_on`: `both` — each rank checks (server) and reads (engine) its own copy; `head` / `worker` — the
  rank with the weight files (`XX_WEIGHTS_SERVE`) checks and reads them, both ranks take the bytes from an init-time
  all-gather (32 MiB pieces, a byte copy), and the rank without them (`XX_WEIGHTS_FROM`) never opens the path.
