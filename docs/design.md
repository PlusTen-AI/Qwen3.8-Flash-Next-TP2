# Engine design — Qwen3.8-Flash-Next on two GB10 (TP = 2)

The model is Qwen's Qwen3.8-Flash-Next as NVIDIA's `Qwen3.8-Flash-Next-FP4-Local` checkpoint (`b9ce18a6`) stores it.
The reference is vLLM 0.32 serving that checkpoint (the reference deployment). This page is how the engine computes it.

## The model

- **48 decoder layers**, hidden 2560, carried as **4 hyper-connection (HC) streams** (`X` = 4 × 2560 bf16 a row). Each
  layer is an attention block and an MoE block, each inside an HC module: the previous block's output is combined into
  the streams with its injection weights, a grouped RMSNorm, a rank-320 gate mixes the 4 streams into the block input
  (and gives 4 injection weights for the next combine). A final HC mixer gives the lm_head input.
- **Attention**: Gated DeltaNet (GDN) in 36 layers, QSA in every 4th (3, 7, …, 47).
  - GDN: 16 k-heads and 48 v-heads of 128, a causal conv of 4 on q / k / v, l2-normed q / k, the gated delta rule with
    a 128 × 128 state a v-head, a gated RMSNorm (σ(z)) out.
  - QSA: 24 query heads with output gates, 2 KV heads, head dim 256, q / k RMSNorm, NeoX RoPE on 64 dims (θ 1e7;
    YaRN for the long window; mRoPE for prompts with media). An indexer (4 heads × 128) scores 4-token blocks of
    compressed keys; attention reads the top 512 blocks (2,048 tokens) and the open tail of the last block.
- **MoE in every layer**: 512 routed experts, softmax router, top-10 renormalised, intermediate 640, and a shared expert
  (640) with a sigmoid gate.
- **PLE** (layer 1): an n-gram embedding — 8 bigram and 8 trigram hash heads of 160 dims over the token and its two
  predecessors — gated per stream into `X` through a dilated short conv (taps t − 9, t − 6, t − 3, t).
- Vocabulary 248,320 · an **MTP layer** (one more QSA layer, the drafter below) · a **vision tower** (Qwen3-VL ViT,
  27 blocks, `server/vision_tower.py`).

## Precision: the checkpoint's weights as stored

The weights run as stored, at the precision NVIDIA's serving recipe for this checkpoint runs them: the routed experts'
NVFP4 label (modelopt, input scales stored) is W4A4, and the recipe runs prompt rows A4 and decode A16.

| tensors | stored | how they run |
|---|---|---|
| GDN in_proj_qkv / z / b / a and out_proj, QSA q / k / v / o and the indexer's index_qk_proj, shared experts | MXFP8: e4m3 + UE8M0 per 32 along K | W8A16 — `kernels/linear` (the shared expert inside `kernels/moe`): bf16 activations, the weights dequantized exactly (e4m3 · 2^(s−127)) into bf16 `mma.sync`, fp32 accumulate, one bf16 rounding |
| routed experts (512 a layer), decode / verify / forced rows | NVFP4: e2m1 + E4M3 per 16 (csf-compressed in the checkpoint, decoded to E4M3 at load) + an fp32 global scale, the input scales of gate / up / down | W4A16 — `kernels/moe`: router bf16 logits → softmax fp32 → top-10 (lower id on ties) → renormalised; bf16 activations, the weights exact in bf16, the global scale on the fp32 sum; `h = bf16(bf16(silu(g)) · u)`, `y_e = bf16(acc · w_e · g)`, `Σ_e y_e` in fp32 in expert-id order → bf16, plus the shared expert `bf16(bf16(σ(bf16 logit)) · bf16(down))` — Marlin W4A16's rounding points in vLLM 0.32 |
| routed experts, prompt rows (PROMPT / LAST steps; P4300) | the same, read as stored (no second copy) | W4A4 — `kernels/moe/p4300_moe_pf_a4.cuh`, `mma kind::mxf4nvf4` (m16n8k64, fp32 accumulate): x quantized to NVFP4 once a row with one input global scale a layer, `gs1 = 1 / max_e max(gate.input_scale_e, up.input_scale_e)`; per 16 `sf = e4m3_rn_sat(min(amax · gs / 6, 448))`, codes by \|v\| against `sf / gs · {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5}` (ties to the even code); `g, u = bf16(acc · ws2 / gs1)`, h as above, then quantized the same way with `gs2_e = 1 / down.input_scale_e`; `y_e = bf16(acc · w_e · ws2 / gs2_e)`; the combine as above — the rule of NVIDIA's serving recipe for this checkpoint (b12x A4 prefill) |
| MTP experts | NVFP4 with plain E4M3 scales (W4A16 in the checkpoint) | the same W4A16 kernel |
| PLE n-gram table | NVFP4, 128 shards | `kernels/hc`: the looked-up rows dequantized exactly to bf16 |
| QSA cache (12 layers + the MTP's) | bf16: K ‖ V of the rank's KV head, raw indexer keys, one compressed key per 4 tokens (bf16 mean of 4 raw keys → norm → RoPE) | `kernels/qsa`: scores `Σ_h ReLU(q_h · k̂)` as bf16 MMA chains with fp32 sums, exact top-512 blocks (higher score, then lower block); attention bf16 `Q · Kᵀ` MMAs, fp32 exp2 softmax per 32-token tile, P bf16, `P · V` fp32, LSE merge in tile order, `bf16(o · σ(gate))` |
| GDN state | S fp32 [128 × 128] a v-head (the checkpoint's `mamba_ssm_dtype`), conv history bf16 | `kernels/gdn`: conv products bf16 summed in fp32 + SiLU, the delta rule token by token in fp32, o bf16 before the gated norm |
| bf16 tensors (HC modules, router, embedding, lm_head, PLE projections, the MTP head's projections and shared expert, norms, convs) | bf16 | `kernels/linear` / `kernels/hc` (bf16 MMA, fp32 accumulate; P2415 / P013 / P2605: lossless 12-bit copies for decode); the lm_head gives fp32 logits, no bf16 rounding |
| vision tower | MXFP8 attention, NVFP4 MLPs and merger (W4A16), bf16 rest | PyTorch: the weights dequantized exactly to bf16, bf16 activations, fp32 accumulation, bias and global scale in fp32 before one bf16 rounding |

Activations between kernels are bf16. Every kernel is deterministic and batch-invariant: a row's result is the same
chain of operations whatever M is or whatever else is in the step (K splits by shape only, fixed attention tiles, no
float atomics). The prefill kernels (large M) compute a row with the decode kernels' operations in the same order, so a
row's values also do not depend on how its sequence's rows are split over steps. Prompt rows (the PROMPT / LAST steps)
take the W4A4 experts in any step: prefill chunks and pieces, prompts packed with others, checkpoints saved inside a
step and cache reuse give a prompt the same bits. Decode, verify rows, copy rounds and forced tokens take the W4A16
experts and give each other's bits; a token read as a prompt row and the same token decoded differ in the experts'
activation rounding (P4300 off: every row W4A16, decode's bits everywhere).

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement (a TSV the loader reads: file, offset, dtype,
shape, format and the `tp` rule of [tools/tp_plan.py](../tools/tp_plan.py) — `rep`, `col`, `row`, `seg:…`, `own:r`,
`csf:col/row`, `skip`; see `engine/src/core/weights.h`). The split is the reference's vLLM split, so each rank's kernel
inputs match the reference's. `engine/src/model/model.cc` is the op table and the step on the common frame (core/program,
core/cache, core/spec: docs/frame.md), `engine/src/model/mtp.cc` the MTP drafter.

- **GDN** (36 layers): in_proj_qkv and the conv split by heads in each segment (8 of 16 k-heads, 24 of 48 v-heads);
  z / b / a, A_log and dt_bias likewise; out_proj in-split → bf16 all-reduce. Each rank keeps its heads' state.
- **QSA** (12 layers): q (12 of 24 heads, with their gates) and k / v (1 of 2 KV heads) split; the indexer's
  projection and norms replicated, so both ranks select the same blocks (long prefill calls: each rank selects half the
  rows and the block lists are exchanged, P2120); o_proj in-split → all-reduce. Each rank caches its KV head's K ‖ V and
  a whole copy of the indexer keys.
- **MoE** (48 layers): router replicated; every routed expert's intermediate halved (320 of 640 a rank: gate / up
  rows, down columns — each rank reads half of each selected expert), the shared expert likewise, its gate replicated;
  one bf16 all-reduce of `routed + shared`.
- **HC modules** and the final mixer: replicated, on identical reduced activations. In prefill lanes (P261 pf_sp, the
  frame's sequence parallel) each rank runs hc.expand, ple.hc, attn.hc, mlp.hc and the final mixer on its half of
  every lane's rows: the all-reduces whose sums only they read (embedding, out_proj / o_proj, MoE) become
  reduce-scatters — each rank's rows get the same `bf16(a + b)` — and their outputs (u, v; X before PLE's causal conv;
  X ‖ y after the final mixer, read by the head and the drafter) are all-gathered with the owner's bytes, over the
  RDMA transport (P716; the flat all-gathers stay on NCCL, P076 off).
- **PLE**: the n-gram table's shards 0–63 on rank 0, 64–127 on rank 1; each rank looks up its rows (zeros elsewhere),
  one bf16 all-reduce; the rest replicated.
- **lm_head** split by vocabulary (124,160 a rank), fp32 logits all-gathered (NCCL) · **embedding** split by
  vocabulary, all-reduced (exact: one non-zero); a media row takes the tower's embedding on rank 0 and zeros on rank 1.
- **MTP head**: fc_embedding / fc_hidden replicated; its QSA, experts and bf16 shared expert split as the decoder's;
  the draft logits from this rank's lm_head half (P801).
- **Vision tower**: every block on both ranks — attention by heads (8 of 16), the MLPs by halves of their inner
  width; the fp32 partials of proj / fc2 / merger.fc2 are all-reduced over its own NCCL communicator before the global
  scale, the bias and the one bf16 rounding.

Every all-reduce of bf16 partials is `bf16(a + b)`, a two-rank sum without order. A target step has 98 of them (the
embedding, the PLE lookup, and two a layer: after o_proj / out_proj and after the MoE) and one fp32 logits all-gather;
the all-reduces run over P001's dual-rail RDMA (NCCL with the patch off — the same sums).

Memory per rank: after loading, ~48 GiB of the GPU memory is free; the vision tower's peak (~2.7 GiB on rank 0) is
taken next, then the KV pool. Growing caches per token on one rank: 17,472 B (13 QSA caches × 1,344 B: K ‖ V 1,024 B,
the raw indexer key 256 B, a 256-B compressed key per 4 tokens). Fixed per slot: the GDN state and conv history of 36
layers (55 MiB), the PLE window (9 × 10,240 bf16) and the GDN verify records (two sets of 15.4 MB).

## The two ranks and the server

The server, its checks and the development tools are a common layer shared with the other GB10 engines of this family;
they call the engine through a fixed interface ([docs/iface.md](iface.md): `init(cfg)` returns the engine's facts, and
every fill / step names its kind — Qwen's binding, `engine/tests/bind/engine.cpp`, makes 0.1.7's engine calls for each).
The model's part is `server/model.py` (memory, drafts, YaRN, the vision tower on both ranks, 0.1.7's own `/metrics`
names), `server/chat_model.py` with `server/qwen_chat.py`, `server/media.py` and `serve.model.toml`.

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (head) serves HTTP and runs
  the scheduler, rank 1 (worker) replays rank 0's engine calls. Both load the engine with the same settings, so the
  TP2 collectives pair up.
- **Command link** (`server/link.py`): one TCP connection over the CX7 address. At start both ranks compare a digest
  of settings, engine switches (`Q38_PATCHES`, `Q38_RDMA_INIT`) and sources and refuse to run if they differ. Rank 0
  sends each engine call to rank 1 before making it; nothing is sent back (both ranks compute the same logits and draw
  the same tokens; both nodes' memory readings come from one tiny engine collective). The vision tower's slices go
  through the same call stream, so its collectives never overlap the engine's. If either side goes away, the other
  fails its running requests and leaves; both ranks go down.
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors. Body parsing, template rendering and tokenization run
  on one worker thread in arrival order; requests are queued to the scheduler thread, which is the only thread that
  calls the engine.
- **Chat side** (`server/chat.py`, the common front, with Qwen's own chat — 0.1.7's — in `server/qwen_chat.py` behind
  `server/chat_model.py`): the checkpoint's `chat_template.jinja` rendered as transformers' apply_chat_template
  renders it, with the effort names mapped as the reference's served template did (`minimal` → low, `high` / `max` /
  unset → xhigh); special-token text a client writes encoded as plain text (`server.plain_specials`); incremental
  detokenizing; the parser after vLLM's `qwen3` reasoning and `qwen3_xml` tool parsers: `<think>` … `</think>`, then
  `<tool_call>` `<function=NAME>` `<parameter=KEY>` value `</parameter>` `</function>` `</tool_call>`, the values typed
  by the tool's schema, streamed as vLLM streams them.
- **Media** (`server/media.py`, `server/vision.py`): images and videos decoded with the reference image's Pillow and
  OpenCV, resized as transformers' smart_resize + TorchvisionBackend (multiples of 32 pixels; video at 2 fps), the
  placeholder runs and 3-row mRoPE positions as vLLM's Qwen3-VL. A request with media takes its slot at once (its
  positions set there); the tower (`server/vision_tower.py`) runs in 0.25 s slices between the scheduler's rounds, and
  the request's first prompt chunk with media rows finishes what is left; embeddings are cached by file hash
  (`vision.cache_mb`).
- **KV guard** (`server/kvguard.py`): admission by the KV pool (below) and the memory watch — both nodes' MemAvailable
  (`server/model.py` MEM_FIELD) every 5 s; below `server.memory_floor_gib` new requests wait, running ones go on.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`, 8, at most 16; the engine keeps logits for `slots × (decode.drafts + 1)` rows): each running
  request holds one, and a slot keeps its sequence's state after the request for reuse. Each loop runs at most one
  prefill chunk (`server.chunk`, 16,384 rows), then one speculative round over every decoding sequence. A prompt whose
  rest fits in one chunk cuts in (fewest tokens left first); longer prompts are read fewest rows left first, one that
  has waited while 2 chunks of others' rows were read going first (`server.prefill_shortest`, 2). While others decode
  a chunk is read in pieces (`server.decode_chunk`, 4,096 rows) with `server.decode_rounds` (1) rounds between two —
  the same bits.
- Prompts read together (`server.prefill_pack`, on): prompts waiting at the same time share one fill and one last-row
  step, up to a chunk of rows — only prompts with at most `server.prefill_pack_rows` (1,024) rows left join another's
  call (a step is ≈ 136 ms + 0.159 ms a row: a longer prompt taken along would make the others wait for its rows and
  save only the fixed part, so 4 × 8K at once are read one after another); a burst's first prompt waits up to `server.prefill_gather_ms` (30) for the requests still
  being tokenized, and on an idle server a prompt's first read waits until 40 ms after it came
  (`server.prefill_gather_idle_ms`). The binding runs a pack over 8,192 rows as engine steps of consecutive sequences (a longer one alone,
  in lanes), feeds each sequence's rows to the MTP head, keeps each sequence's logit row of the last-row step and makes
  the packed sequences' first drafts in one head pass — each prompt's first token, drafts and caches as read alone.
- Decode is a speculative round (core/spec `Spec::round` on the engine's target): verify, exact accept, commit, the head over the kept rows, new
  drafts. Greedy requests get plain decoding's tokens, sampled ones the same distribution (acceptance with the
  request's own sampling, penalties and seed; random keys depend on seed and position only).
- Thinking budget and loop guard (the last 256 thinking tokens repeating a pattern of ≤ 8): a round's cap stops at the
  first token the server could force, so that token is the round's last, not yet through the target; it is replaced
  by `</think>` (`spec_last`: the drafts after it go, the next round verifies none). tool_choice forcing puts the
  call's opening tokens right after `</think>`: the last token and those run as one step, whose last row gives the
  next token and the first drafts (`spec_begin`).
- Prefix reuse: the slot's own history when the prompt continues it, else the longest checkpoint below the common
  prefix, else a reset; a checkpoint a busy slot holds starts another request with the same text on a free slot. A
  checkpoint is used only when the prompt also has the token after it (the MTP head's cache there was written with
  it), so a reused prompt gives a cold read's bits.
- `/metrics`: vLLM's names for requests and speculative decoding (also per draft position), the KV pool's chunks,
  MemAvailable per node, the copy rounds' `q38_copy_*` counters, the drafter rounds by verify rows and decode steps by
  batch size, and 0.1.7's own `q38_round_*` (rounds by sequences and the most drafts verified) and `q38_checkpoint*`
  (`server/model.py` metrics).

## Caches and the KV pool

- The 13 QSA caches of a slot are virtual ranges reserved for `server.context` tokens, with 2 MiB chunks of one
  pool (`engine/src/core/kv_pool.*`, CUDA VMM) mapped, zeroed, as a sequence grows and given back at a reset; kernels
  see ordinary contiguous arrays. The pool is taken at start: the smaller MemAvailable of the two nodes less
  `server.memory_free_gib` (15), at most `server.kv_pool_gib`. A request is placed when the pool holds its prompt plus
  `min(max_tokens, server.output_reserve)` (32,768) beside the running requests' reservations; a longer reply takes
  more as it goes, and when the pool is full it pauses and the request placed last is preempted and read again
  (`server.pool_full`, `preempt`: the same tokens; only a reply running alone ends with `length`). `patches.kv_pool = false` (0.1.7's `server.kv_pool`): `context` tokens a slot up front.
- What only moves forward: each GDN layer's state S and conv history, and the PLE window. Prefix checkpoints copy
  exactly those (≈ 55 MiB, one size for any history) into a pool all slots share (`server.checkpoints`, 128, in free
  pool memory, kept by recency, never a slot's newest): before a prompt's last row (which then runs as a step of its
  own), at the start of its last message, 1,024 tokens before its end and after a prefill chunk every
  `server.checkpoint_every` (8,192) tokens. A point inside a prompt fill is saved by the fill itself
  (`server.checkpoint_inside`, on; the binding's `fill_ckpt`): at a multiple of 4 (the compressed indexer keys' groups)
  the GDN core and the PLE call split their rows there and the slot's states are copied between the two pieces, so the
  fill is not cut into two steps. A request that shares a busy slot's checkpoint maps that slot's QSA chunks below it
  (shared, read-only) and copies only the chunk the position falls in.
- Rollback after a verify: the QSA caches are positional — the next step rewrites every rejected position before
  reading it. The GDN state is not written by a verify: it records each row (e^g, δ, k and the conv input; up to 16
  rows a sequence), and the commit replays the kept rows with the kernel's two roundings in order and shifts the conv
  history — bitwise plain decoding's state (P2504 folds the commit into the next verify). The PLE window is rebuilt
  from its copy before the verify and the rows' conv inputs.

## Speculative decoding (`engine/src/model/mtp.cc`)

- **Drafter**: the checkpoint's MTP layer. Per row, `fc_embedding(GemmaRMSNorm(embed(next token)))` and `fc_hidden`
  over the GemmaRMSNorm of the target's multi-stream hidden after its last layer feed one QSA layer (its own cache),
  an MoE with W4A16 experts and a bf16 shared expert, its own HC modules and final mixer; the draft logits come from an
  NVFP4 copy of this rank's lm_head half (P801; verification keeps the checkpoint's head). Each further draft continues
  from the head's own multi-stream output. A sampling request's drafts are drawn with its temperature / top-k / top-p /
  min-p and seed, and those q rows go to the acceptance; greedy drafts are argmax. P3002: a head pass over several rows of a
  sequence writes every row's cache but runs attention, MoE, mixer and lm_head on its last row only.
- **Drafts a round**: `decode.drafts` (13; 1 … 15; 0.1.7's `server.draft_depth`) at most. A round of one or two
  sequences (P684 `spec_adapt`, the common core/spec SpecRule) chains each sequence's drafts while the product of their
  own probabilities stays at or above 0.40 a draft, up to `decode.drafts`, each sequence cut at its own stop and the
  next chain step run only while one goes on; a greedy draft's probability is the MTP's own probability of its argmax at
  temperature 1 (P809 `spec_greedy`: one rule for every temperature). The decision for a draft reads only the drafts
  before it, so greedy tokens are plain decoding's and sampled ones keep their distribution. Rounds of three or more
  sequences and a request's first drafts after its prompt take 4 (`[decode] spec_th` 0.40, `spec_solo` 2,
  `spec_fixed` 4, handed to the engine's `draft_init` by `server/model.py` draft_args; `spec_th_seqs` sets a threshold
  by round size, empty by default). A round verifies min(drafts, cap − 1) of them (its
  cap: `max_tokens`, the context, the first token the server could force) and leaves new ones.
- **Verify**: one target step over `[last, d_0 … d_k]` of every sequence (all logits); `spec_accept` (`kernels/sample`)
  in exact integers: accept with p(d) / q(d), else draw from the residual (p − q)⁺; P016 block verification
  (Sun et al. 2024) for T > 0, the same distribution; greedy requests: argmax matching. Penalties act on the target rows
  only. P019 samples and accepts from each vocabulary half's top-64 candidates where the request's sampling
  allows it — the same tokens.
- **Copy rounds** (P168, `decode.copy`, on by default since 0.1.5): a round of one decoding request whose reply repeats
  text of its history verifies that text's continuation instead of the MTP drafts (core/spec `Spec::copy`). The source
  (`server/copy_draft.py`) is the longest backward match of the reply's tail among the earlier occurrences of its last
  4 tokens, at least `decode.copy_match` (8) tokens long; a round copies 7 tokens first, 2w + 1 after a copy taken
  whole, at most `decode.copy_rows` − 1 (15); a copy that keeps fewer than 4 doubles the match it needs next (up to
  8×). Every verify row is drawn as plain decoding draws that position and a copied token is kept while the draw equals
  it; then commit, the head over the kept rows and new drafts. Greedy replies keep their tokens, sampled ones their
  distribution (a seed gives the same text again; alone and in a batch may differ). In rounds of several requests
  (`decode.copy_shared`, on; the binding's `spec_round_copy`) a request's copy (at most logit rows / B − 1 tokens) is
  verified in place of its MTP drafts beside the others' drafts, accepted as a one-hot draft. A copy is cut to the
  round's cap (`max_tokens`, the context, the first token a thinking budget or the loop guard could force, an end
  token).

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `linear` | MXFP8 W8A16 and bf16 linears: a skinny decode GEMM (M ≤ 64) and tiled prefill tiles with the same per-row arithmetic (P004), the P013 12-bit copy, the NVFP4 draft lm_head (P801) |
| `moe` | router + top-10 and the NVFP4 W4A16 experts with the MXFP8 shared expert in two launches at decode (P2606 router), the large-M path for prefill (P2714) with the W4A4 prompt-row experts (P4300), one call up to 16,384 rows (P4301) and its shared down + combine lane by lane (P4502), P1200 4-bit scales, P2605 12-bit router |
| `gdn` | the GDN core: conv, delta rule on the fp32 state, gated norm; verify records, commit, P2504 fused commit; P2503 prefill |
| `qsa` | norms + RoPE / YaRN / mRoPE, cache writes, indexer scores, exact top-512 selection (P2119 in prefill), sparse attention + LSE merge + gate (P2300 at long context) |
| `hc` | the HC modules (combine, grouped norm, down / up mix; P2414 fused prefill, P2415 12-bit copy, P2416 after the all-reduce), the embedding, PLE |
| `mtp` | the MTP head's glue: Gemma norms, the shared-expert add, row gathers |
| `sample` | sampling (temperature, top-k / top-p / min-p, penalties, Philox seeds), `spec_accept` (P016 block verification), P019 candidates |
| `comm` | the dual-rail RDMA all-reduce (P001; CPU proxy, no SMs) |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes. The base implementation always stays; a patch adds a
variant (`kernels/<family>/pNNN_<name>.cuh` or a branch in `model.cc`) and has an off switch: `[patches] name = false`
in `serve.local.toml`, or `Q38_PATCHES="+name,-name"`. A patch that changes arithmetic must give the base's bits
([engine/tests/patch_check.py](../engine/tests/patch_check.py): the logits of the prompt's last row and of greedy
decode steps, the patch off against on). P4300 is the one exception: it runs the prompt rows' experts at the
checkpoint's W4A4 label (above), so patch_check keeps it on in the base. Patches that change only the drafts or how a
round is verified (P801, P016, P168, P684, P809) keep the output distribution (the common core/spec round; through 1.1.0 the engine's own spec_check: greedy
rounds give plain greedy's tokens with the fp32 logits rows bitwise, a seed the same tokens alone and in a batch).

## Communication (`engine/src/core/comm.*`, `engine/src/kernels/comm` — the common layer's Comm and transport)

- The link is found at every start (`server/settings.py probe`): the route to `cluster.worker_addr` gives the
  interface, the address, the RDMA device and its RoCE v2 GID; the other half of the same CX7 port is the second rail.
- P001 `rdma_ar`: every all-reduce through pinned host staging (one call takes 8,192 rows: P079) as one-sided RDMA
  WRITEs over both rails with a CPU proxy, no SMs used: 16-byte LL lines up to 16 KiB, one fused kernel up to 1 MiB,
  1 MiB chunks above; the sum is `bf16(float(a) + float(b))`, NCCL's two-rank bits. The small calls start as
  programmatic dependents of the kernel before them (P077). NCCL keeps the all-gathers (P076 off: P2120's selection
  gather runs beside the lanes' all-reduces, and the transport takes one call at a time) and every all-reduce with
  the patch off.
- Prefill: P260 runs chunks of 2,048 rows and more in two lanes of the common frame (core/program), each lane's
  all-reduces as P075 tickets on the comm stream under the other lane's compute (P261: reduce-scatters and row gathers,
  over the RDMA transport with P716); the MoE once over the chunk up to 16,384 rows (P4301: every expert's weights
  read once a chunk), its shared down + combine lane by lane with each lane's all-reduce after its rows (P4502; P673:
  the all-reduce lane by lane).

## Numerics against the reference

The reference is the reference deployment — vLLM 0.32 serving the checkpoint at TP 2 (eager, no MTP, no prefix
cache) — with its forward passes dumped layer by layer (`tools/dump`; the dumps are not in this repository). The
engine is teacher-forced through the same requests and compared by logits (top-1, max |Δ|, total variation) and by
every layer's materialised state, with the reference against itself as the noise floor (0.1.x's comparison tools,
not kept; images and videos also `server/check_vision.py`). The rounding points follow
it: bf16 activations between ops and bf16 all-reduces, the fp32 GDN state, Marlin W4A16's points in the MoE, vLLM's
rotary tables, fp32 logits. Where the engine differs, on purpose:

- prompt rows run the routed experts W4A4 (P4300), as NVIDIA's serving recipe for this checkpoint runs prefill, where
  the reference deployment runs Marlin W4A16 in both phases;
- MXFP8 layers keep bf16 activations (W8A16) where the reference quantizes the activation to MXFP8 (the shared
  expert's down projection input, the vision tower's MXFP8 layers);
- the vision tower adds the bias (and the global scale) to the fp32 sum before its one bf16 rounding (the reference
  rounds the GEMM output, then adds the bias in bf16);
- ties are broken by lower expert id (MoE top-10) and lower block (QSA top-512);
- every reduction has one fixed order (the MoE combine in expert-id order in fp32, no atomics).

The prompt side is compared too: the chat template's prompt tokens against the reference's
([server/check_chat.py](../server/check_chat.py), `tools/vllm_render`), streamed tool calls against vLLM's own
streaming path ([server/check_stream.py](../server/check_stream.py)), pixels, placeholder tokens and mRoPE positions
against the dumps (`server/check_vision.py`).

## Phases

1. **Runs and answers correctly** — every kernel on the checkpoint's weights as stored, held to the reference's
   dumps layer by layer; speculative decoding held to plain decoding, cache reuse to a cold read (0.1.x's tools; the
   golden stages and patch_check since).
2. **Speed** — measured first (`engine/tests/step_prof.py`, `conc_prof.py`, `step_trace.py`), then patches that keep the
   bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py)).
