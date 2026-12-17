# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.6.23 — 2026-12-18
- common: README: one form, the 2026-12-18 agent bench numbers only
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.22 — 2026-12-18
- common: README: speeds from our agent bench (2026-12-18), the old speed tables removed
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.21 — 2026-12-18
- common: the start check waits while a node's memory comes back after the image was sent to the worker (at most 300 s, only while it rises); outputs unchanged
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.20 — 2026-12-17
- common: OpenAI predicted outputs as a copy-draft source, measuring tools follow the served KV pool, EXL3 prefill / decode and vision attention options, the prefill fill_more and checkpoint-at-prefix hooks; outputs unchanged by default
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.19 — 2026-12-15
- serving, the same output (only the calls and their order change): on an idle server a prompt's first read waits until 40 ms after it came, so a burst whose requests arrive tens of ms apart is read together (`server.prefill_gather_idle_ms` 40; a lone request waits the 40 ms: a cold 8K prompt's first token 1.51 → 1.54–1.55 s at the server); long prompts arriving together are read fewest rows left first, one that waited 2 chunks of others' rows first (`server.prefill_shortest` 2); while others decode a prompt is read in pieces of 4,096 rows with one round after each (`server.decode_chunk` 4096, `decode_rounds` 1); only prompts with at most 1,024 rows left join another's prefill call (`server.prefill_pack_rows` 1024); a reply that finds the pool full pauses and the request placed last is preempted and read again, the same tokens (`server.pool_full` "preempt"). Measured (one pair, server): 4 at once, first token median 0.332 s (0.540 before); 4 × 18K a second apart, first tokens 3.48 / 6.45 / 10.47 / 12.70 s (the first as alone); a stream's longest gap while another's prompt is read 3.18 → 1.29 s
- speculative decoding: P684's rule as settings, today's values — `[decode] spec_th` 0.40, `spec_solo` 2, `spec_fixed` 4 (handed to the engine's draft_init; `Q38_SPEC_TH` wins) and `spec_th_seqs` (a threshold by round size; empty = the rule above). The rule by round size against today's values in one load: 8 at once at the serving sampling, code 313.0 → 290.7 and prose 269.0 → 249.9 tok/s, so the default stays
- media: `http(s)://` URLs through the common fetch (public addresses only, redirects checked), still off by default; the settings are `server.fetch_urls` and `server.max_media_tokens` (0 = this model's 65,536), their `vision.` names still work
- chat: a message's text parts by the common rule (`input_text` / `output_text` / `refusal` / plain strings), image / video part types; the server decides the thinking mode the template and parser see
- code review fixes, the same bits: the router's row arithmetic one code (`kernels/moe/route_row.cuh`), the end-of-sequence id one constant, the loop adapter's header read by the common safetensors parser; research files out of the tree (and NOTICE's line for one of them)
- golden: all 15 stages the same (also with `-route_cta48`); gate_loop C like for like under P4300
- common: the large-M prefill linear kernels back to `common-1.6.19`'s code (shared raster / store helpers had made them slower: 8,192-row chunk at 0 1,441 → 1,478 ms, gdn.proj 144.2 → 165.5 ms; with them undone 1,440 ms, gdn.proj 143.2); NVFP4 draft copies decode subnormal group scales exactly (none in this engine's draft lm_head: the same bits); `/v1/completions` checks its prompt (empty, token ids out of range → 400), honours `stop` and refuses fields it does not implement; an idle slot's history is shared by a new request with the same start; stop's leftover check counts only this run's; transport time limits, the worker's boot wait 900 s; P230 `verify_cost` retired (not used here); the sampling tests, memory helpers and the bindings' speculative glue as common files
- the common layer from `common-1.6.19` to `common-1.6.20`
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.18 — 2026-12-13
- common: prompt-end prefix checkpoints make room in a full pool (warm long prompts reuse len − 1 again); chunk-end checkpoints thinned; /metrics prefix_ckpt counters
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.17 — 2026-12-13
- prefill: the prompt rows' routed experts run W4A4, the checkpoint's own label (modelopt NVFP4 with stored input scales), as NVIDIA's serving recipe for this checkpoint runs prefill (A4 prefill, A16 decode): x and h quantized to NVFP4 by its rule (one FC1 input global scale a layer = 1 / the widest expert's gate / up input scale, h per expert by its down input scale, e4m3 group scales of 16), `mma kind::mxf4nvf4`, the stored weights read as they are (P4300 `moe_pf_a4`, on). Decode, verify and forced rows stay W4A16. Not a same-bits patch: a prompt row no longer has decode's bits for the same token, but a prompt has the same bits however it is cut into steps, packed or continued from a checkpoint. Chunk at 0: 8,192 / 16,384 rows 1,621 / 3,125 → 1,569 / 3,001 ms; the 640K needle 30 / 30 (cold read 132.7 s)
- prefill: the HC modules run on each rank's half of a lane's rows (P261 `pf_sp`, on): the all-reduces after the embedding, out_proj / o_proj and the MoE become reduce-scatters and the block inputs are all-gathered, those gathers over the RDMA transport (P716 `rows_rdma`, on) — same bits; chunk at 0: 8,192 rows 1,620 → 1,516 ms, 16,384 rows 3,133 → 2,922 ms. The first lane takes an even row count and an odd step's last lane runs sequence parallel too (odd fills, about half of all prompts' last fill, ran without P261): 8,191 / 4,098 / 2,999-row fills 1,588 / 871 / 674 → 1,471 / 784 / 583 ms, same bits
- prefill: a chunk over 8,192 rows runs its MoE as one call (P4301 `moe_pf16`, on: every expert's weights read once a chunk; the workspace sized for 16,384 rows at load, +0.46 GiB a rank) and the call's shared down + combine runs lane by lane, each lane's all-reduce after its rows (P4502 `moe_comb_lanes`, on) — same bits; 16,384-row chunk 2,781 → 2,745 ms
- prefill, all of the above together (this release's TP2 run, chunk at 0): 8,192 rows 1,440 ms, 16,384 rows 2,744 ms (1.6.16: 1,620 / 3,133)
- prompts read together: several requests' prompts share one fill and one last-row step (`server.prefill_pack` on) and a burst's first prompt waits up to 30 ms for the others still being tokenized (`server.prefill_gather_ms` 30); the binding feeds each sequence's rows to the MTP head, keeps a packed step's logit row per sequence, runs a pack over 8,192 rows as steps of ≤ 8,192 and makes the packed sequences' first drafts in one head pass — every prompt's first token, drafts and caches bitwise as read alone. RigMark concurrency lane c8 269 → 339 tok/s, first token median 1.10 → 0.65 s (c4 203 → 219 tok/s, 0.67 → 0.29 s)
- prompts: a planned checkpoint inside a prompt fill is saved by the fill itself (`server.checkpoint_inside` on: the GDN and PLE calls split at the point, the slot's states copied between the pieces) — a cold prompt's last 1,023 rows no longer run as a step of their own: first token (server) 8K 1.61 → 1.51 s, 2K 0.62 → 0.53 s; restored there + the rest is bitwise the whole read. With everything of this release (cold, 3 each): 8K 1.49–1.50 s at the server, 1.56 s median at the client; 2K 0.52–0.54 s, 0.56 s
- speculative decoding: rounds of one or two requests chain each request's MTP drafts up to 13, each chain stopped where the product of its drafts' own probabilities falls below 0.40 a draft (P684 `spec_adapt` and P809 `spec_greedy` on: one rule for sampled and greedy requests; greedy tokens are plain decoding's); rounds of three or more requests and a request's first drafts take 4 as before (`decode.drafts` 4 → 13). One request, RigMark decode tasks: structured 144 → 198 tok/s (greedy) / 144 → 206 (T 1.0), code 133 → 151 / 131 → 146, prose 72 → 77 / 75 → 81; two requests at 8K (T 1.0): code 118 → 120, prose 109 → 140
- speculative decoding: copy drafts in rounds of several requests too (`decode.copy_shared` on): a file rewritten with one edit, 4 at once, 90 → 172 tok/s a stream (331 → 581 in all); prose and code lanes unchanged
- memory: logits for 8 × 14 rows (was 8 × 5) and the drafts' probabilities, +0.29 GB a rank; the 16K MoE workspace +0.46 GiB a rank — the KV pool at 8 slots 36.7 → 36.1 GiB a node (≈ 2.24M → 2.21M tokens; 655,360 a request as before)
- golden: new stages (the W4A4 prompt rows change the long chunks and everything read after a prompt; the drafting rule the rounds); with P4300, P684 and P809 off (and drafts 4), all 15 stages are the 1.5.1 record's, bit for bit
- common: the reasoning text under both keys again, `reasoning` and `reasoning_content`; `server.prefill_gather_ms` (default 0; 30 here); `Comm::rows_rdma` (default off; P716 turns it on here); `POp::whole_rows_at` (a kWhole op's one-call limit read as plans are built; unset: as before); the FP8 GEMM library switches `e8_rast` / `e8_ilv` (off)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.16 — 2026-12-13
- common: the server sends the reasoning text under one key, reasoning, as vLLM does (reasoning_content is no longer sent beside it); off unless an engine turns them on: prompts read together (server.prefill_pack), a checkpoint saved inside a prefill step (server.checkpoint_inside), copy drafts in shared rounds (decode.copy_shared), P133 ar_fused2, FP8 GEMM epilogue operands staged in shared memory
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.15 — 2026-12-12
- chat: "developer" messages become system ones, and when one is sent and a system message is not first, all system messages are merged into one at the front ("\n\n" between them) — current vLLM's rule for a template that does not name the developer role; before, the template refused the role (HTTP 400)
- common: a chat template's content format ("openai" / "string") is detected from the template as vLLM does (this engine's own message normaliser: its prompts are unchanged)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.14 — 2026-12-12
- common: a model can own ./start.sh download when its nodes hold one rank part each (hook download_rank); GEMM library format MXFP4 weights with FP8 activations (kGemmMx4A8) and the expert format file for it — other engines' kernels and output unchanged
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.13 — 2026-12-12
- common: greedy sequences can draft by the stopping rule (patch 809 spec_greedy, default off); prompt log-probabilities on /v1/completions (echo + logprobs, prompt_logprobs) through the optional engine call prompt_lp, with this engine's hook; ignore_eos and cache_salt request fields; launcher lines for optional extra files
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.12 — 2026-12-12
- common: mHC library schedules without bulk async copies (patch 2417, default off)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.11 — 2026-12-12
- common: latent prompt kernel form without bulk async copies (patch 2034, default off); server_check's loop line judged by the loop guard's own rule; conc_prof --replies
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.10 — 2026-12-11
- common: ring collectives (second channel, nap form of large calls), block-drafter library additions, wavefront lanes, op and collective trace points with timeline tools, build-lock takeover — all default off
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.9 — 2026-12-10
- common: prompt chunks: row exchange for the MoE output, 8-bit operand rows from the producer (off unless an engine turns them on)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.8 — 2026-12-09
- common: 8-bit prompt chunks setting (server.prefill_8bit int8 | fp8, server.prefill_attn_fp8; off unless an engine turns them on); /v1/completions streams the usage chunk; README number tables as markdown
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.7 — 2026-12-07
- common: log lines: only the [tag] is colored; OK text is plain (warnings yellow and failures red as before)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.6 — 2026-12-07
- common: the engine build's compiler lines go to the build log only (the screen shows the build start and end; a failed build shows its first errors)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.5 — 2026-12-07
- common: tool-call grammar for tool_choice auto calls and drafts kept inside constrained calls (P808, off unless an engine turns it on); the ring proxy naps after 50 ms idle (no idle CPU spin)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.4 — 2026-12-07
- common: memory guard (bounded wait, then 503 + Retry-After), ring caches from the KV pool (ring_kind), the tool-call grammar hook (P808, off), sampled draft rounds verify with the drafter's own truncation, the DSpark library; defaults unchanged (goldens identical)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.3 — 2026-12-06
- README "Loop adapter": what it is (from the adapter's card) and its speed and memory here (bench_lite at 131K, on against off, and the 640K needle, 30/30); the loop stays off by default. No code change

## 1.6.2 — 2026-12-06
- `./start.sh download` fetches the loop adapter when it is on (`[loop] adapter` set: both files of `sliderforthewin/Looped-Qwen3.8-Flash-Next` @ `a54edcd` at that path in the checkpoint folder, in the image, sha256-checked, where the weight files are per `cluster.weights_on`; kept when already there; nothing when off) — common: model hook `download_extra(S)`

## 1.6.1 — 2026-12-06
- common: step_prof: stage lines in fixed regions (a model's own lines no longer run past the table); Qwen: the loop adapter option
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.6.0 — 2026-12-06
- the loop adapter, a server setting (new, off by default): `[loop] adapter` (the `.safetensors` of `sliderforthewin/Looped-Qwen3.8-Flash-Next` @ `a54edcd` in the checkpoint folder, e.g. `loop/ckpt_final.safetensors`, its `.json` beside it; it follows `cluster.weights_on` as the checkpoint does — with `head` / `worker` only that node has it and the other rank gets its bytes at load) and `passes` (2; 1 … 8), also `Q38_LOOP_ADAPTER` / `Q38_LOOP_PASSES`. On, every request runs the middle layers 16 … 31 `passes` times with the adapter — a community fine-tune: the answers are not the official model's; off (`""`): the official model, bit for bit, the file never read. No second model ID, no per-request switch. Each rank with the checkpoint's files checks the adapter at start (inside the checkpoint folder, its `.json`, the sha256 the `.json` names) and the start prints a `[loop] on · …` line; the start's memory check counts the extra passes' caches. README "Loop adapter", docs/loop.md

## 1.5.1 — 2026-12-06
- common: the latest common layer — engines are no longer pinned to a common version; outputs at the defaults unchanged
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.0 — 2026-12-04
- images and video: a request's media let go once its prefill has fed them (the common layer's rule, after the chunk that ends an image's or video's rows), here through `server/media.py` `release`: an item's embeddings go once its prompt's embeddings are with the engine, not before — a prompt whose first image lies in a reused prefix and whose next one comes a chunk later still reads the first one's (the common default would have dropped them there: an error at that chunk for an image from the embeddings cache). Pixels go at the tower's end and the slot's copy once the prompt is read past its last image row, as before
- `server.max_media_tokens` (new; default 0 = no cap here): a request's image / video tokens at most, counted on the expanded prompt before it is queued (400). This engine keeps its own limits, checked while the media are decoded (`vision.max_media_tokens` 65,536, `max_items` 32, `max_item_mb` 64), so it sets no default
- the common layer from `common-1.4.2` to `common-1.5.0` (the two items above; new there and not used here: the `kernels/vision` ViT attention, compiled but never called — this engine's kernels and bits are unchanged)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.1 — 2026-12-03
- NCCL keeps its default channels here again (as in 1.3.x): the common layer's 2-channel rule now needs P076 `rdma_gather` on as well as P001 `rdma_ar`, and this engine's all-gathers run on NCCL (P076 off), so their channels stay NCCL's own. The same sums and bytes; NCCL's memory a rank is 1.3.x's (about 1.5 GiB more than 1.4.0, taken from the KV pool). A `NCCL_MAX_NCHANNELS` already set still wins
- the common layer from `common-1.4.1` to `common-1.4.2` (that rule only)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.0 — 2026-12-03
- memory: NCCL set up 2 channels instead of its default (up to 64) while P001 `rdma_ar` is on — meant for engines whose all-gathers go over RDMA too; this engine's stay on NCCL (P076 `rdma_gather` off), so the rule did not fit it and 1.4.1 takes it back here (NCCL's default channels, as in 1.3.x). The same sums and bytes either way
- fix (server): a streamed reply's first chunk (the role chunk) goes out with the first generated token, as vLLM's, not before the prefill — a client that timed the first chunk read a time to first token of about 0 s; `bench_lite.py` read: a reply whose first token the parser hides gets its first token at its end (the bench's rule); `checks/server_check.py`: the model hook ANSWER_FRAME (default 0, as here)
- fix (build): the engine's build at the start follows every file a compile reads (`patches.def` and other included files, not only `.h` / `.cuh`), so an update that changed only such a file no longer reuses the old objects
- the common layer from `common-1.3.1` to `common-1.4.1`: the kernel library paths this engine runs keep their bits (the libraries checked against `common-1.3.1` without weights — linear, GEMM, index selection, EXL3: 453 cases, at the defaults and with every patch off). New there and not used here: an INT8 g32 linear copy, the EXL3 mcg codebook and K 2 tiles, `weights_done` and the load-memory line (`LoadMem`), the scheduler's hooks for a reply that opens its own blocks (off unless the model's chat sets them)
- development tools: `engine/tests/lib_check.py` (the kernel libraries against a pinned common revision, bit for bit, no weights) and `test_lin_int8.py`; `mem_report.py` fills its slot before the position chunk; the tests' prompts default to the first of `/work/results/ref`, `/work/ref` that exists; `tools/watch.sh` calls a run clean only when both ranks' containers exited 0; timed runs (`agent.sh --gpu`, `tp2.sh`) keep builds off the node
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.3.1 — 2026-12-03
- the common layer's memory field is now MemAvailable for every engine; this one already read it (no change here)

## 1.3.0 — 2026-12-03
- `cluster.weights_on` (new; default `both` = as before): `head` / `worker` keeps the checkpoint's weight files on that node only — the other node reads its half from it over the CX7 link while the engine loads (TCP on the CX7 address, `cluster.weights_port` 29651) and keeps only the small files (config, tokenizer, template). The same bytes land in memory (rank 1's 53.3 GiB compared byte for byte with its own copy); serving is the same. The node with the files keeps what it read in the page cache while the next 16 GiB are read (both ranks load layer by layer and much of what one reads the other reads too), so its disk is read about once and the start takes about as long as with a copy on each node. After loading the reader closes its connections and the node with the files drops their pages; nothing stays busy (idle CPU 0.9 % / 0.4 %)
- measured (Qwen, files on the worker): loading 39 → 40 s on the node that reads over the link and 37 → 38 s on the one with the files; the KV pool 36.5 → 36.2 GiB
- `./start.sh download` fetches onto the node with the files and copies the small files to the other; `check` and the tensor table (made on the node with the files) follow the setting
- the vision tower's weights (read by the server itself) come the same way (`server/wspan.py`); an image answered the same with the files on one node and on both
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag)

## 1.2.3 — 2026-12-02
- fix: `/health` answered 500 right after the start (the memory guard's per-node free memory was NaN until its first reading, which JSON cannot carry); those values are now `null` until measured

## 1.2.2 — 2026-12-02
- fix (start / stop): a rank stopped in the middle of its engine build left the build's lock file (`.work/cache/ext/<module>/lock`), and the next start's build on that node waited for it forever (the ranks then waited for each other at the bootstrap); `./start.sh start` and `./stop.sh` now remove such a lock once the server's container is gone, with one `[build]` line

## 1.2.1 — 2026-12-02
- the 1.2.0 commit carried only the files it added, not the ones it changed (a packaging error in the release, not in the code), so 1.2.0 did not build: 1.2.1 is the release written under 1.2.0 below, nothing else changed

## 1.2.0 — 2026-12-02
- the step on the common frame (core/program, cache, spec): `engine/src/model/model.cc` holds an op table per layer kind (0.1.7's call order); the frame runs the decode graphs in parts (P383), prefill lanes (P260), the caches (QSA position rows, GDN states and verify records, the PLE window) and the MTP rounds, copy rounds and first token (core/spec, the drafter's hooks in mtp.cc); Qwen's own graph capture, input mirrors, lanes, in-step snapshots, KV pool / checkpoints and round loop are gone. No common file is replaced by a Qwen copy any more (`plus.toml` overrides 9 → 0)
- the common weights loader (two new rules: `seg` for the GDN qkv / conv1d pieces, `csf:<rule>` for the NVFP4 compressed scales unpacked at load): each rank's bytes of every tensor are 1.1.0's
- the common communication (one `Comm` and its transport: NCCL bootstrap, all-gathers, the RDMA all-reduce; Qwen's RdmaAR gone), the same bytes; its switches by the common numbers: P077 `ar_pdl`, P079 `ar_staging` (an 8192-row lane's all-reduce in one call), P118 `ar_bf_post`, P119 `ar_host_seq` on; P076 `rdma_gather` off (P2120's selection gather runs beside the lanes' all-reduces and one transport takes one call at a time: NCCL as in 1.1.0), P120 `ar_plan`, P131 `rdma_ce` off; an all-reduce of 1 / 5 / 20 rows 7.17 / 10.47 / 16.99 → 7.37 / 10.37 / 15.92 µs, 8192 rows 1818 → 1789 µs
- the common linears (Qwen's copy and its PDL rule gone), their switches by the common numbers (P061, P114, P115, P165, P670, P671, P772); Qwen's decode PDL order is the common P773 `lin_pdl_async` (on here); P098 `lin12_prefill` off (slower for the MTP head's bf16 prefill projections: fc_hidden 8192 rows 1.27 → 1.47 ms) — every shape bitwise 1.1.0's; the MTP head + GDN / QSA projections at 1 / 20 / 40 rows 528.2 / 581.4 / 613.8 → 523.5 / 571.4 / 609.8 µs
- HC in the common mhc library (`hc_lib`, Qwen's shape as a policy), the NVFP4 W4A16 dequant and packing in the expert library — the same instructions, the same bits
- P900 `tune` (new, on): kernel choices by shape from the model's measured table (`engine/src/model/tune_table.h`, written by `tools/tune.py`: only candidates bitwise equal to the rule's choice, a row only where one measured > 3 % faster twice; other shapes and P900 off keep the rule) — 4 rows here: mtp.shared.down with 4 warps at 1–32 rows (16 rows 7.94 → 5.37 µs) and its prefill tile at 1025–8192 rows (4096 rows 144.7 → 125.2 µs), mtp.qkv's prefill tile at 65–128 rows, mtp.shared.gate_up with 2 warps at 9–16 rows
- names: P075 `ar_lanes` (was `ar_split_attn`) and P260 `pf_lanes` (was `ar_overlap`) — the old names still work in `Q38_PATCHES` and `[patches]`; P806 `last_row_in_chunk` retired (the common server takes no snapshot inside a step) — naming it is an unknown-patch error; new lines P146 `prefix_ckpt`, P672 `side_chain`, P673 `whole_lanes`; 46 patches, 41 on
- the common all-gathers over NCCL (this engine's path, P076 off) keep a grown scratch's old buffer until close (before the fix a captured CUDA graph could replay into freed memory)
- tests: the 0.1.7-API tests are gone (spec_check, snap_check, e2e and the other comparisons with the reference dumps); the golden script and step_trace use iface 1; test_comm.cu builds (the common Comm)
- the same output: the engine's golden stages are bitwise 0.1.7's (15 of 15); the same speed (drafting rounds at 8K, two runs each: c=1 33.82 / 33.88 → 34.05 / 33.66 ms, c=4 56.01 / 58.74 → 55.75 / 55.67 ms; a 16,384-row prefill chunk 3176.1 → 3175.0 ms); a server session passed (chat, thinking, tools, images, video, prefix reuse 99.6 %)
- tools: patch_screen also measures verify steps at 128K (W4), 8192-row chunks at 128K (W5) and drafting rounds of 1 / 4 sequences (W6); `tools/tp2.sh` removes a stopped build's or run's containers on both nodes; step_prof's group profile (`--steps`, `--verify`, `--prefill-at`, `--nsys`)
- image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.0 — 2026-12-02
- kernels moved into the common layer's library (`engine/src/kernels/`: delta): one skeleton per family with this engine's policies (accumulation order, rounding, split rules) as constants — the same kernels and the same bits; each family was compared bit for bit with the old kernel on random inputs and timed (no slowdown)
- the same output: patch_check's golden stages are bitwise 1.0.0's (15 of 15)
- patch numbers follow one list across the engines of this family (common 1–999, formats 1000s, blocks 2000s, drafters 3000s, model-only 4000s); every patch keeps its name — `Q38_PATCHES` and settings are unchanged — and `patches.def` notes the old number (`was P…`); `route_fast` is now `route_cta48` (the old name is still accepted)
- tools: `engine/tests/patch_screen.py` measures every runtime patch once against the defaults in one load (A/B/A, a re-measure for any change beyond the noise, the output compared bit for bit) and reports it — it writes no defaults

## 1.0.0 — 2026-12-02
- the engine and server on a common layer shared, file for file, with the other GB10 engines of this family: a fixed engine interface (iface 1, docs/iface.md — the binding makes 0.1.7's engine calls for each kind of step: the same kernels for prompt chunks, decode and verify steps, MTP drafts and copy rounds), the common server (main, scheduler, KV guard, HTTP front, chat front, settings, control, command link, copy matcher, bench_lite), `checks/server_check.py` and the development tools in place of 0.1.7's own; the model's part in `server/model.py`, `server/chat_model.py` (0.1.7's chat kept whole as `server/qwen_chat.py` behind the common chat front: the same template render, tokens, `plain_specials` and parser), `server/media.py` (images and video, the vision tower's slices) and `serve.model.toml`; Qwen's own transport, weight loader and linear kernels stay (`plus.toml` overrides)
- the same output: the engine's golden stages are bitwise 0.1.7's (15 of 15: long prefill chunks, decode logits and tokens, a 5-row and a mixed step, MTP rounds, sampled tokens, batched rounds, copy rounds), and a server session passed (smoke, tools, thinking, the same text alone / at once / again for sampled and greedy requests, prefix reuse ≥ 99.6 %, an image read back); without a GPU, the prompt tokens of 39 request forms (images included, `plain_specials` on and off) and the parsed output of 25 replies (streamed and not, stopped and cut off) are 0.1.7's
- names unchanged: `Q38_*` variables, containers `qwen38-tp2-plus`, image `qwen38-plus:a05bc74a` (the same Dockerfile, so the same tag), `owned_by` `qwen38-engine`, every 0.1.7 `/metrics` name with its labels; `plus.toml` (new) holds them. The first start compiles the engine again and makes the tensor table again (its stamp's format changed; the same table)
- settings: `serve.toml` holds the common settings, `serve.model.toml` Qwen's defaults (all 0.1.7's) and its own sections (`[model]`, `[vision]`); new names `decode.drafts` (was `server.draft_depth`) and `patches.kv_pool` (was `server.kv_pool`: P125, a server switch) — the old names still work in `serve.local.toml`, as `Q38_SERVER_DRAFT_DEPTH` / `Q38_SERVER_KV_POOL` and with `--set`, so a 0.1.7 `serve.local.toml` works unchanged; new common keys `[cluster]` `world` (2), `nodes`, `node_addrs`, `proxy_cpu`, `server.checkpoint_every` (8,192), `server.prefill_marks` (false) and `decode.draft` (true; this release is checked with the MTP drafts only); `decode.verify_ms` / `draft_ms` do nothing here (no P230)
- prefix checkpoints by the common rule, all in the one pool the slots share (`server.checkpoints` 128 in all, as before; least recently used out, never a slot's newest; no buffer of a slot's own any more): before a prompt's last row (0.1.7: a slot's own buffer before its last two tokens), at the start of its last message, 1,024 tokens before its end and after a prefill chunk every `server.checkpoint_every` tokens past the slot's last one (0.1.7: at the last chunk boundary); a restore takes the longest one below the common prefix, as before
- tool_choice forcing: the call's opening tokens run in one step after the reply's last token and the drafts start from that step's last row (0.1.7: the last token replaced, the rest run as forced tokens) — the same forced text
- images and video: a request with media takes its slot before its embeddings are ready; the vision tower runs in 0.25 s slices between the rounds (the other replies keep flowing) and the request's first prompt chunk with media rows finishes what is left; `/tokenize` of a prompt with media runs the tower too (its embeddings go into the cache, `vision.cache_mb`)
- sampled replies: a seed gives the same text again, but not necessarily 0.1.7's text (the same distribution: the rounds' drafts and verify counts follow the paths above); copy rounds also run while thinking is under a budget or the loop guard (a round stops at the first token the server could force; lossless)
- `/metrics`: every 0.1.7 name, and 16 of the common server's (decode steps and their ms, KV-pool-full ends / throws, drafter rounds by verify rows with the engine's ms, draft positions per slot); `q38_round_*`'s `k` label is now the most drafts a sequence verified in that round (0.1.7: the request's depth; at the defaults both are usually 4)
- room for a reply: `max_tokens` is cut to the context less the prompt (0.1.7 kept 2 × the draft depth more back); `/v1/models`' `max_model_len` is `server.context` or what the whole KV pool holds, whichever is less
- requests: `reasoning_effort` `no_think` turns thinking off (as `none`), and so does `chat_template_kwargs.enable_thinking` sent as the string `"false"` (0.1.7: on); stop strings are matched in the reasoning and in the content after the parser (0.1.7: in the text before it)
- logs: the `[req]` line has no tokens-a-round or depth items; the banner says "4 drafts a round"; the engine's patch line lists P125 kv_pool
- start: the memory check (MemAvailable less the engine's ~64.6 GiB and `server.memory_free_gib` must hold one prefill chunk's caches) runs with the KV pool too (0.1.7: only without it) — at the defaults ~80 GiB available on each node
- `./start.sh check` has no line for the vision tower's port (`cluster.nccl_port` + 2, still used); the launcher no longer passes `Q38_DRAFT_LM` or `Q38_TEST_KV_NOGROW` into the containers
- tools: `server/bench_lite.py` is the common one (decode steps by batch size; every name 0.1.7's bench_lite read is still in `/metrics`); `server/memwatch.py` is the common `server/kvguard.py` (the watch still reads MemAvailable: `server/model.py` MEM_FIELD) and `server/check_sched.py` is gone; the development tools are the common ones (`tools/site.local.sh` in the common format, `tools/site.local.sh.example`)
- the common layer runs more than two nodes as a ring (one RDMA ring transport for every collective, `cluster.world` > 2, `tools/tpn.sh`); Qwen's engine is built for two (`server/model.py` WORLDS = (2,)), `./start.sh check` says so for another world, and the two-node path is unchanged

## 0.1.7 — 2026-12-02
- KV pool: a prompt going on from a checkpoint below caches another slot still shares is let in only when the pool has room for the chunks it must map again (it counted only the copies); when such a checkpoint or a shared prefix cannot be taken after all, reading the prompt from its start asks for its room again (or waits) instead of going ahead.
- KV pool: two prefix checkpoints taken in the same prefill chunk each get their own room (both were checked against the same free chunks: with room for one, the request ended with "the server's cache memory is full").
- KV pool: a reply's reservation always covers what the engine maps — a forced tool call's tokens and the drafts after them, a round whose sequences verify different draft counts, and a prompt that only just fits the pool (its reservation was cut by up to 1,024 tokens below what it maps).
- The pool size both ranks agree on is gathered after its host copy has landed (one stream; was a race only at start).
- Start: rank 0 waits for rank 1's NCCL bootstrap up to `Q38_BOOT_TIMEOUT_S` (900 s) and its RDMA link up to 300 s, then stops instead of waiting forever.
- The engine module is rebuilt when a source's content changes (sha256 of every input kept beside the module), not only when a file is newer than the module.

## 0.1.6 — 2026-12-01
- Decode rounds (P201 step_graph, P380 dec_pdl, P383 graph_split, on by default): the verify step and the MTP head passes run from CUDA graphs (one per shape, the verify graph in two parts so its launch hides under the GPU), their host inputs go as one copy per array and a round's per-sequence copies as one kernel (was ~200 small copies a round), a round waits on the host only for the accept and the drafts, and the step's remaining plain launches (decode linears, GDN core, small all-reduces, the head's small kernels) start as programmatic dependents — a round at 8K, depth 4: 35.8 → 33.6 ms alone, 59.1 → 57.9 ms four at once; the same output, bit for bit.
- Long prompts read faster: at long context each node runs the QSA indexer (the top-512 block selection) for half of a prefill call's rows and the two halves' block lists are exchanged (P024, calls of ≥ 1,024 rows from position 65,536); the same output bits — a 16,384-row chunk at 512K 3,607 → 3,445 ms (−4.5 %), at 128K 3,296 → 3,277 ms.
- Measured, not taken: the logits all-gathers over RDMA (base P076's row-piece gather ported, bitwise): round B 1 33.0 → 33.1 ms, B 4 56.5 → 56.6 — since P019 sends only sparse logit records, the gathers are 0.5–10 KB and NCCL's call latency was all there was to save

## 0.1.5 — 2026-12-01
- Settings the engine would stop on are refused at start: `server.slots × (server.draft_depth + 1)` over 128 verify rows, `server.slots` over 16, or `draft_depth` outside 1 … 15.
- Up to 16 slots at the default draft depth 4 (was 12; the default stays 8): a round's verify step takes up to 128 rows (was 64) — above 64 it runs the prefill kernels, every sequence's logits bitwise as verified alone; the logits buffers take ~0.18 GiB more on each node (the KV pool that much less).
- A long prompt or a large body no longer pauses the other streams: body parsing, template rendering and tokenization run in a worker thread, in arrival order.
- `./stop.sh` also checks for a leftover server process, listening ports, `/dev/shm` files, RDMA queue pairs and checkpoint pages in the page cache (dropped if found), reported in one line.
- Memory watch: while either node's MemAvailable is below `server.memory_floor_gib` (4), new requests wait (running ones go on); `/health` shows both nodes' memory and the KV pool.
- `/metrics`: KV pool chunks (total, used, promised), MemAvailable per node, and accepted / verified drafts per draft position (vLLM's `spec_decode_num_accepted_tokens_per_pos`).
- `server.decode_chunk` (0 = off, as before): while replies are being written, a long prompt is read in pieces of that many rows (≥ 512) with a reply round between two, so the replies no longer stall for a whole 16,384-row chunk (~3.3 s); the same output, the same checkpoints.
- A prefix checkpoint taken when all checkpoint buffers are in use is saved over the oldest one in its memory (no stream wait, no unmap and map again); the same output.
- Copy rounds (P168, `decode.copy`, on by default): a request decoding alone whose reply repeats text of its history (a file rewritten with an edit, code echoed back) verifies up to 16 tokens of that text's continuation in one round instead of the MTP drafts, every row drawn as plain decoding draws it — greedy replies keep their tokens; sampled ones keep their distribution (a seed gives the same text again; alone and in a batch may differ); `/metrics` counts them (vLLM's speculative counters and `q38_copy_*`).
- Public documents added: `LICENSE` (Apache-2.0), `NOTICE`, `AGENTS.md` (the install procedure for an AI agent) and `docs/design.md` (how the engine computes the model); `tools/check_public.sh` takes the allowed author address from `git config user.email`.

## 0.1.4 — 2026-11-29
- A request that sends no `max_tokens` writes at most `server.max_tokens` (131,072 by default; 0 = all the room left, as before); a request's own value still wins.

## 0.1.3 — 2026-11-24
- The image is named `qwen38-plus` (was `qwen38-engine/dev`) and built from `docker/Dockerfile` (was `docker/dev.Dockerfile`); what is in it is unchanged.

## 0.1.2 — 2026-11-17
- Logs no longer pile up: a run's saved logs (and its per-request timing lines) are removed after 7 days, and a running server's log holds at most 2 × 50 MB.

## 0.1.1 — 2026-11-16
- Faster start: weights load on several threads (long reads in 8 MiB pieces, a layer's experts in parallel) — ~100–150 s → ~40 s a rank, the same bytes on the GPU.
- Prefix cache shared between requests: the same text sent several times at once reuses one cached copy instead of cold reads.
- Cache reuse only where the MTP head's cache holds the prompt's next token: a continued turn gives the same output as a cold read.
- The worker runs the head's image (built once on the head, copied over), so both ranks run the very same image.

## 0.1.0 — 2026-11-14
- First release: two-node (TP2) C++/CUDA engine for Qwen3.8-Flash-Next with an OpenAI-compatible server.
