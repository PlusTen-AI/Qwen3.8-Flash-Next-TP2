# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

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
