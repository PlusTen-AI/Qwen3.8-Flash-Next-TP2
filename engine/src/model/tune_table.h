// tune_table.h — Qwen3.8-Flash-Next: P900 tune's table (core/tune.h), read by the build. The calls below are this model's
// linear calls a rank makes (TP2) that a library family chooses for (P004 tile at M > 64, P115 / P165 warps of the
// bf16 decode linear); tools/tune.py measures their same-bit candidates on one GPU with random weights and rewrites the
// rows after its mark (edit the calls only).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_CALL("qsa.qkv", lin, mxfp8, "7296", 2560, bf16, "pf", none, 0)
PLUS_TUNE_CALL("qsa.o / gdn.out", lin, mxfp8, "2560", 3072, bf16, "pf", none, 0)
PLUS_TUNE_CALL("gdn.qkvz", lin, mxfp8, "8192", 2560, bf16, "pf", none, 0)
PLUS_TUNE_CALL("mtp.fc", lin, bf16, "2560", 2560, bf16, "dec pf", dec, 0)
PLUS_TUNE_CALL("mtp.qkv", lin, bf16, "7296", 2560, bf16, "pf", dec, 0)
PLUS_TUNE_CALL("mtp.o", lin, bf16, "2560", 3072, bf16, "dec pf", dec, 0)
PLUS_TUNE_CALL("mtp.shared.gate_up", lin, bf16, "640", 2560, bf16, "dec", dec, 0)
PLUS_TUNE_CALL("mtp.shared.down", lin, bf16, "2560", 320, bf16, "dec pf", dec, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)
PLUS_TUNE(1, 0, 7296, 2560, 0, 65, 128, 0)
PLUS_TUNE(0, 3, 640, 2560, 0, 9, 16, 2)
PLUS_TUNE(0, 3, 2560, 320, 0, 1, 32, 4)
PLUS_TUNE(1, 0, 2560, 320, 0, 1025, 8192, 1)
