// loop.cc — the loop adapter's loader (loop.h; docs/loop.md). The reference's folds (jasontitus/loopedqwen-next @
// 8288d80, vllm_looped_qwen4_exp): v3 names (modeling_looped_qwen4_exp.py:117-180), entry / mixer gates (layers.py:86-112,
// 149-176: g = (base + pass[p_idx]) + rem[rem_idx], tanh on the entry's g_state only — delta_rms_match off), norm
// weights 1 + (w − 1) (fp32), LoRA B_eff = B · (((1 + pass_delta[p_idx]) + rem_delta[rem_idx]) · α/r) → bf16, A → bf16
// (layers.py:191-278), slots clamped to min(rows − 1, T_max − 2) (layers.py:21-30). TP slices as the base weights
// (tools/tp_plan.py): col targets' B rows (in_proj_qkv by its segments 2048 ‖ 2048 ‖ 6144), row targets' A columns.
#include "model/loop.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <unordered_map>

#include "core/comm.h"
#include "core/log.h"
#include "core/names.h"

namespace q38 {

namespace {
const std::string kLP = "model.language_model.layers.";
constexpr int kCore0 = 16, kCore1 = 32, kCoda = 8, kR = kLoraR, kE = kLoopR, kX4 = kStreams * kHidden;

// ---- a small JSON reader: the safetensors header and the adapter's .json ---------------------------------------------
struct J {
  enum T { kNull, kBool, kNum, kStr, kArr, kObj } t = kNull;
  double n = 0;
  bool b = false;
  std::string s;
  std::vector<J> a;
  std::vector<std::pair<std::string, J>> o;
  const J* get(const std::string& k) const {
    for (const auto& kv : o)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
};
struct JP {
  const char *p, *b, *e;
  std::string what;
  [[noreturn]] void bad() { qlog::fail("loop", "%s: not JSON at byte %ld", what.c_str(), long(p - b)); }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
  }
  std::string str() {
    if (p >= e || *p != '"') bad();
    std::string s;
    for (p++; p < e && *p != '"'; p++) {
      if (*p != '\\') {
        s += *p;
        continue;
      }
      if (++p >= e) bad();
      switch (*p) {
        case 'n': s += '\n'; break;
        case 't': s += '\t'; break;
        case 'r': s += '\r'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'u': s += '?', p += 4; break;  // (no name here needs it)
        default: s += *p;
      }
    }
    if (p >= e) bad();
    p++;
    return s;
  }
  J val() {
    ws();
    if (p >= e) bad();
    J v;
    if (*p == '{') {
      v.t = J::kObj, p++;
      ws();
      if (p < e && *p == '}') return p++, v;
      for (;;) {
        ws();
        std::string k = str();
        ws();
        if (p >= e || *p != ':') bad();
        p++;
        v.o.emplace_back(std::move(k), val());
        ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == '}') return p++, v;
        bad();
      }
    }
    if (*p == '[') {
      v.t = J::kArr, p++;
      ws();
      if (p < e && *p == ']') return p++, v;
      for (;;) {
        v.a.push_back(val());
        ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == ']') return p++, v;
        bad();
      }
    }
    if (*p == '"') return v.t = J::kStr, v.s = str(), v;
    if (!std::strncmp(p, "true", 4)) return p += 4, v.t = J::kBool, v.b = true, v;
    if (!std::strncmp(p, "false", 5)) return p += 5, v.t = J::kBool, v;
    if (!std::strncmp(p, "null", 4)) return p += 4, v;
    char* q = nullptr;
    v.n = std::strtod(p, &q);
    if (q == p) bad();
    p = q, v.t = J::kNum;
    return v;
  }
};
J parse(const std::string& text, const std::string& what) {
  JP jp{text.data(), text.data(), text.data() + text.size(), what};
  J v = jp.val();
  return v;
}

// ---- the adapter's tensors -------------------------------------------------------------------------------------------
struct St {
  struct Ten {
    std::vector<int64_t> shape;
    uint64_t lo = 0, hi = 0;
  };
  std::string path;
  std::vector<uint8_t> file;  // the whole file; the tensors' bytes from `base` (8 + the header's length)
  uint64_t base = 0;
  std::unordered_map<std::string, Ten> t;
  std::vector<float> get(const std::string& name, const std::vector<int64_t>& shape) const {
    auto it = t.find(name);
    if (it == t.end()) qlog::fail("loop", "%s: no tensor %s", path.c_str(), name.c_str());
    if (it->second.shape != shape) qlog::fail("loop", "%s: %s has another shape", path.c_str(), name.c_str());
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    if (it->second.hi - it->second.lo != n * 4 || base + it->second.hi > file.size())
      qlog::fail("loop", "%s: %s: bad extent", path.c_str(), name.c_str());
    std::vector<float> v(n);
    std::memcpy(v.data(), file.data() + base + it->second.lo, n * 4);
    return v;
  }
};

// ---- where the files are read (docs/loop.md §TP2) --------------------------------------------------------------------
// The adapter sits in the checkpoint folder, so it follows cluster.weights_on as the checkpoint does: a rank with the
// checkpoint reads its own copy (weights_on "both": each rank; the tests: no XX_WEIGHTS_* set); with "head" / "worker"
// (the launcher sets XX_WEIGHTS_SERVE on the rank with the files, XX_WEIGHTS_FROM on the other) only the rank with the
// files reads them and both ranks take the bytes from an all-gather at init (a byte copy: the same bytes on both) — the
// rank without them never opens the path. Both ranks call this in the same order (the switch is the pair's).
std::vector<uint8_t> read_file(const std::string& path, bool must) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (must) qlog::fail("loop", "cannot open %s", path.c_str());
    return {};
  }
  std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (f.bad()) qlog::fail("loop", "%s: read failed", path.c_str());
  return b;
}
std::vector<uint8_t> adapter_file(const std::string& path, int rank, Comm& c, cudaStream_t s) {
  const char* sv = std::getenv(PLUS_ENV("WEIGHTS_SERVE"));
  const char* fr = std::getenv(PLUS_ENV("WEIGHTS_FROM"));
  const bool here = sv && *sv;
  if (!here && !(fr && *fr)) return read_file(path, true);
  const int h = here ? rank : 1 - rank;  // the rank with the checkpoint (TP2)
  std::vector<uint8_t> b = here ? read_file(path, false) : std::vector<uint8_t>();
  constexpr size_t kChunk = size_t(32) << 20;  // bytes an all-gather (send | recv × 2 on the device: 96 MiB, freed)
  uint8_t* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, 3 * kChunk));
  CUDA_CHECK(cudaMemsetAsync(d, 0, kChunk, s));
  auto gather = [&](size_t m) {  // d[0, m) of each rank → d + kChunk + r·m (m a multiple of 16)
    c.all_gather_f32(reinterpret_cast<const float*>(d), reinterpret_cast<float*>(d + kChunk), m / 4, s);
  };
  // the size first, as two 24-bit halves (exact in fp32); 0 = not there on the rank with the checkpoint
  const uint64_t n = b.size();
  const float sz[4] = {float(n >> 24), float(n & 0xffffff), 0.f, 0.f};
  float hs[8];
  CUDA_CHECK(cudaMemcpyAsync(d, sz, 16, cudaMemcpyHostToDevice, s));
  gather(16);
  CUDA_CHECK(cudaMemcpyAsync(hs, d + kChunk, 32, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  const uint64_t N = (uint64_t(hs[4 * h]) << 24) | uint64_t(hs[4 * h + 1]);
  if (N == 0) {
    cudaFree(d);
    qlog::fail("loop", "%s: missing or empty on rank %d — the rank with the checkpoint (cluster.weights_on)",
               path.c_str(), h);
  }
  if (!here) b.resize(N);
  for (uint64_t o = 0; o < N; o += kChunk) {
    const size_t m = size_t(std::min<uint64_t>(kChunk, N - o)), mp = (m + 15) & ~size_t(15);
    if (here) CUDA_CHECK(cudaMemcpyAsync(d, b.data() + o, m, cudaMemcpyHostToDevice, s));
    gather(mp);
    if (!here) CUDA_CHECK(cudaMemcpyAsync(b.data() + o, d + kChunk + size_t(h) * mp, m, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  CUDA_CHECK(cudaFree(d));
  return b;
}

St parse_st(const std::string& path, std::vector<uint8_t> file) {
  St st;
  st.path = path;
  uint64_t n = 0;
  if (file.size() >= 8) std::memcpy(&n, file.data(), 8);
  if (n == 0 || n > (64u << 20)) qlog::fail("loop", "%s: not a safetensors file", path.c_str());
  if (file.size() < 8 + n) qlog::fail("loop", "%s: short file", path.c_str());
  const std::string hdr(reinterpret_cast<const char*>(file.data()) + 8, n);
  st.base = 8 + n;
  st.file = std::move(file);
  const J h = parse(hdr, path + " header");
  for (const auto& kv : h.o) {
    if (kv.first == "__metadata__") continue;
    const J *dt = kv.second.get("dtype"), *sh = kv.second.get("shape"), *of = kv.second.get("data_offsets");
    if (!dt || !sh || !of || of->a.size() != 2) qlog::fail("loop", "%s: tensor %s", path.c_str(), kv.first.c_str());
    if (dt->s != "F32") qlog::fail("loop", "%s: %s is %s (the adapter is FP32)", path.c_str(), kv.first.c_str(), dt->s.c_str());
    St::Ten t;
    for (const J& d : sh->a) t.shape.push_back(int64_t(d.n));
    t.lo = uint64_t(of->a[0].n), t.hi = uint64_t(of->a[1].n);
    st.t[kv.first] = t;
  }
  return st;
}

uint16_t bfbits(float x) {  // fp32 → bf16, round to nearest even (torch's .to(bfloat16))
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu)) return uint16_t((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

// ---- the device arena (one allocation) --------------------------------------------------------------------------------
struct Arena {
  std::vector<uint8_t> h;
  size_t put(const void* p, size_t n) {
    const size_t o = (h.size() + 255) & ~size_t(255);
    h.resize(o + n);
    std::memcpy(h.data() + o, p, n);
    return o;
  }
  size_t bf(const std::vector<uint16_t>& v) { return put(v.data(), v.size() * 2); }
  size_t f32(const std::vector<float>& v) { return put(v.data(), v.size() * 4); }
};

// this rank's rows of a [N][…] array split by segments (each segment halved); segs {} = all rows (replicated)
std::vector<int> my_rows(int N, const std::vector<int>& segs, int rank) {
  std::vector<int> r;
  if (segs.empty()) {
    for (int i = 0; i < N; i++) r.push_back(i);
    return r;
  }
  int off = 0;
  for (int n : segs) {
    for (int i = rank * n / 2; i < (rank + 1) * n / 2; i++) r.push_back(off + i);
    off += n;
  }
  if (off != N) qlog::fail("loop", "segments %d ≠ %d rows", off, N);
  return r;
}

struct Folder {
  const St& st;
  Arena& ar;
  int rank;
  float scale;     // α / r
  int cap;         // the slot clamp: min(rows − 1, T_max − 2)
  int pi = 0, ri = 0;  // this pass's (p_idx, rem_idx), clamped; pass < 0: no gate (the coda)
  bool gated = false;
  std::vector<float> gate(const std::string& pfx) const {
    std::vector<float> g(kR, 1.f);
    if (!gated) return g;
    const auto pd = st.get(pfx + ".pass_delta", {7, kR}), rd = st.get(pfx + ".rem_delta", {7, kR});
    for (int j = 0; j < kR; j++) g[j] = (1.f + pd[size_t(pi) * kR + j]) + rd[size_t(ri) * kR + j];
    return g;
  }
  // B_eff [N][16] of `pfx` (its lora_b [N][16]), this rank's rows → arena offset
  size_t b(const std::string& pfx, int N, const std::vector<int>& segs) const {
    const auto B = st.get(pfx + ".lora_b", {N, kR});
    const auto g = gate(pfx);
    float gs[kR];
    for (int j = 0; j < kR; j++) gs[j] = g[j] * scale;
    std::vector<uint16_t> out;
    for (int r : my_rows(N, segs, rank))
      for (int j = 0; j < kR; j++) out.push_back(bfbits(B[size_t(r) * kR + j] * gs[j]));
    return ar.bf(out);
  }
  // lora_a [16][K] of each target, this rank's columns (row split: [rank·K/2, +K/2)), stacked → arena offset
  size_t a(const std::vector<std::string>& pfx, int K, bool rowsplit) const {
    std::vector<uint16_t> out;
    const int k0 = rowsplit ? rank * K / 2 : 0, k1 = rowsplit ? k0 + K / 2 : K;
    for (const auto& p : pfx) {
      const auto A = st.get(p + ".lora_a", {kR, K});
      for (int j = 0; j < kR; j++)
        for (int k = k0; k < k1; k++) out.push_back(bfbits(A[size_t(j) * K + k]));
    }
    return ar.bf(out);
  }
};

constexpr size_t kNone = ~size_t(0);
struct LoraOff {
  size_t a_attn = kNone, b_qkv = kNone, b_z = kNone, b_b = kNone, b_a = kNone, b_q = kNone, b_k = kNone, b_v = kNone;
  size_t a_o = kNone, b_o = kNone, a_mlp = kNone, b_r = kNone, b_g = kNone, b_u = kNone, a_dn = kNone, b_dn = kNone;
};
LoraOff fold_layer(const Folder& f, const std::string& p, bool qsa) {
  LoraOff o;
  if (qsa) {
    const std::string s = p + "self_attn.";
    o.a_attn = f.a({s + "q_proj", s + "k_proj", s + "v_proj"}, kHidden, false);
    o.b_q = f.b(s + "q_proj", 12288, {12288});
    o.b_k = f.b(s + "k_proj", 512, {512});
    o.b_v = f.b(s + "v_proj", 512, {512});
    o.a_o = f.a({s + "o_proj"}, 6144, true);
    o.b_o = f.b(s + "o_proj", kHidden, {});
  } else {
    const std::string s = p + "linear_attn.";
    o.a_attn = f.a({s + "in_proj_qkv", s + "in_proj_z", s + "in_proj_b", s + "in_proj_a"}, kHidden, false);
    o.b_qkv = f.b(s + "in_proj_qkv", 10240, {2048, 2048, 6144});
    o.b_z = f.b(s + "in_proj_z", 6144, {6144});
    o.b_b = f.b(s + "in_proj_b", 48, {48});
    o.b_a = f.b(s + "in_proj_a", 48, {48});
    o.a_o = f.a({s + "out_proj"}, 6144, true);
    o.b_o = f.b(s + "out_proj", kHidden, {});
  }
  const std::string m = p + "mlp.";
  o.a_mlp = f.a({m + "gate", m + "shared_expert.gate_proj", m + "shared_expert.up_proj"}, kHidden, false);
  o.b_r = f.b(m + "gate", kExperts, {});
  o.b_g = f.b(m + "shared_expert.gate_proj", 640, {640});
  o.b_u = f.b(m + "shared_expert.up_proj", 640, {640});
  o.a_dn = f.a({m + "shared_expert.down_proj"}, 640, true);
  o.b_dn = f.b(m + "shared_expert.down_proj", kHidden, {});
  return o;
}

std::vector<float> one_plus(const std::vector<float>& w) {  // v3 stores w; the reference keeps w − 1, then 1 + that
  std::vector<float> o(w.size());
  for (size_t i = 0; i < w.size(); i++) o[i] = 1.f + (w[i] - 1.f);
  return o;
}
std::vector<float> gsum(const St& st, const std::string& base, const std::string& pass, const std::string& rem, int pi,
                        int ri) {
  auto g = st.get(base, {kX4});
  const auto p = st.get(pass, {7, kX4}), r = st.get(rem, {7, kX4});
  for (int i = 0; i < kX4; i++) g[i] = (g[i] + p[size_t(pi) * kX4 + i]) + r[size_t(ri) * kX4 + i];
  return g;
}

double num(const J* lc, const char* k, double def) {
  const J* v = lc ? lc->get(k) : nullptr;
  return v && v->t == J::kNum ? v->n : def;
}

// e4m3 byte · 2^(s − 127) as a float (exact; the base's MXFP8 dequant)
float e4m3(uint8_t b, int s) {
  const int e = (b >> 3) & 15, m = b & 7;
  float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
  if ((b & 0x7f) == 0x7f) qlog::fail("loop", "shared down: e4m3 NaN");
  return std::ldexp((b & 0x80) ? -v : v, s - 127);
}
}  // namespace

LoopW* loop_load(const std::string& path, int T, int rank, const Weights& W, Comm& comm, cudaStream_t s) {
  if (T < 2 || T > 8) qlog::fail("loop", "passes %d (2 … 8)", T);
  // the .json beside it: the release's v3 loop_config (read where the checkpoint is: adapter_file)
  std::string js = path;
  {
    const size_t d = js.rfind('.');
    js = (d == std::string::npos ? js : js.substr(0, d)) + ".json";
  }
  const auto jb = adapter_file(js, rank, comm, s);
  const std::string jtext(jb.begin(), jb.end());
  const J meta = parse(jtext, js);
  const J* lc = meta.get("loop_config");
  if (!lc) qlog::fail("loop", "%s: no loop_config", js.c_str());
  auto want = [&](const char* k, double v) {
    if (num(lc, k, v) != v) qlog::fail("loop", "%s: loop_config %s = %g (this engine runs %g)", js.c_str(), k, num(lc, k, v), v);
  };
  want("core_start", kCore0), want("core_end", kCore1), want("hc_count", kStreams), want("hidden_size", kHidden);
  want("entry_rank", kE), want("mixer_rank", kE), want("lora_rank", kR), want("coda_lora_rank", kR);
  want("coda_lora_layers", kCoda), want("router_lora_rank", kR), want("loop_cd_omega", 0.0);
  for (const char* k : {"mode", "mixer_source", "s_hat_mode"}) {
    const J* v = lc->get(k);
    const std::string ok = !std::strcmp(k, "mode") ? "gated_workspace" : !std::strcmp(k, "mixer_source") ? "core_exit" : "mul_ref_rms";
    if (v && v->s != ok) qlog::fail("loop", "%s: loop_config %s = %s (this engine runs %s)", js.c_str(), k, v->s.c_str(), ok.c_str());
  }
  for (const char* k : {"delta_rms_match", "control_t1"})
    if (const J* v = lc->get(k); v && v->b) qlog::fail("loop", "%s: loop_config %s true (not built)", js.c_str(), k);
  if (const J* v = lc->get("per_pass_conditioning"); v && !v->b) qlog::fail("loop", "%s: per_pass_conditioning false", js.c_str());
  const int maxp = int(num(lc, "max_passes", 8));
  if (T > maxp) qlog::fail("loop", "passes %d > the adapter's max_passes %d", T, maxp);
  const double alpha = num(lc, "lora_alpha", 32.0);
  // max_trained_passes: loop_config's, else T_max (top level or loop_config), else max_passes + 1 (modeling:235-239)
  int mtp = int(num(lc, "max_trained_passes", -1));
  if (mtp < 0) mtp = int(num(&meta, "T_max", num(lc, "T_max", maxp + 1)));
  const int cap = std::min(7 - 1, std::max(0, mtp - 2));

  const St st = parse_st(path, adapter_file(path, rank, comm, s));
  Arena ar;
  LoopW* w = new LoopW;
  w->T = T;
  Folder f{st, ar, rank, float(alpha / kR), cap};
  // entries and mixers: the matrices once, the gates per pass
  const size_t ea = ar.f32(st.get("workspace_entry.entry_a", {kE, 2 * kX4}));
  const size_t eb = ar.f32(st.get("workspace_entry.entry_b", {kX4, kE}));
  const size_t ens = ar.f32(one_plus(st.get("workspace_entry.norm_s.weight", {kX4})));
  const size_t ena = ar.f32(one_plus(st.get("workspace_entry.norm_a.weight", {kX4})));
  size_t ma[16], mb[16], mn[16];
  for (int k = 0; k < 16; k++) {
    const std::string p = "core_steps." + std::to_string(k) + ".mixer.";
    ma[k] = ar.f32(st.get(p + "mix_a", {kE, kX4}));
    mb[k] = ar.f32(st.get(p + "mix_b", {kX4, kE}));
    mn[k] = ar.f32(one_plus(st.get(p + "norm.weight", {kX4})));
  }
  struct PassOff {
    size_t gs, gm, g[16], dk[16];
    LoraOff lo[16];
  };
  std::vector<PassOff> po(T - 1);
  auto clampi = [&](int i) { return std::max(0, std::min(i, cap)); };
  for (int p = 1; p < T; p++) {
    PassOff& o = po[p - 1];
    const int pi = clampi(p - 1), ri = clampi(T - 1 - p);
    auto gs = gsum(st, "workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", pi, ri);
    for (float& x : gs) x = std::tanh(x);
    o.gs = ar.f32(gs);
    o.gm = ar.f32(gsum(st, "workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", pi, ri));
    Folder fp = f;
    fp.pi = pi, fp.ri = ri, fp.gated = true;
    for (int k = 0; k < 16; k++) {
      const std::string m = "core_steps." + std::to_string(k) + ".mixer.";
      o.g[k] = ar.f32(gsum(st, m + "gamma", m + "gamma_pass", m + "gamma_rem", pi, ri));
      o.dk[k] = ar.f32(gsum(st, m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", pi, ri));
      o.lo[k] = fold_layer(fp, "core_steps." + std::to_string(k) + ".layer.", is_qsa_layer(kCore0 + k));
    }
  }
  LoraOff co[kCoda];
  for (int j = 0; j < kCoda; j++) co[j] = fold_layer(f, "coda." + std::to_string(j) + ".", is_qsa_layer(kCore1 + j));
  // the device copy
  w->arena_bytes = ar.h.size();
  CUDA_CHECK(cudaMalloc(&w->arena, w->arena_bytes));
  CUDA_CHECK(cudaMemcpy(w->arena, ar.h.data(), w->arena_bytes, cudaMemcpyHostToDevice));
  auto F = [&](size_t o) { return reinterpret_cast<const float*>(w->arena + o); };
  auto B = [&](size_t o) { return o == kNone ? nullptr : reinterpret_cast<const bf16*>(w->arena + o); };

  // the shared experts of layers 16 … 39 (the passes' and the coda's): gate ‖ up MXFP8 as stored, down bf16 (exact)
  const int nsh = kCore1 + kCoda - kCore0;
  w->sh_gu.resize(nsh), w->sh_dn.resize(nsh), w->sg.resize(nsh);
  for (int i = 0; i < nsh; i++) {
    const std::string p = kLP + std::to_string(kCore0 + i) + ".mlp.";
    w->sh_gu[i] = lin_upload(W, {p + "shared_expert.gate_proj.weight", p + "shared_expert.up_proj.weight"});
    std::vector<int64_t> sw, ss;
    const auto wd = W.slice(p + "shared_expert.down_proj.weight", &sw);
    const auto sd = W.slice(p + "shared_expert.down_proj.weight_scale", &ss);
    if (sw != std::vector<int64_t>{kHidden, 320} || ss != std::vector<int64_t>{kHidden, 10})
      qlog::fail("loop", "%s shared_expert.down_proj: this rank's slice is not [2560, 320] e4m3 + [2560, 10]", p.c_str());
    std::vector<uint16_t> dn(size_t(kHidden) * 320);
    for (int r = 0; r < kHidden; r++)
      for (int k = 0; k < 320; k++) dn[size_t(r) * 320 + k] = bfbits(e4m3(wd[size_t(r) * 320 + k], sd[size_t(r) * 10 + k / 32]));
    w->sh_dn[i] = lin_make(WMat::BF16, kHidden, 320, reinterpret_cast<const uint8_t*>(dn.data()), nullptr);
    const auto g = W.slice(p + "shared_expert_gate.weight");
    if (g.size() != size_t(kHidden) * 2) qlog::fail("loop", "%s shared_expert_gate: %zu bytes", p.c_str(), g.size());
    CUDA_CHECK(cudaMalloc(&w->sg[i], g.size()));
    CUDA_CHECK(cudaMemcpy(w->sg[i], g.data(), g.size(), cudaMemcpyHostToDevice));
    w->lin_bytes += size_t(640) * kHidden * 33 / 32 + size_t(kHidden) * 320 * 2 + g.size();
  }
  auto lora = [&](const LoraOff& o, int layer, int pass) {
    LoopLora l;
    l.layer = layer, l.pass = pass, l.qsa = is_qsa_layer(layer);
    l.a_attn = B(o.a_attn), l.b_qkv = B(o.b_qkv), l.b_z = B(o.b_z), l.b_b = B(o.b_b), l.b_a = B(o.b_a);
    l.b_q = B(o.b_q), l.b_k = B(o.b_k), l.b_v = B(o.b_v), l.a_o = B(o.a_o), l.b_o = B(o.b_o);
    l.a_mlp = B(o.a_mlp), l.b_r = B(o.b_r), l.b_g = B(o.b_g), l.b_u = B(o.b_u), l.a_dn = B(o.a_dn), l.b_dn = B(o.b_dn);
    const int i = layer - kCore0;
    l.sh_gu = &w->sh_gu[i], l.sh_dn = &w->sh_dn[i], l.sg = w->sg[i];
    return l;
  };
  for (int p = 1; p < T; p++) {
    const PassOff& o = po[p - 1];
    w->entry.push_back(LoopEntryW{F(ens), F(ena), F(ea), F(eb), F(o.gs), F(o.gm)});
    for (int k = 0; k < 16; k++) {
      w->mix.push_back(LoopMixW{F(mn[k]), F(ma[k]), F(mb[k]), F(o.g[k]), F(o.dk[k])});
      w->core.push_back(lora(o.lo[k], kCore0 + k, p));
    }
  }
  for (int j = 0; j < kCoda; j++) w->coda.push_back(lora(co[j], kCore1 + j, 0));
  char buf[256];
  std::snprintf(buf, sizeof buf, "%zu tensors · %d passes (slots p_idx / rem_idx clamped at %d) · α/r %.3g · %.1f MiB "
                "adapter + %.1f MiB shared experts", st.t.size(), T, cap, alpha / kR, w->arena_bytes / 1048576.0,
                w->lin_bytes / 1048576.0);
  w->note = buf;
  return w;
}

void loop_free(LoopW* w) {
  if (!w) return;
  for (auto& l : w->sh_gu) lin_free(l);
  for (auto& l : w->sh_dn) lin_free(l);
  for (bf16* p : w->sg) cudaFree(p);
  if (w->arena) cudaFree(w->arena);
  delete w;
}

}  // namespace q38
