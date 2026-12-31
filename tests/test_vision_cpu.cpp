// Gate for the CPU vision tower (xenithium/arch/common/vision_cpu.hpp, issue #149): the loader on a synthetic
// checkpoint (the model.visual.* tensors read back bit for bit, the norms widened from their bf16), the encode's
// determinism (the same image twice, bit for bit), the same bits with two encodes at once, a degenerate all-zero
// tower (the poisoned rows stay zero), and the refusals (a grid that is not whole merge groups, a short table).
// Synthetic weights: no checkpoint on disk and no card needed.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/common/vision_cpu.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/vision.hpp"

namespace {
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace arch = xenithium::arch;
namespace fs = std::filesystem;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

// A deterministic filler: the same sequence every run, so a failure is reproducible.
struct Rng {
  uint64_t s = 0x243F6A8885A308D3ull;
  float next() {  // [-2, 2]
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>(static_cast<uint32_t>(s >> 33) % 2001) / 500.f - 2.f;
  }
  uint16_t bf16() { return k::bf16_bits(next()); }
};

m::VisionConfig tiny_vc() {  // hidden 8, 2 heads of 4, inter 16, out 8; patch 2x2x3 -> patch_dim 12, merged_dim 32
  m::VisionConfig vc;
  vc.present = true;
  vc.depth = 1, vc.hidden = 8, vc.heads = 2, vc.inter = 16, vc.out_hidden = 8, vc.num_pos = 64;
  vc.patch = 2, vc.merge = 2, vc.temporal = 1, vc.in_ch = 3;
  vc.act = "gelu_pytorch_tanh";
  return vc;
}

m::VisionConfig wide_vc() {  // depth 2, hidden 16, 4 heads of 4, inter 32, out 16: another block loop and head count
  m::VisionConfig vc = tiny_vc();
  vc.depth = 2, vc.hidden = 16, vc.heads = 4, vc.inter = 32, vc.out_hidden = 16, vc.num_pos = 256;
  return vc;
}

arch::VisionCpuWeights synth_weights(const m::VisionConfig &vc) {
  Rng r;
  arch::VisionCpuWeights w;
  const int64_t H = vc.hidden, I = vc.inter, M = vc.merged_dim(), O = vc.out_hidden;
  auto fill = [&](std::vector<uint16_t> &v, int64_t n) {
    v.resize(static_cast<size_t>(n));
    for (uint16_t &x : v) x = r.bf16();
  };
  auto norm = [&](std::vector<float> &v, int64_t n) {  // gamma near 1, beta near 0
    v.resize(static_cast<size_t>(n));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (i % 2 ? -0.25f : 0.25f) + 0.05f * r.next();
  };
  fill(w.patch_w, H * vc.patch_dim());
  fill(w.patch_b, H);
  fill(w.pos, static_cast<int64_t>(vc.num_pos) * H);
  w.blocks.resize(static_cast<size_t>(vc.depth));
  for (arch::VisionCpuWeights::Block &B : w.blocks) {
    fill(B.qkv_w, 3 * H * H);
    fill(B.qkv_b, 3 * H);
    fill(B.proj_w, H * H);
    fill(B.proj_b, H);
    fill(B.fc1_w, I * H);
    fill(B.fc1_b, I);
    fill(B.fc2_w, H * I);
    fill(B.fc2_b, H);
    norm(B.n1g, H);
    norm(B.n1b, H);
    norm(B.n2g, H);
    norm(B.n2b, H);
  }
  norm(w.mn_g, H);
  norm(w.mn_b, H);
  fill(w.m1_w, M * M);
  fill(w.m1_b, M);
  fill(w.m2_w, O * M);
  fill(w.m2_b, O);
  return w;
}

m::VisionInput synth_input(const m::VisionConfig &vc, int gh, int gw, uint64_t seed) {
  Rng r;
  r.s = seed;
  m::VisionInput in;
  in.gh = gh, in.gw = gw, in.height = gh * vc.patch, in.width = gw * vc.patch;
  const size_t N = static_cast<size_t>(gh) * gw;
  in.patches.resize(N * vc.patch_dim());
  for (uint16_t &x : in.patches) x = r.bf16();
  in.pos_idx.resize(N * 4);
  for (size_t i = 0; i < in.pos_idx.size(); ++i) in.pos_idx[i] = static_cast<int32_t>((i * 7 + 3) % vc.num_pos);
  in.pos_w.resize(N * 4);
  for (uint16_t &x : in.pos_w) x = r.bf16();
  const size_t angles = static_cast<size_t>(vc.head_dim() / 2);
  in.rope_cos.resize(N * angles);
  in.rope_sin.resize(N * angles);
  for (size_t i = 0; i < in.rope_cos.size(); ++i) in.rope_cos[i] = 0.5f * r.next(), in.rope_sin[i] = 0.5f * r.next();
  return in;
}

// One synthetic shard of the tower's tensors as a checkpoint stores them (all bf16, the norms' gamma / beta among
// them — the loader widens those), in `dir`.
void write_visual_shard(const fs::path &dir, const m::VisionConfig &vc, const arch::VisionCpuWeights &w) {
  std::vector<std::string> members;
  std::string data;
  uint64_t off = 0;
  auto put = [&](const std::string &name, std::vector<int64_t> shape, const uint16_t *bits, size_t n) {
    std::string s = "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? "," : "") + std::to_string(shape[i]);
    s += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + 2 * n) + "]}";
    members.push_back(s);
    if (n) data.append(reinterpret_cast<const char *>(bits), 2 * n);
    off += 2 * n;
  };
  auto put_norm = [&](const std::string &name, std::vector<int64_t> shape, const std::vector<float> &f) {
    std::vector<uint16_t> bits(f.size());
    for (size_t i = 0; i < f.size(); ++i) bits[i] = k::bf16_bits(f[i]);
    put(name, std::move(shape), bits.data(), bits.size());
  };
  const int64_t H = vc.hidden, I = vc.inter, M = vc.merged_dim(), O = vc.out_hidden;
  put("model.visual.patch_embed.proj.weight", {H, vc.patch_dim()}, w.patch_w.data(), w.patch_w.size());
  put("model.visual.patch_embed.proj.bias", {H}, w.patch_b.data(), w.patch_b.size());
  put("model.visual.pos_embed.weight", {vc.num_pos, H}, w.pos.data(), w.pos.size());
  for (size_t b = 0; b < w.blocks.size(); ++b) {
    const arch::VisionCpuWeights::Block &B = w.blocks[b];
    const std::string p = "model.visual.blocks." + std::to_string(b) + ".";
    put_norm(p + "norm1.weight", {H}, B.n1g);
    put_norm(p + "norm1.bias", {H}, B.n1b);
    put(p + "attn.qkv.weight", {3 * H, H}, B.qkv_w.data(), B.qkv_w.size());
    put(p + "attn.qkv.bias", {3 * H}, B.qkv_b.data(), B.qkv_b.size());
    put(p + "attn.proj.weight", {H, H}, B.proj_w.data(), B.proj_w.size());
    put(p + "attn.proj.bias", {H}, B.proj_b.data(), B.proj_b.size());
    put_norm(p + "norm2.weight", {H}, B.n2g);
    put_norm(p + "norm2.bias", {H}, B.n2b);
    put(p + "mlp.linear_fc1.weight", {I, H}, B.fc1_w.data(), B.fc1_w.size());
    put(p + "mlp.linear_fc1.bias", {I}, B.fc1_b.data(), B.fc1_b.size());
    put(p + "mlp.linear_fc2.weight", {H, I}, B.fc2_w.data(), B.fc2_w.size());
    put(p + "mlp.linear_fc2.bias", {H}, B.fc2_b.data(), B.fc2_b.size());
  }
  put_norm("model.visual.merger.norm.weight", {H}, w.mn_g);
  put_norm("model.visual.merger.norm.bias", {H}, w.mn_b);
  put("model.visual.merger.linear_fc1.weight", {M, M}, w.m1_w.data(), w.m1_w.size());
  put("model.visual.merger.linear_fc1.bias", {M}, w.m1_b.data(), w.m1_b.size());
  put("model.visual.merger.linear_fc2.weight", {O, M}, w.m2_w.data(), w.m2_w.size());
  put("model.visual.merger.linear_fc2.bias", {O}, w.m2_b.data(), w.m2_b.size());
  std::string header = "{";
  for (size_t i = 0; i < members.size(); ++i) header += (i ? "," : "") + members[i];
  header += "}";
  std::ofstream o(dir / "m-1.safetensors", std::ios::binary);
  const uint64_t n = header.size();
  for (int i = 0; i < 8; ++i) o.put(static_cast<char>((n >> (8 * i)) & 0xff));
  o << header << data;
}

// What the loader gives a norm the checkpoint stores as bf16: the bits widened, not the floats we wrote.
std::vector<float> widened(const std::vector<float> &f) {
  std::vector<float> w(f.size());
  for (size_t i = 0; i < f.size(); ++i) w[i] = k::bf16_value(k::bf16_bits(f[i]));
  return w;
}

void loader_case() {
  const m::VisionConfig vc = tiny_vc();
  const arch::VisionCpuWeights want = synth_weights(vc);
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ("xen-test-vision-cpu-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  write_visual_shard(dir, vc, want);
  const m::Checkpoint ck = m::Checkpoint::open(dir.string());
  const arch::VisionCpuWeights got = arch::load_vision_cpu_weights(ck, vc);
  CHECK(got.patch_w == want.patch_w && got.patch_b == want.patch_b && got.pos == want.pos, "loader: the embedding side reads back bit for bit");
  CHECK(got.blocks.size() == want.blocks.size(), "loader: one block per config");
  bool linears_ok = got.blocks.size() == want.blocks.size();
  for (size_t b = 0; b < want.blocks.size() && linears_ok; ++b) {
    const arch::VisionCpuWeights::Block &W = want.blocks[b], &G = got.blocks[b];
    linears_ok = G.qkv_w == W.qkv_w && G.qkv_b == W.qkv_b && G.proj_w == W.proj_w && G.proj_b == W.proj_b && G.fc1_w == W.fc1_w && G.fc1_b == W.fc1_b &&
                 G.fc2_w == W.fc2_w && G.fc2_b == W.fc2_b;
  }
  CHECK(linears_ok, "loader: every block's linears read back bit for bit");
  bool norms_ok = got.blocks.size() == want.blocks.size();
  for (size_t b = 0; b < want.blocks.size() && norms_ok; ++b) {
    const arch::VisionCpuWeights::Block &W = want.blocks[b], &G = got.blocks[b];
    norms_ok = G.n1g == widened(W.n1g) && G.n1b == widened(W.n1b) && G.n2g == widened(W.n2g) && G.n2b == widened(W.n2b);
  }
  CHECK(norms_ok && got.mn_g == widened(want.mn_g) && got.mn_b == widened(want.mn_b), "loader: every norm widens from its bf16");
  CHECK(got.m1_w == want.m1_w && got.m1_b == want.m1_b && got.m2_w == want.m2_w && got.m2_b == want.m2_b, "loader: the merger's linears read back bit for bit");
  fs::remove_all(dir);
}

// One config and image size through the whole gate: the rows' determinism, the same rows with two encodes at once,
// finite and not-all-zero rows, and a changed patch changing the rows.
void encode_one(const char *what, const m::VisionConfig &vc, int gh, int gw, uint64_t seed) {
  arch::VisionTowerCpu tower(synth_weights(vc), vc);
  const m::VisionInput in = synth_input(vc, gh, gw, seed);
  const size_t T = static_cast<size_t>(gh) * gw / static_cast<size_t>(vc.merge * vc.merge), O = static_cast<size_t>(vc.out_hidden);
  std::vector<uint16_t> ref(T * O, 0x7777), again(T * O, 0x7777);
  tower.encode(in, ref.data());
  tower.encode(in, again.data());
  CHECK(ref == again, "%s: the same image twice gives the same bits", what);
  std::vector<uint16_t> a(T * O, 0x7777), b(T * O, 0x7777);
  std::thread t1([&] { tower.encode(in, a.data()); });
  std::thread t2([&] { tower.encode(in, b.data()); });
  t1.join();
  t2.join();
  CHECK(a == ref && b == ref, "%s: two encodes at once give the same bits as one", what);
  bool finite = true, nonzero = false;
  for (const uint16_t x : ref) {
    const float v = k::bf16_value(x);
    finite = finite && std::isfinite(v);
    nonzero = nonzero || x != 0;
  }
  CHECK(finite, "%s: every row is finite", what);
  CHECK(nonzero, "%s: the rows are not all zero", what);
  // the first patch overwritten with values outside the filler's range: a change no bf16 rounding on the way out
  // can wash away (a one-bit flip of one value can, and did in the 2x2 case)
  m::VisionInput changed = in;
  for (size_t i = 0; i < static_cast<size_t>(vc.patch_dim()); ++i) changed.patches[i] = k::bf16_bits(2.5f);
  std::vector<uint16_t> diff(T * O, 0x7777);
  tower.encode(changed, diff.data());
  CHECK(diff != ref, "%s: a changed patch changes the rows", what);
  std::printf("  %-22s %dx%d -> %zu tokens: deterministic, threaded, finite\n", what, gh, gw, T);
}

void encode_case() {
  encode_one("tiny 2x2", tiny_vc(), 2, 2, 11);
  encode_one("tiny 4x4", tiny_vc(), 4, 4, 22);
  encode_one("wide 4x4 depth 2", wide_vc(), 4, 4, 33);
}

// The degenerate input (all-zero weights, the skill's): every layer's output is zero and the poisoned rows stay
// zero — no NaN, no garbage read from an unwritten buffer.
void degenerate_case() {
  const m::VisionConfig vc = tiny_vc();
  arch::VisionCpuWeights w = synth_weights(vc);
  const auto zero_bf16 = [](std::vector<uint16_t> &v) {
    for (uint16_t &x : v) x = 0;
  };
  const auto zero_f32 = [](std::vector<float> &v) {
    for (float &x : v) x = 0.f;
  };
  zero_bf16(w.patch_w);
  zero_bf16(w.patch_b);
  zero_bf16(w.pos);
  for (auto &B : w.blocks) {
    zero_bf16(B.qkv_w);
    zero_bf16(B.qkv_b);
    zero_bf16(B.proj_w);
    zero_bf16(B.proj_b);
    zero_bf16(B.fc1_w);
    zero_bf16(B.fc1_b);
    zero_bf16(B.fc2_w);
    zero_bf16(B.fc2_b);
    zero_f32(B.n1g);
    zero_f32(B.n1b);
    zero_f32(B.n2g);
    zero_f32(B.n2b);
  }
  zero_f32(w.mn_g);
  zero_f32(w.mn_b);
  zero_bf16(w.m1_w);
  zero_bf16(w.m1_b);
  zero_bf16(w.m2_w);
  zero_bf16(w.m2_b);
  arch::VisionTowerCpu tower(w, vc);
  m::VisionInput in = synth_input(vc, 2, 2, 11);
  for (uint16_t &x : in.patches) x = 0;
  for (int32_t &x : in.pos_idx) x = 0;
  for (uint16_t &x : in.pos_w) x = 0;
  for (float &x : in.rope_cos) x = 0.f;
  for (float &x : in.rope_sin) x = 0.f;
  std::vector<uint16_t> out(1 * static_cast<size_t>(vc.out_hidden), 0x7777);
  tower.encode(in, out.data());
  bool all_zero = true;
  for (const uint16_t x : out) all_zero = all_zero && x == 0;
  CHECK(all_zero, "degenerate: an all-zero tower gives all-zero rows (the poison overwritten, no NaN)");
}

void refusal_case() {
  const m::VisionConfig vc = tiny_vc();
  arch::VisionTowerCpu tower(synth_weights(vc), vc);
  std::vector<uint16_t> out(4 * static_cast<size_t>(vc.out_hidden), 0x7777);
  m::VisionInput in = synth_input(vc, 2, 2, 11);
  in.gh = 3;  // 6 patches: not whole 2 x 2 merge groups
  bool threw = false;
  try {
    tower.encode(in, out.data());
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw, "a grid that is not whole merge groups is refused");
  in = synth_input(vc, 2, 2, 11);
  in.pos_idx.pop_back();
  threw = false;
  try {
    tower.encode(in, out.data());
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw, "a short position table is refused");
  m::VisionConfig bad = vc;
  bad.hidden = 0;
  threw = false;
  try {
    arch::VisionTowerCpu(synth_weights(bad), bad);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw, "a config that is not a tower is refused at construction");
}

}  // namespace

int main() {
  loader_case();
  encode_case();
  degenerate_case();
  refusal_case();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
