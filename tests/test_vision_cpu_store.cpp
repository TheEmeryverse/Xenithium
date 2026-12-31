// Xenithium · the CPU vision store on the cards (issue #149): the plumbing XEN_VISION_READER cpu runs - the tower's
// ImageTower face (VisionCpuTower), the store over it (ImageStore<VisionCpuTower>) and the view the model and the
// media hook hold (VisionStoreHandle). Needs a card (the image rows live on it, as on the card's tower); synthetic
// weights, no checkpoint: the rows the store's encode lands are checked against the stateless tower's own, bit for
// bit, and the view's forwarding against the store's own answers.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "xenithium/arch/common/vision_cpu.hpp"
#include "xenithium/arch/common/vision_cpu_store.hpp"
#include "xenithium/arch/common/vision_store.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace {
namespace m = xenithium::model;
namespace arch = xenithium::arch;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

// A deterministic filler: the same sequence every run, so a failure is reproducible (test_vision_cpu.cpp's).
struct Rng {
  uint64_t s = 0x243F6A8885A308D3ull;
  float next() {  // [-2, 2]
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>(static_cast<uint32_t>(s >> 33) % 2001) / 500.f - 2.f;
  }
  uint16_t bf16() { return xenithium::kernels::bf16_bits(next()); }
};

m::VisionConfig tiny_vc() {  // hidden 8, 2 heads of 4, inter 16, out 8; patch 2x2x3 -> patch_dim 12, merged_dim 32
  m::VisionConfig vc;
  vc.present = true;
  vc.depth = 1, vc.hidden = 8, vc.heads = 2, vc.inter = 16, vc.out_hidden = 8, vc.num_pos = 64;
  vc.patch = 2, vc.merge = 2, vc.temporal = 1, vc.in_ch = 3;
  vc.act = "gelu_pytorch_tanh";
  vc.image_token = 7, vc.vision_start = 5, vc.vision_end = 6;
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
  for (size_t i = 0; i < in.pos_w.size(); ++i) in.pos_w[i] = r.bf16();
  const size_t angles = static_cast<size_t>(vc.head_dim() / 2);
  in.rope_cos.resize(N * angles);
  in.rope_sin.resize(N * angles);
  for (size_t i = 0; i < in.rope_cos.size(); ++i) in.rope_cos[i] = 0.5f * r.next(), in.rope_sin[i] = 0.5f * r.next();
  return in;
}

// The tower's parts protocol on its own: one encode at a time, the rows it lands equal to the stateless tower's.
void tower_cases(xenithium::Fabric &fab, const m::VisionConfig &vc, const arch::VisionCpuWeights &weights) {
  std::printf("  the tower's parts (ImageTower) on %zu card(s)\n", fab.size());
  arch::VisionCpuTower tower(fab, weights, vc, 64);
  arch::VisionTowerCpu direct(weights, vc);
  const m::VisionInput in = synth_input(vc, 4, 4, 12345);
  const int tokens = in.tokens(vc.merge);
  const size_t row_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(vc.out_hidden) * 2;
  std::vector<uint16_t> want(static_cast<size_t>(tokens) * vc.out_hidden);
  direct.encode(in, want.data());
  std::vector<void *> pools;
  for (size_t c = 0; c < fab.size(); ++c) pools.push_back(fab.alloc(c, row_bytes + 4096));
  for (void *p : pools) CHECK(p != nullptr, "fab.alloc: a pool");
  if (g_failures) return;

  CHECK(tower.can_begin(in.patches_n()), "can_begin: a free tower takes an image");
  tower.encode_begin(in, pools, 77);
  CHECK(!tower.can_begin(0), "can_begin: one under way");
  CHECK(tower.encoding() && tower.encodes_under_way() == 1, "encoding: the job");
  CHECK(tower.encode_advance(0), "encode_advance: the whole encode");
  const auto fin = tower.take_finished();
  CHECK(fin.size() == 1 && fin[0].tag == 77, "take_finished: the tag");
  CHECK(fin[0].times.host && fin[0].times.parts == 1 && fin[0].times.total_ms > 0, "take_finished: the times say host");
  CHECK(!tower.encoding() && tower.take_finished().empty(), "the tower idle after");
  for (size_t c = 0; c < pools.size(); ++c) {
    std::vector<uint16_t> got(static_cast<size_t>(tokens) * vc.out_hidden);
    fab.compute(c).memcpy(got.data(), pools[c], row_bytes).wait();
    CHECK(got == want, "card %zu: the pool rows == the tower's own encode, bit for bit", c);
  }
  tower.encode_begin(in, pools, 78);
  tower.encode_drop();
  CHECK(!tower.encoding() && tower.take_finished().empty(), "encode_drop: cleared");
  for (void *p : pools) fab.release(p);
}

// The store over the CPU tower, behind the view the model and the media hook hold: registration, the id mapping,
// the rows the encodes land, the encode ahead, the counters, the refusals.
void store_cases(xenithium::Fabric &fab, const m::VisionConfig &vc, const arch::VisionCpuWeights &weights) {
  std::printf("  the store and the view over it\n");
  arch::VisionTowerCpu direct(weights, vc);
  auto store = std::make_unique<arch::VisionCpuStore>(fab, std::make_unique<arch::VisionCpuTower>(fab, weights, vc, 64), vc, 1000, 16);
  store->max_pixels = 1 << 20;
  arch::VisionStoreHandle<arch::VisionCpuStore> view(std::move(store));  // the view owns the store, as load_vision's does
  const int64_t vocab = 1000;
  CHECK(view.cards() == static_cast<int>(fab.size()) && view.rows() == 16 && view.vocab() == vocab, "the view's counts");
  CHECK(view.config().merge == vc.merge && view.image_token() == vc.image_token && view.max_pixels() == (1 << 20), "the view's config and cap");

  const m::VisionInput in = synth_input(vc, 4, 4, 999);
  const int tokens = in.tokens(vc.merge);
  const size_t row_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(vc.out_hidden) * 2;
  std::vector<uint16_t> want(static_cast<size_t>(tokens) * vc.out_hidden);
  direct.encode(in, want.data());
  arch::ImageAddError err;
  const auto added = view.add(synth_input(vc, 4, 4, 999), err, {});
  CHECK(static_cast<bool>(added.lease), "add: %s", err.message.c_str());
  if (!added.lease) return;
  CHECK(added.base >= vocab && added.tokens == tokens, "add: the ids");
  std::vector<int32_t> ids(static_cast<size_t>(added.tokens)), mapped(static_cast<size_t>(added.tokens));
  std::iota(ids.begin(), ids.end(), static_cast<int32_t>(added.base));
  view.prepare(ids.data(), static_cast<int>(ids.size()), mapped.data());
  bool mapped_ok = true;
  for (int k = 0; k < added.tokens; ++k) mapped_ok = mapped_ok && mapped[k] == static_cast<int32_t>(vocab) + k;  // the first free row
  CHECK(mapped_ok, "prepare: the ids mapped to the pool row");
  std::vector<uint16_t> got(static_cast<size_t>(tokens) * vc.out_hidden);
  fab.compute(0).memcpy(got.data(), static_cast<const char *>(view.pool(0)), row_bytes).wait();
  CHECK(got == want, "the pool row == the tower's own encode, bit for bit");
  m::MropeImage im;
  CHECK(view.image(added.base, im) && im.gh == 2 && im.gw == 2 && im.tokens == tokens, "image: the merged geometry");
  CHECK(view.pad_token(added.base) == vc.image_token, "pad_token: the image token at an image position");
  const auto st = view.stats();
  CHECK(st.images == 1 && st.encoded == 1 && st.hits == 0, "stats: one image, encoded");

  // the encode ahead of the prefill calls: a second image, taken ahead and run whole
  const m::VisionInput in2 = synth_input(vc, 4, 4, 555);
  std::vector<uint16_t> want2(static_cast<size_t>(tokens) * vc.out_hidden);
  direct.encode(in2, want2.data());
  const auto added2 = view.add(synth_input(vc, 4, 4, 555), err, {});
  CHECK(static_cast<bool>(added2.lease), "add (second): %s", err.message.c_str());
  if (!added2.lease) return;
  std::vector<int32_t> ids2(static_cast<size_t>(added2.tokens));
  std::iota(ids2.begin(), ids2.end(), static_cast<int32_t>(added2.base));
  CHECK(view.encode_ahead(ids2.data(), static_cast<int>(ids2.size())), "encode_ahead: took the image");
  CHECK(view.encode_advance(0), "encode_advance: the encode ahead ran");
  std::vector<uint16_t> got2(static_cast<size_t>(tokens) * vc.out_hidden);
  // the store lays images out in the pool one after another (free_row), so the second image's encode begins where the
  // first ends: one image-sized chunk (row_bytes) in, the first free row after the first image's rows.
  fab.compute(0).memcpy(got2.data(), static_cast<const char *>(view.pool(0)) + row_bytes, row_bytes).wait();
  CHECK(got2 == want2, "the second image's pool rows == the tower's own encode, bit for bit");
  CHECK(view.stats().encoded == 2, "stats: two encoded");

  // a hit: the same pixels again find the image held, no second encode
  const auto again = view.add(synth_input(vc, 4, 4, 999), err, {});
  CHECK(static_cast<bool>(again.lease) && again.base == added.base, "add: the hit names the held image");
  CHECK(view.stats().hits == 1 && view.stats().encoded == 2, "stats: the hit, not a second encode");

  // the refusal: more patches than the tower's max
  arch::ImageAddError big_err;
  const auto big = view.add(synth_input(vc, 16, 16, 1), big_err, {});
  CHECK(!big.lease && big_err.why == arch::ImageRefusal::never_fits, "add: past the tower's max patches refused");
}

}  // namespace

int main() {
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  if (loader.size() == 0) {
    std::printf("[SKIP] no card: the image rows live on one\n");
    return 0;
  }
  std::vector<size_t> ids(loader.size());
  std::iota(ids.begin(), ids.end(), size_t{0});
  xenithium::Fabric fab(loader, ids, false);
  const m::VisionConfig vc = tiny_vc();
  const arch::VisionCpuWeights weights = synth_weights(vc);
  tower_cases(fab, vc, weights);
  store_cases(fab, vc, weights);
  std::printf("%s: %d check(s), %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
