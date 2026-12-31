// Xenithium · the CPU vision tower on the real checkpoint (issue #149): the live, zero-impact check — the production
// checkpoint's model.visual.* weights loaded into arch::VisionTowerCpu and one real image encoded on the host. No
// card and no server: the tower is host-only (vision_cpu.cpp), so this runs beside a live server. The real model's
// directory is XEN_TEST_MODEL (default $HOME/models/qwen4-35b-a3b-w4a16); a real image is XEN_TEST_IMAGE (default the
// repo's tests/data/vision/c_rgb.png). Absent config.json = skipped, not failed.
//
// What it proves on the real weights: the loader reads the production tower's tensors, the host encode runs to
// completion over them, and the rows are finite, not all zero, and reproducible (the same image twice, bit for bit).
// It is not the GPU identity gate (that needs a card and the goldens) and not the full request path (no store, hook
// or model); it is the weight-load + host-encode half, on the checkpoint the server actually serves.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/arch/common/vision_cpu.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/image.hpp"

namespace {
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace arch = xenithium::arch;
namespace fs = std::filesystem;
namespace util = xenithium::util;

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

std::vector<uint8_t> read_file(const fs::path &p, bool &ok) {
  std::ifstream in(p, std::ios::binary);
  ok = static_cast<bool>(in);
  if (!ok) return {};
  in.seekg(0, std::ios::end);
  const auto n = in.tellg();
  in.seekg(0, std::ios::beg);
  if (n < 0) {
    ok = false;
    return {};
  }
  std::vector<uint8_t> data(static_cast<size_t>(n));
  if (n > 0) in.read(reinterpret_cast<char *>(data.data()), n);
  ok = in.good() || in.eof();
  return data;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // line-buffered: progress is visible as it happens
  // ---- the real checkpoint ---------------------------------------------------------------------------------------
  const char *env = std::getenv("XEN_TEST_MODEL");
  const char *home = std::getenv("HOME");
  const std::string dir = env ? env : std::string(home ? home : "") + "/models/qwen4-35b-a3b-w4a16";
  if (!fs::exists(dir + "/config.json")) {
    std::printf("[SKIP] real model: %s not present\n", dir.c_str());
    return 0;
  }
  std::printf("real model: %s\n", dir.c_str());

  const m::ModelConfig cfg = m::ModelConfig::load(dir);
  m::VisionConfig vc = m::VisionConfig::parse(cfg);  // not const: the pixel floor is lowered below for a quick encode
  if (!vc.present) {
    std::printf("[SKIP] real model: no vision_config in %s\n", dir.c_str());
    return 0;
  }
  std::printf("  vision tower: depth %d, hidden %d, %d heads (head_dim %d), inter %d, out %d; patch %d, merge %d, "
              "temporal %d, num_pos %d, act %s\n",
              vc.depth, vc.hidden, vc.heads, vc.head_dim(), vc.inter, vc.out_hidden, vc.patch, vc.merge, vc.temporal,
              vc.num_pos, vc.act.c_str());
  CHECK(vc.depth > 0 && vc.hidden > 0 && vc.heads > 0, "the real config parses to a tower");

  // ---- the real weights ------------------------------------------------------------------------------------------
  const auto tw0 = std::chrono::steady_clock::now();
  const m::Checkpoint ck = m::Checkpoint::open(dir);
  const arch::VisionCpuWeights w = arch::load_vision_cpu_weights(ck, vc);
  const auto tw1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(tw1 - tw0).count();
  std::printf("  weights loaded in %.2f s: %zu blocks\n", load_s, w.blocks.size());
  CHECK(w.blocks.size() == static_cast<size_t>(vc.depth), "one block per config depth");
  bool weights_ok = !w.patch_w.empty() && !w.patch_b.empty() && !w.pos.empty() && !w.m1_w.empty() && !w.m2_w.empty();
  for (const arch::VisionCpuWeights::Block &B : w.blocks)
    weights_ok = weights_ok && !B.qkv_w.empty() && !B.proj_w.empty() && !B.fc1_w.empty() && !B.fc2_w.empty() &&
                 B.n1g.size() == static_cast<size_t>(vc.hidden) && B.n2g.size() == static_cast<size_t>(vc.hidden);
  CHECK(weights_ok, "every tensor of the real tower is present and shaped");
  CHECK(w.mn_g.size() == static_cast<size_t>(vc.hidden), "the merger's norm is shaped");

  arch::VisionTowerCpu tower(w, vc);  // constructs over the real weights (refuses a bad shape, which would throw)

  // ---- a real image ---------------------------------------------------------------------------------------------
  const char *img_env = std::getenv("XEN_TEST_IMAGE");
  const fs::path img_path = img_env ? fs::path(img_env) : fs::path("tests/data/vision/c_rgb.png");
  bool img_ok = false;
  const std::vector<uint8_t> bytes = read_file(img_path, img_ok);
  if (!img_ok) {
    std::printf("[SKIP] real image: %s not readable\n", img_path.c_str());
    return 0;
  }
  util::Image img;
  std::string err;
  if (!util::decode_image(bytes.data(), bytes.size(), img, err)) {
    std::printf("[FAIL] the real image %s did not decode: %s\n", img_path.c_str(), err.c_str());
    return 1;
  }
  std::printf("  image: %s (%dx%d, %zu bytes)\n", img_path.c_str(), img.w, img.h, bytes.size());

  m::VisionInput in;
  const auto tp0 = std::chrono::steady_clock::now();
  // Keep this smoke check quick: the real config's pixel floor (65536) makes a ~300-patch image that the host's
  // plain-loop GEMM encodes in minutes; a small budget runs the same weight-load + preprocess + encode path in
  // seconds, and the encode's correctness does not depend on the image's size.
  vc.min_pixels = 1024;
  vc.max_pixels = 65536;
  const bool pre = m::preprocess(vc, img, /*max_pixels=*/0, in, err);  // 0 = the config's own cap
  const auto tp1 = std::chrono::steady_clock::now();
  if (!pre) {
    std::printf("[FAIL] preprocess refused the real image: %s\n", err.c_str());
    return 1;
  }
  const int tokens = in.tokens(vc.merge);
  std::printf("  preprocessed in %.2f s: %dx%d patches -> %d merged tokens (resized %dx%d)\n",
              std::chrono::duration<double>(tp1 - tp0).count(), in.gh, in.gw, tokens, in.height, in.width);
  CHECK(tokens > 0, "the real image preprocesses to a positive token count");

  // ---- the host encode on the real weights -----------------------------------------------------------------------
  const size_t O = static_cast<size_t>(vc.out_hidden);
  std::vector<uint16_t> a(static_cast<size_t>(tokens) * O, 0x7777), b(static_cast<size_t>(tokens) * O, 0x7777);
  const auto te0 = std::chrono::steady_clock::now();
  tower.encode(in, a.data());
  const auto te1 = std::chrono::steady_clock::now();
  tower.encode(in, b.data());
  const auto te2 = std::chrono::steady_clock::now();
  const double enc_s = std::chrono::duration<double>(te1 - te0).count();
  std::printf("  encoded in %.2f s (second encode %.2f s)\n", enc_s,
              std::chrono::duration<double>(te2 - te1).count());

  bool finite = true, nonzero = false;
  double absmin = 1e30, absmax = 0, abs_sum = 0;
  for (const uint16_t x : a) {
    const double v = k::bf16_value(x);
    finite = finite && std::isfinite(v);
    if (x != 0) nonzero = true;
    const double av = std::fabs(v);
    absmin = std::min(absmin, av);
    absmax = std::max(absmax, av);
    abs_sum += av;
  }
  const double abs_mean = a.empty() ? 0.0 : abs_sum / static_cast<double>(a.size());
  std::printf("  rows: %zu values, |v| in [%.3g, %.3g], mean %.3g\n", a.size(), absmin, absmax, abs_mean);
  CHECK(finite, "every row of the real encode is finite (no NaN / Inf)");
  CHECK(nonzero, "the real encode is not all zero (the tower computed)");
  CHECK(a == b, "the same image twice gives the same bits (the host encode is reproducible)");

  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
