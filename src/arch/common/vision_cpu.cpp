// Xenithium · the vision tower on the host (xenithium/arch/common/vision_cpu.hpp): the weights' loader and the
// encode, over the host references (vit_ref) and the host bf16 GEMM (vit_cpu). Host-only: no SYCL, no card.
#include "xenithium/arch/common/vision_cpu.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/encoder/vit_cpu.hpp"
#include "xenithium/kernels/encoder/vit_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/uninit_vector.hpp"

namespace xenithium::arch {

namespace k = xenithium::kernels;

namespace {

constexpr float kLnEps = 1e-6f;  // the tower's LayerNorms' eps, as the GPU tower's (vision.cpp)

int merge_group(const model::VisionConfig &v) { return v.merge * v.merge; }

// The tower's linear layers, every one with a bias: the GPU tower's shapes (vision.cpp's tower_linears), in the host
// GEMM's shape. The merger's fc1 reads the per-patch norm's [N][hidden] as [T][merged_dim] (lda = merged_dim): the
// 2 x 2 group's patches are consecutive in merge order, so the row it reads is the group's patches concatenated.
struct CpuLinears {
  k::VitCpuLinearShape embed, qkv, proj, fc1, fc2, merger_fc1, merger_fc2;
};
CpuLinears cpu_linears(const model::VisionConfig &v) {
  const int H = v.hidden, I = v.inter, P = v.patch_dim(), M = v.merged_dim(), O = v.out_hidden;
  return {.embed = {.n = H, .k = P, .lda = P, .ldo = H, .bias = true},
          .qkv = {.n = 3 * H, .k = H, .lda = H, .ldo = 3 * H, .bias = true},
          .proj = {.n = H, .k = H, .lda = H, .ldo = H, .bias = true, .residual = true},
          .fc1 = {.n = I, .k = H, .lda = H, .ldo = I, .act = k::VitCpuAct::gelu_tanh, .bias = true},
          .fc2 = {.n = H, .k = I, .lda = I, .ldo = H, .bias = true, .residual = true},
          .merger_fc1 = {.n = M, .k = M, .lda = M, .ldo = M, .act = k::VitCpuAct::gelu_erf, .bias = true},
          .merger_fc2 = {.n = O, .k = M, .lda = M, .ldo = O, .bias = true}};
}

// One bf16 tensor of the checkpoint into host RAM, as bits. Mirrors vision.cpp's read_tensor (the GPU tower's);
// factor the two out when the GPU tower is next touched.
void read_tensor(const model::Checkpoint &ck, const std::string &name, std::vector<uint16_t> &out, int64_t expect) {
  const model::TensorInfo &t = ck.at(name);
  if (t.dtype != model::DType::bf16) throw std::runtime_error("vision tower (cpu): " + name + " is " + t.dtype_str + " (bf16 expected)");
  if (t.numel() != expect)
    throw std::runtime_error("vision tower (cpu): " + name + " has " + std::to_string(t.numel()) + " elements, " + std::to_string(expect) + " expected");
  out.resize(static_cast<size_t>(t.numel()));
  const int fd = ::open(ck.shards()[t.shard].path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("vision tower (cpu): cannot open " + ck.shards()[t.shard].path);
  size_t done = 0;
  while (done < t.bytes) {
    const ssize_t r = ::pread(fd, reinterpret_cast<char *>(out.data()) + done, t.bytes - done, static_cast<off_t>(t.offset + done));
    if (r <= 0) {
      ::close(fd);
      throw std::runtime_error("vision tower (cpu): read failed for " + name);
    }
    done += static_cast<size_t>(r);
  }
  ::close(fd);
}

void need(size_t got, int64_t want, const char *what) {
  if (static_cast<int64_t>(got) != want)
    throw std::invalid_argument(std::string("vision tower (cpu): ") + what + " has " + std::to_string(got) + " elements, " + std::to_string(want) +
                                " expected");
}

// Every tensor's element count against the config's (the loader's reads check the same per tensor; a hand-filled
// VisionCpuWeights meets this at the tower's construction instead of reading past a wrong-sized one at the first
// image).
void check_vision_cpu_weights(const VisionCpuWeights &w, const model::VisionConfig &vc) {
  const int64_t H = vc.hidden, I = vc.inter, M = vc.merged_dim(), O = vc.out_hidden;
  need(w.patch_w.size(), H * vc.patch_dim(), "patch_embed.proj.weight");
  need(w.patch_b.size(), H, "patch_embed.proj.bias");
  need(w.pos.size(), static_cast<int64_t>(vc.num_pos) * H, "pos_embed.weight");
  if (w.blocks.size() != static_cast<size_t>(vc.depth))
    throw std::invalid_argument("vision tower (cpu): " + std::to_string(w.blocks.size()) + " blocks, " + std::to_string(vc.depth) + " expected");
  for (const VisionCpuWeights::Block &B : w.blocks) {
    need(B.qkv_w.size(), 3 * H * H, "attn.qkv.weight");
    need(B.qkv_b.size(), 3 * H, "attn.qkv.bias");
    need(B.proj_w.size(), H * H, "attn.proj.weight");
    need(B.proj_b.size(), H, "attn.proj.bias");
    need(B.fc1_w.size(), I * H, "mlp.linear_fc1.weight");
    need(B.fc1_b.size(), I, "mlp.linear_fc1.bias");
    need(B.fc2_w.size(), H * I, "mlp.linear_fc2.weight");
    need(B.fc2_b.size(), H, "mlp.linear_fc2.bias");
    need(B.n1g.size(), H, "norm1.weight");
    need(B.n1b.size(), H, "norm1.bias");
    need(B.n2g.size(), H, "norm2.weight");
    need(B.n2b.size(), H, "norm2.bias");
  }
  need(w.mn_g.size(), H, "merger.norm.weight");
  need(w.mn_b.size(), H, "merger.norm.bias");
  need(w.m1_w.size(), M * M, "merger.linear_fc1.weight");
  need(w.m1_b.size(), M, "merger.linear_fc1.bias");
  need(w.m2_w.size(), O * M, "merger.linear_fc2.weight");
  need(w.m2_b.size(), O, "merger.linear_fc2.bias");
}

}  // namespace

VisionCpuWeights load_vision_cpu_weights(const model::Checkpoint &ck, const model::VisionConfig &vc) {
  if (!vc.present) throw std::invalid_argument("vision tower (cpu): the checkpoint has no vision_config");
  const int64_t H = vc.hidden, I = vc.inter, M = vc.merged_dim(), O = vc.out_hidden;
  VisionCpuWeights w;
  std::vector<uint16_t> buf;
  auto bf16 = [&](const std::string &name, int64_t n, std::vector<uint16_t> &dst) { read_tensor(ck, "model.visual." + name, dst, n); };
  auto f32 = [&](const std::string &name, int64_t n, std::vector<float> &dst) {  // a norm's gamma or beta, widened
    read_tensor(ck, "model.visual." + name, buf, n);
    dst.resize(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) dst[i] = k::bf16_value(buf[i]);
  };
  bf16("patch_embed.proj.weight", H * vc.patch_dim(), w.patch_w);
  bf16("patch_embed.proj.bias", H, w.patch_b);
  bf16("pos_embed.weight", static_cast<int64_t>(vc.num_pos) * H, w.pos);
  w.blocks.resize(static_cast<size_t>(vc.depth));
  for (int b = 0; b < vc.depth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    VisionCpuWeights::Block &B = w.blocks[static_cast<size_t>(b)];
    f32(p + "norm1.weight", H, B.n1g);
    f32(p + "norm1.bias", H, B.n1b);
    bf16(p + "attn.qkv.weight", 3 * H * H, B.qkv_w);
    bf16(p + "attn.qkv.bias", 3 * H, B.qkv_b);
    bf16(p + "attn.proj.weight", H * H, B.proj_w);
    bf16(p + "attn.proj.bias", H, B.proj_b);
    f32(p + "norm2.weight", H, B.n2g);
    f32(p + "norm2.bias", H, B.n2b);
    bf16(p + "mlp.linear_fc1.weight", I * H, B.fc1_w);
    bf16(p + "mlp.linear_fc1.bias", I, B.fc1_b);
    bf16(p + "mlp.linear_fc2.weight", H * I, B.fc2_w);
    bf16(p + "mlp.linear_fc2.bias", H, B.fc2_b);
  }
  f32("merger.norm.weight", H, w.mn_g);
  f32("merger.norm.bias", H, w.mn_b);
  bf16("merger.linear_fc1.weight", M * M, w.m1_w);
  bf16("merger.linear_fc1.bias", M, w.m1_b);
  bf16("merger.linear_fc2.weight", O * M, w.m2_w);
  bf16("merger.linear_fc2.bias", O, w.m2_b);
  return w;
}

VisionTowerCpu::VisionTowerCpu(VisionCpuWeights w, const model::VisionConfig &vc) : w_(std::move(w)), vc_(vc) {
  if (vc.depth <= 0 || vc.hidden <= 0 || vc.heads <= 0 || vc.inter <= 0 || vc.merge <= 0)
    throw std::invalid_argument("vision tower (cpu): the vision config is not a tower this engine can run");
  check_vision_cpu_weights(w_, vc_);
}

void VisionTowerCpu::encode(const model::VisionInput &in, uint16_t *out) const {
  const int H = vc_.hidden, I = vc_.inter, N = in.patches_n(), group = merge_group(vc_);
  if (N <= 0 || N % group)
    throw std::invalid_argument("vision tower (cpu): " + std::to_string(N) + " patches (whole " + std::to_string(group) + "-patch merge groups)");
  const int T = N / group;
  const size_t angles = static_cast<size_t>(vc_.head_dim() / 2);
  need(in.patches.size(), static_cast<int64_t>(N) * vc_.patch_dim(), "the image's patches");
  need(in.pos_idx.size(), static_cast<int64_t>(N) * 4, "the image's position indices");
  need(in.pos_w.size(), static_cast<int64_t>(N) * 4, "the image's position weights");
  need(in.rope_cos.size(), static_cast<int64_t>(N) * angles, "the image's rope cosines");
  need(in.rope_sin.size(), static_cast<int64_t>(N) * angles, "the image's rope sines");

  // The scratch of one encode, local (so encode() is stateless and thread-safe): the two hidden-state buffers, the
  // norm's output and the attention's output [N][hidden]; the q / k / v and then the MLP's hidden [N][max(3H, I)];
  // the merger's rows [T][merged_dim]; one query row's attention in double. Left unwritten: every buffer is written
  // where it is read (util::UninitVector).
  const size_t h_words = static_cast<size_t>(std::max(3 * H, I));
  util::UninitVector<uint16_t> x0(static_cast<size_t>(N) * H), x1(static_cast<size_t>(N) * H), xn(static_cast<size_t>(N) * H),
      o(static_cast<size_t>(N) * H), h(static_cast<size_t>(N) * h_words), mrg(static_cast<size_t>(T) * vc_.merged_dim());
  util::UninitVector<double> attn_row(static_cast<size_t>(H));
  const CpuLinears L = cpu_linears(vc_);

  // The patch embedding and the position grid: the patches through the embedding's linear, then the position table's
  // four taps per patch added (the grid preprocess() sampled bilinearly).
  k::vit_linear_cpu(N, L.embed, in.patches.data(), w_.patch_w.data(), w_.patch_b.data(), nullptr, x0.data());
  k::vit_pos_add_ref(N, H, w_.pos.data(), in.pos_idx.data(), in.pos_w.data(), x0.data());

  // The blocks, the hidden state staying in x0: the attention's residual sum goes to x1, the MLP's back to x0.
  const float *cs = in.rope_cos.data(), *sn = in.rope_sin.data();
  for (const VisionCpuWeights::Block &B : w_.blocks) {
    k::vit_layer_norm_ref(N, H, x0.data(), B.n1g.data(), B.n1b.data(), kLnEps, xn.data());
    k::vit_linear_cpu(N, L.qkv, xn.data(), B.qkv_w.data(), B.qkv_b.data(), nullptr, h.data());
    k::vit_rope_ref(N, vc_.heads, vc_.head_dim(), cs, sn, h.data());
    for (int r = 0; r < N; ++r) {  // the attention one query row at a time (vit_attention_ref: double, one rounding)
      k::vit_attention_ref(N, vc_.heads, vc_.head_dim(), h.data(), r, attn_row.data());
      for (int j = 0; j < H; ++j) o[static_cast<size_t>(r) * H + j] = k::bf16_bits(attn_row[static_cast<size_t>(j)]);
    }
    k::vit_linear_cpu(N, L.proj, o.data(), B.proj_w.data(), B.proj_b.data(), x0.data(), x1.data());
    k::vit_layer_norm_ref(N, H, x1.data(), B.n2g.data(), B.n2b.data(), kLnEps, xn.data());
    k::vit_linear_cpu(N, L.fc1, xn.data(), B.fc1_w.data(), B.fc1_b.data(), nullptr, h.data());
    k::vit_linear_cpu(N, L.fc2, h.data(), B.fc2_w.data(), B.fc2_b.data(), x1.data(), x0.data());
  }

  // The merger: the per-patch norm, then each 2 x 2 group of patches as one row (the norm's [N][hidden] read as
  // [T][merged_dim], the group's patches consecutive in merge order), fc1 + GELU(erf), fc2 into the caller's rows.
  k::vit_layer_norm_ref(N, H, x0.data(), w_.mn_g.data(), w_.mn_b.data(), kLnEps, xn.data());
  k::vit_linear_cpu(T, L.merger_fc1, xn.data(), w_.m1_w.data(), w_.m1_b.data(), nullptr, mrg.data());
  k::vit_linear_cpu(T, L.merger_fc2, mrg.data(), w_.m2_w.data(), w_.m2_b.data(), nullptr, out);
}

}  // namespace xenithium::arch
