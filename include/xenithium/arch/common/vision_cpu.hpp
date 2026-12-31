// Xenithium · the vision tower on the host (issue #149): the Qwen3-VL-family tower (model::VisionConfig) without a
// card — the one-card pipeline of arch/common/vision.hpp's VisionTower, row for row, over host memory with the host
// references (kernels/encoder/vit_ref.hpp) and the host bf16 GEMM (kernels/encoder/vit_cpu.hpp).
//
// The weights stay in host RAM in the checkpoint's own layouts (bf16 as bits, the LayerNorms' gamma and beta widened
// to fp32 as the norm reference reads them); nothing is uploaded, so a CPU tower reserves no VRAM and the cards keep
// every byte for the model. encode() runs one image whole: the patch embedding, the position grid, the blocks
// (pre-norm attention + MLP) and the merger (LayerNorm per patch, 2 x 2 patches concatenated, fc1 + GELU(erf), fc2),
// into the caller's [tokens][out_hidden] bf16 rows.
//
// The arithmetic is the one-card GPU tower's: the same kernels' semantics — vit_linear's rounding points through
// vit_linear_cpu, the norms, rope, position add and attention of vit_ref. The attention is vit_attention_ref per
// query row (double, no intermediate rounding, one bf16 rounding at the end), the truth the card's attention kernels
// are bounded against, so the rows differ from a card's encode by the card's own roundings, as they do between card
// counts there.
//
// Speed: the host GEMM and the reference attention are plain loops — correct, not fast (an AVX2 / AVX-512 BF16 GEMM
// and a blocked attention are the follow-up). encode() holds no state and its scratch is local, so one tower may
// encode on several threads at once.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/model/vision.hpp"

namespace xenithium::model {
class Checkpoint;
}

namespace xenithium::arch {

// The tower's weights in host RAM, the checkpoint's own layouts: bf16 tensors as bits (uint16_t), the LayerNorms'
// gamma and beta widened to fp32. load_vision_cpu_weights fills it from a checkpoint; a test can fill it by hand.
struct VisionCpuWeights {
  struct Block {
    std::vector<uint16_t> qkv_w, qkv_b, proj_w, proj_b, fc1_w, fc1_b, fc2_w, fc2_b;  // bf16
    std::vector<float> n1g, n1b, n2g, n2b;  // the block's two LayerNorms, fp32
  };
  std::vector<uint16_t> patch_w, patch_b, pos;  // the patch embedding's linear and the position table, bf16
  std::vector<Block> blocks;
  std::vector<float> mn_g, mn_b;                 // the merger's LayerNorm, fp32
  std::vector<uint16_t> m1_w, m1_b, m2_w, m2_b;  // the merger's two linears, bf16
};

// The checkpoint's model.visual.* tensors into host RAM (bf16 as bits, the norms widened to fp32). Throws
// std::invalid_argument without a vision_config, std::runtime_error on a tensor of another dtype or another element
// count.
VisionCpuWeights load_vision_cpu_weights(const model::Checkpoint &ck, const model::VisionConfig &vc);

// The tower over host weights: one image's encode into the caller's rows. The same shapes and the same arithmetic as
// the one-card GPU tower (arch/common/vision.hpp); see this file's header.
class VisionTowerCpu {
 public:
  using Input = model::VisionInput;
  using Config = model::VisionConfig;

  VisionTowerCpu(VisionCpuWeights w, const model::VisionConfig &vc);
  VisionTowerCpu(const VisionTowerCpu &) = delete;
  VisionTowerCpu &operator=(const VisionTowerCpu &) = delete;

  // One image -> out ([tokens][out_hidden] bf16, tokens = patches / merge^2). The input's patches must be whole
  // merge groups and its tables complete, as preprocess() gives them; std::invalid_argument otherwise. Blocks until
  // written; stateless, so several threads may encode at once.
  void encode(const model::VisionInput &in, uint16_t *out) const;

  int out_dim() const { return vc_.out_hidden; }  // a merged token's width
  size_t values_per_patch() const { return static_cast<size_t>(vc_.patch_dim()); }

 private:
  VisionCpuWeights w_;
  model::VisionConfig vc_;
};

}  // namespace xenithium::arch
