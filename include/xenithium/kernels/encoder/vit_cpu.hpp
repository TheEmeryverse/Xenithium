// Xenithium · the vision encoder's linear layer on the host (CPU), the foundation of the CPU vision path
// (issue #149). Mirrors vit_linear's semantics — bf16 in, fp32 accumulation and post-ops, one rounding at the end —
// but host-only over bf16 bits (uint16_t), the form the host references (vit_ref) use, so it needs no SYCL.
// Naive triple loop: correct, not fast; an AVX2 / AVX-512 BF16 GEMM is the follow-up.
#pragma once

#include <cstdint>

namespace xenithium::kernels {

// Activation choices, mirroring VitAct.
enum class VitCpuAct : int { none = 0, gelu_tanh = 1, gelu_erf = 2 };

// One linear layer's shape: out [m][n] (row stride ldo) from a [m][k] (row stride lda); w is [n][k] row-major
// (the checkpoint's own layout). bias / res are used exactly where the flags say.
struct VitCpuLinearShape {
  int n = 0, k = 0;
  int lda = 0, ldo = 0;
  VitCpuAct act = VitCpuAct::none;
  bool bias = false, residual = false;
};

// out[i][j] = bf16(act(sum_k a[i][k]*w[j][k] + bias[j]) [+ res[i][j]]); fp32 accumulation, one final rounding.
void vit_linear_cpu(int m, const VitCpuLinearShape &s, const uint16_t *a, const uint16_t *w,
                    const uint16_t *bias, const uint16_t *res, uint16_t *out);

// gelu helpers (fp32), for the tower's MLP.
float vit_gelu_tanh_f(float x);
float vit_gelu_erf_f(float x);

}  // namespace xenithium::kernels
