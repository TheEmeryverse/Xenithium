// Xenithium · the vision encoder's linear layer on the host (vit_cpu.hpp). Host-only: bf16 as raw bits, fp32
// accumulation, one rounding at the end, matching vit_linear's rounding points.
#include "xenithium/kernels/encoder/vit_cpu.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

float vit_gelu_tanh_f(float x) {
  // 0.5*x*(1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

float vit_gelu_erf_f(float x) {
  // 0.5*x*(1 + erf(x / sqrt(2)))
  return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
}

namespace {
// bf16 -> fp32, inlined: the same bits as kernels::bf16_value (defined in pack.cpp, a different TU), but here so the
// compiler keeps the conversion in registers instead of making a cross-TU call twice per multiply-add in the GEMM's
// inner loop. Identical result, bit for bit.
inline float bf16_f(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}
}  // namespace

void vit_linear_cpu(int m, const VitCpuLinearShape &s, const uint16_t *a, const uint16_t *w,
                    const uint16_t *bias, const uint16_t *res, uint16_t *out) {
  const int n = s.n, k = s.k;
  for (int i = 0; i < m; ++i) {
    const uint16_t *ar = a + static_cast<size_t>(i) * s.lda;
    uint16_t *orow = out + static_cast<size_t>(i) * s.ldo;
    for (int j = 0; j < n; ++j) {
      const uint16_t *wr = w + static_cast<size_t>(j) * k;
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) acc += bf16_f(ar[kk]) * bf16_f(wr[kk]);
      if (s.bias && bias) acc += bf16_value(bias[j]);
      if (s.act == VitCpuAct::gelu_tanh)
        acc = vit_gelu_tanh_f(acc);
      else if (s.act == VitCpuAct::gelu_erf)
        acc = vit_gelu_erf_f(acc);
      if (s.residual && res) acc += bf16_value(res[static_cast<size_t>(i) * s.ldo + j]);
      orow[j] = bf16_bits(acc);
    }
  }
}

}  // namespace xenithium::kernels
