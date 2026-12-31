// Xenithium · the CPU vision store's tower (vision_cpu_store.hpp).
#include "xenithium/arch/common/vision_cpu_store.hpp"

#include <chrono>
#include <stdexcept>
#include <string>

namespace xenithium::arch {

VisionCpuTower::VisionCpuTower(Fabric &fab, VisionCpuWeights w, const model::VisionConfig &vc, int max_patches)
    : fab_(fab), tower_(std::move(w), vc), vc_(vc), max_patches_(max_patches) {}

void VisionCpuTower::encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  if (dst.size() != fab_.size())
    throw std::invalid_argument("vision cpu tower: rows on " + std::to_string(dst.size()) + " cards, the fabric has " + std::to_string(fab_.size()));
  jobs_.push_back(Job{.in = &in, .dst = dst, .tag = tag});
}

bool VisionCpuTower::encode_advance(double) {
  for (Job &j : jobs_) {
    const auto t0 = std::chrono::steady_clock::now();
    const int tokens = j.in->tokens(vc_.merge);
    staging_.resize(static_cast<size_t>(tokens) * static_cast<size_t>(tower_.out_dim()));
    tower_.encode(*j.in, staging_.data());
    const size_t bytes = staging_.size() * sizeof(uint16_t);
    for (size_t c = 0; c < j.dst.size(); ++c) fab_.compute(c).memcpy(j.dst[c], staging_.data(), bytes);
    for (size_t c = 0; c < j.dst.size(); ++c) fab_.compute(c).wait();
    Finished f;
    f.tag = j.tag;
    f.times.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    f.times.parts = 1;
    f.times.host = true;
    done_.push_back(f);
  }
  jobs_.clear();
  return true;
}

std::vector<VisionCpuTower::Finished> VisionCpuTower::take_finished() {
  std::vector<Finished> out;
  out.swap(done_);
  return out;
}

void VisionCpuTower::encode_drop() {
  jobs_.clear();
  done_.clear();
}

}  // namespace xenithium::arch
