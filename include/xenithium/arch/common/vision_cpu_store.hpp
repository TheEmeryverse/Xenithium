// Xenithium · the CPU vision store's tower (issue #149): the ImageTower face over arch::VisionTowerCpu that
// ImageStore drives when XEN_VISION_READER is cpu, and the store over it.
//
// The card's tower (arch/common/vision.hpp) and this one meet the same concept (ImageTower, image_store.hpp), so one
// store (ImageStore) serves both: the image rows, the leases, the LRU and the encode-ahead are the store's, and the
// only difference is where the encode runs. VisionTowerCpu (vision_cpu.hpp) is the stateless arithmetic; this is the
// job state the store's parts protocol needs (can_begin / encode_begin / encode_advance / take_finished /
// encode_drop) plus the copies that land the rows: the encode writes a host staging buffer, then every card's queue
// copies it into that card's pool rows (the store's dst pointers), so the embedding gather reads them as it reads a
// card's encode's rows.
//
// The encode is the monolithic one VisionTowerCpu's header describes: encode_advance runs a whole image (seconds on
// the host GEMM of today) and the engine thread waits for it (a split into parts, or a worker thread, is the
// follow-up); the budget is therefore not spent in pieces - one image per call, at most one under way (can_begin).
// The job state is the engine thread's, as the store calls every part of it.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/arch/common/encode_times.hpp"
#include "xenithium/arch/common/image_store.hpp"
#include "xenithium/arch/common/vision_cpu.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch {

class VisionCpuTower {
 public:
  using Input = model::VisionInput;
  using Config = model::VisionConfig;

  VisionCpuTower(Fabric &fab, VisionCpuWeights w, const model::VisionConfig &vc, int max_patches);
  VisionCpuTower(const VisionCpuTower &) = delete;
  VisionCpuTower &operator=(const VisionCpuTower &) = delete;

  int max_patches() const { return max_patches_; }
  size_t values_per_patch() const { return tower_.values_per_patch(); }
  int out_dim() const { return tower_.out_dim(); }

  // One encode at a time (the encode is whole, on the engine thread): false while one is under way.
  [[nodiscard]] bool can_begin(int) const { return jobs_.empty(); }
  // Starts an encode (nothing runs yet; `in` must live until it ends - the store keeps it; `dst` is every card's pool
  // rows for the image, tag names it in take_finished()).
  void encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag = 0);
  // Runs every encode under way whole and reports true once none is left (budget_ms is not spent in pieces: the
  // encode is one piece). take_finished hands back the ones that ended, their rows in every card's pool.
  [[nodiscard]] bool encode_advance(double);
  struct Finished {
    uint64_t tag = 0;
    EncodeTimes times{};
  };
  [[nodiscard]] std::vector<Finished> take_finished();
  void encode_drop();
  [[nodiscard]] bool encoding() const { return !jobs_.empty(); }
  [[nodiscard]] int encodes_under_way() const { return static_cast<int>(jobs_.size()); }

 private:
  struct Job {
    const model::VisionInput *in = nullptr;  // the store keeps it alive until the encode ends
    std::vector<void *> dst;                 // every card's pool rows for the image
    uint64_t tag = 0;
  };
  Fabric &fab_;
  VisionTowerCpu tower_;
  model::VisionConfig vc_;
  int max_patches_;
  std::vector<Job> jobs_;
  std::vector<Finished> done_;
  std::vector<uint16_t> staging_;  // the encode's rows before the copies to the cards
};

using VisionCpuStore = ImageStore<VisionCpuTower>;  // the CPU vision store (image_store.hpp)

}  // namespace xenithium::arch
