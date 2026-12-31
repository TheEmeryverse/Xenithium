// Xenithium · the vision store behind one pointer (issue #149): the view the model, the media hook and the load line
// share, over the Qwen3-VL-family stores - the card's (ImageStore<VisionTower>, XEN_VISION_TOWER gpu) or the host's
// (ImageStore<VisionCpuTower>, cpu). The two stores are different types (ImageStore is a template over the tower),
// and this is the least erasure that carries either through serve::load_vision, the model's set_vision and the media
// hook: an abstract face plus a forwarding handle per store. Nothing here changes what a store does - the handle
// forwards every call to the store it wraps, so the GPU path's rows are the GPU path's rows.
//
// The view is the Qwen3-VL family's: model::VisionInput in, model::VisionConfig out (both towers' Input and Config).
// Muse Glimmer and NemoChonk have their own towers, stores and model setters, and do not go through here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "xenithium/arch/common/image_store.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::arch {

// What the model (set_vision, the prefill's id mapping, the embedding gather), the media hook (an image's ids and its
// lease) and the load line need of a vision store, whatever tower feeds it.
class VisionStoreView {
 public:
  virtual ~VisionStoreView() = default;

  // Engine thread: the chunk's ids mapped for the device (the images they name encoded first), as ImageStore::prepare.
  virtual void prepare(const int32_t *tokens, int m, int32_t *out) = 0;
  // The encode ahead of the prefill calls (core::StepModel::prefill_inputs_*), as ImageStore's.
  virtual bool encode_ahead(const int32_t *tokens, int m) = 0;
  virtual bool encode_advance(double budget_ms) = 0;
  virtual void encode_drop() = 0;
  // Any thread: the image a virtual id names (its first id, tokens and merged grid); the token an id-based input
  // reads at an image position; card c's image rows; the store's vocabulary, card and row counts; its config; the
  // server's pixel cap; the image token.
  virtual bool image(int64_t id, model::MropeImage &out) const = 0;
  virtual int32_t pad_token(int64_t id) const = 0;
  virtual const void *pool(int c) const = 0;
  virtual int64_t vocab() const = 0;
  virtual int cards() const = 0;
  virtual int64_t rows() const = 0;
  virtual const model::VisionConfig &config() const = 0;
  virtual int64_t max_pixels() const = 0;
  virtual int32_t image_token() const = 0;

  // Any thread: the preprocessed image under its content key (ImageStore::add); a null lease = refused, err says why.
  struct Added {
    int64_t base = 0;              // the image's first virtual token id
    int tokens = 0;                // its prompt tokens after merge
    std::shared_ptr<void> lease;  // keeps its rows while the request lives
  };
  virtual Added add(model::VisionInput &&in, ImageAddError &err, const util::ImageHostMs &host) = 0;

  // The store's counters, as ImageStore::Stats.
  struct Stats {
    uint64_t images = 0, encoded = 0, hits = 0, evicted = 0;
    double encode_ms = 0;
    double build_ms = 0;
    util::ImageHostMs host{};
  };
  virtual Stats stats() const = 0;

  // Tower placement (--vision-tower dynamic|gpu; core::TowerPlacement drives these on the engine thread between
  // steps). A tower with no host copy -- the CPU tower, ImageStore<VisionCpuTower> -- reports tower_dynamic() false
  // and the moves refuse, so the engine never builds a placement over it; the GPU tower implements them for real.
  virtual bool tower_dynamic() const = 0;
  virtual bool tower_resident() const = 0;
  virtual size_t tower_bytes() const = 0;
  virtual size_t tower_host_bytes() const = 0;
  virtual bool tower_busy() const = 0;
  virtual bool needs_encode(const int32_t *tokens, int m) const = 0;
  virtual std::string release_tower() = 0;
  virtual std::string upload_tower() = 0;
};

// A concrete store behind the view: forwards every call to the store it references, or owns (serve::load_vision
// owns; a test may hold the store beside the handle). One per store, built where the store is built.
template <class Store>
class VisionStoreHandle final : public VisionStoreView {
 public:
  explicit VisionStoreHandle(Store &store) : store_(&store) {}
  explicit VisionStoreHandle(std::unique_ptr<Store> store) : owned_(std::move(store)), store_(owned_.get()) {}

  void prepare(const int32_t *tokens, int m, int32_t *out) override { store_->prepare(tokens, m, out); }
  bool encode_ahead(const int32_t *tokens, int m) override { return store_->encode_ahead(tokens, m); }
  bool encode_advance(double budget_ms) override { return store_->encode_advance(budget_ms); }
  void encode_drop() override { store_->encode_drop(); }
  bool image(int64_t id, model::MropeImage &out) const override { return store_->image(id, out); }
  int32_t pad_token(int64_t id) const override { return store_->pad_token(id); }
  const void *pool(int c) const override { return store_->pool(c); }
  int64_t vocab() const override { return store_->vocab(); }
  int cards() const override { return store_->cards(); }
  int64_t rows() const override { return store_->rows(); }
  const model::VisionConfig &config() const override { return store_->config(); }
  int64_t max_pixels() const override { return store_->max_pixels; }
  int32_t image_token() const override { return store_->image_token(); }
  Added add(model::VisionInput &&in, ImageAddError &err, const util::ImageHostMs &host) override {
    auto lease = store_->add(std::move(in), err, host);
    if (!lease) return {};
    return Added{.base = lease->base, .tokens = lease->tokens, .lease = std::move(lease)};
  }
  Stats stats() const override {
    const auto s = store_->stats();
    return {.images = s.images, .encoded = s.encoded, .hits = s.hits, .evicted = s.evicted, .encode_ms = s.encode_ms,
            .build_ms = s.build_ms, .host = s.host};
  }

  bool tower_dynamic() const override { return store_->tower_dynamic(); }
  bool tower_resident() const override { return store_->tower_resident(); }
  size_t tower_bytes() const override { return store_->tower_bytes(); }
  size_t tower_host_bytes() const override { return store_->tower_host_bytes(); }
  bool tower_busy() const override { return store_->tower_busy(); }
  bool needs_encode(const int32_t *tokens, int m) const override { return store_->needs_encode(tokens, m); }
  std::string release_tower() override { return store_->release_tower(); }
  std::string upload_tower() override { return store_->upload_tower(); }

 private:
  std::unique_ptr<Store> owned_;
  Store *store_;
};

}  // namespace xenithium::arch
