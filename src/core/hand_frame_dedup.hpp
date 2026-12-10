#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <vector>

namespace sight {

// Rendered-frame suppression for tracking inference workers. Exact equality
// remains the default; optional coarse luma comparison tolerates sensor noise.
// Rendered image equality does not establish native camera timestamps;
// filtering and overlays can also change pixels between camera frames.
// A 250ms heartbeat maintains the shared VRM signal's freshness on a
// motionless scene and advances the MediaPipe VIDEO timestamp.
// Keep all comparisons on the inference worker, never graphics thread.
class TrackingFrameDedup {
public:
  using Clock = std::chrono::steady_clock;
  static constexpr auto kRefresh = std::chrono::milliseconds(250);
  explicit TrackingFrameDedup(unsigned warmup=1)
      : warmup_(std::max(1u,warmup)) {}

  bool set_perceptual(bool enabled) {
    if (enabled == perceptual_) return false;
    reset();
    perceptual_ = enabled;
    if (enabled) std::vector<uint8_t>().swap(previous_);
    return true;
  }

  bool should_infer(const std::vector<uint8_t> &pixels, uint32_t width,
                    uint32_t height, Clock::time_point now) const {
    if (!valid(pixels,width,height)) return false;
    if (accepted_ < warmup_ || !has_previous_ || width != width_ || height != height_ ||
        now < last_inference_ || now - last_inference_ >= kRefresh)
      return true;
    if (!perceptual_)
      return !std::equal(pixels.begin(), pixels.end(), previous_.begin());
    const auto grid = luma_grid(pixels,width,height);
    unsigned sum = 0;
    for (size_t i=0;i<grid.size();++i) {
      const auto delta = unsigned(std::abs(int(grid[i])-int(previous_grid_[i])));
      if (delta >= 10) return true;
      sum += delta;
    }
    // Mean absolute difference >= 1.5 levels triggers a new observation.
    return 2*sum >= 3*grid.size();
  }

  // Call only after a successful inference, and only with the same
  // generation/model so an old image cannot poison a newly loaded task.
  void accept(std::vector<uint8_t> &&pixels, uint32_t width, uint32_t height,
              Clock::time_point now) {
    if (!valid(pixels,width,height)) return;
    if (perceptual_) previous_grid_=luma_grid(pixels,width,height);
    else previous_=std::move(pixels);
    has_previous_=true;
    width_ = width;
    height_ = height;
    last_inference_ = now;
    if (accepted_ < warmup_) ++accepted_;
  }

  // Recycle exact-mode buffers without keeping full-size perceptual history.
  void accept_recycle(std::vector<uint8_t> &pixels, uint32_t width,
                      uint32_t height, Clock::time_point now) {
    if (!valid(pixels,width,height)) return;
    if (perceptual_) previous_grid_=luma_grid(pixels,width,height);
    else previous_.swap(pixels);
    has_previous_=true;
    width_=width;
    height_=height;
    last_inference_=now;
    if (accepted_<warmup_) ++accepted_;
  }

  void reset() {
    previous_.clear();
    has_previous_=false;
    width_ = height_ = 0;
    last_inference_ = {};
    accepted_ = 0;
  }

private:
  static constexpr unsigned GridW=32, GridH=18;
  using Grid=std::array<uint8_t,GridW*GridH>;
  static bool valid(const std::vector<uint8_t>& pixels,uint32_t w,uint32_t h) {
    return w && h && pixels.size()%4==0 && uint64_t(w)*h==pixels.size()/4;
  }
  static Grid luma_grid(const std::vector<uint8_t>& pixels,uint32_t w,uint32_t h) {
    Grid result{};
    for (unsigned y=0;y<GridH;++y) {
      const auto sy=uint64_t(2*y+1)*h/(2*GridH);
      for (unsigned x=0;x<GridW;++x) {
        const auto sx=uint64_t(2*x+1)*w/(2*GridW);
        const auto i=(sy*w+sx)*4;
        result[y*GridW+x]=uint8_t((77u*pixels[i]+150u*pixels[i+1]+29u*pixels[i+2]+128u)>>8);
      }
    }
    return result;
  }
  bool perceptual_=false,has_previous_=false;
  Grid previous_grid_{};
  unsigned warmup_=1, accepted_=0;
  std::vector<uint8_t> previous_;
  uint32_t width_ = 0, height_ = 0;
  Clock::time_point last_inference_{};
};
// Keep the existing hand policy and its tests source-compatible.
using HandFrameDedup = TrackingFrameDedup;
} // namespace sight
