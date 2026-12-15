#pragma once
#include "tasks_tracker.hpp"
#include "auto_frame.hpp"
#include <string_view>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

namespace sight {

// One-way, per-OBS-process tracking signal channel. Copying a snapshot
// never calls the model. All coordinates are normalized in the producer's
// native OBS video source, not the downscaled model input, OBS scene
// canvas, or display coordinates. source_width/height are the *native*
// producer-video dimensions even when inference runs at 256/512/640 px.
using SourceIdentity=std::array<char,36>;
inline SourceIdentity source_identity(std::string_view uuid){
    SourceIdentity out{};
    if(uuid.size()==out.size())std::copy(uuid.begin(),uuid.end(),out.begin());
    return out;
}
struct TrackingSignal {
    TrackingKind kind = TrackingKind::Face;
    TrackingData data;
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint64_t sequence = 0;
    uint64_t publisher = 0;
    SourceIdentity source{};
    std::chrono::steady_clock::time_point updated{};
    bool matte=false;
    std::optional<FrameRect> matte_bounds;
};

struct FramingSignal {
    std::optional<FrameRect> subject;
    uint32_t width=0,height=0;
    uint64_t publisher=0;
};
enum class FramingRead {Missing,Busy,Ready,Expired,Unsupported,WrongSource,UnknownSource};
enum class TrackingRead { Unavailable, Unchanged, Changed };

class TrackingSignalBus {
public:
    static uint64_t new_publisher_id();
    static bool publish(const std::string& channel, uint64_t publisher,
                        TrackingKind kind, const TrackingData& points,
                        uint32_t width, uint32_t height, SourceIdentity source={});
    static bool publish_matte(const std::string& channel,uint64_t publisher,
        std::optional<FrameRect> bounds,uint32_t width,uint32_t height,
        SourceIdentity source,std::chrono::steady_clock::time_point captured);
    // Atomic preflight + publication of three synchronized Holistic output
    // modalities. Readers see each publication with the same updated time,
    // and a collision on ANY channel rejects the whole group.
    static bool publish_group(const std::array<std::string,3>& channels,
                              uint64_t publisher,
                              const std::array<TrackingData,3>& data,
                              uint32_t width, uint32_t height, SourceIdentity source={});
    // Copies an immutable snapshot. A newly published empty detection still
    // reads as a valid snapshot, with data.landmarks.empty() == true.
    static bool read(const std::string& channel, std::chrono::milliseconds max_age,
                     TrackingSignal& out);
    // Retain an immutable observation; replacement or withdrawal does not invalidate it.
    static std::shared_ptr<const TrackingSignal> read_shared(
        const std::string& channel, std::chrono::milliseconds max_age);
    static std::shared_ptr<const TrackingSignal> try_read_shared(
        const std::string& channel, std::chrono::milliseconds max_age);
    // A globally unique publication sequence may omit an unchanged payload.
    // Freshness and existence are always checked under the same lock.
    // On Unchanged or Unavailable, out is left untouched.
    static TrackingRead read_if_changed(const std::string& channel,
                                       std::chrono::milliseconds max_age,
                                       uint64_t known_sequence, TrackingSignal& out);
    // No vector copies or waiting on the render thread.
    static FramingRead try_read_framing(const std::string& channel,
        std::chrono::milliseconds max_age,FramingSignal& out,
        std::optional<SourceIdentity> expected={});
    static void withdraw(const std::string& channel, uint64_t publisher);
    static void clear_for_tests();
};
}
