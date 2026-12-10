#pragma once
#include <obs.h>
#include <cstdint>
#include <optional>

namespace synapse {
// Control/diagnostic thread only. OBS average frame time is not GPU
// utilization, instantaneous timing, or an encoder reservation.
struct RenderPressure {
    std::uint64_t average_ns;
    std::uint32_t fps_num, fps_den;
    static std::optional<RenderPressure> from(std::uint64_t ns,
            std::uint32_t num, std::uint32_t den) {
        if(!ns || !num || !den) return std::nullopt;
        return RenderPressure{ns,num,den};
    }
    double budget_percent() const {
        return double(average_ns)*fps_num/fps_den/10000000.0;
    }
    bool pressed() const { return budget_percent()>=90.0; }
};
inline std::optional<RenderPressure> read_render_pressure() {
    if(!obs_initialized()) return std::nullopt;
    obs_video_info info{};
    if(!obs_get_video_info(&info)) return std::nullopt;
    return RenderPressure::from(obs_get_average_frame_time_ns(),info.fps_num,info.fps_den);
}
}
