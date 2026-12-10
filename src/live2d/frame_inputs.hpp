#pragma once
#include "audio_articulation.hpp"
#include <optional>
namespace sight::live2d {
enum class LipSyncSource {FaceOnly=0,AudioOnly=1,MaxBlend=2};
struct FrameInputs {
    const TrackingSignal* face=nullptr;
    const TrackingSignal* body=nullptr;
    std::optional<float> audio_opening;
    std::optional<Articulation> articulation;
    LipSyncSource lip_sync=LipSyncSource::FaceOnly;
};
// Only mapped rig parameters enter the tracking layer. Face overrides body;
// explicit audio modes resolve overlapping authored lip IDs deterministically.
inline Values frame_parameters(const FrameInputs& inputs,const std::vector<Parameter>& rig,
                               const std::vector<std::string>& lips){
    auto values=body_parameters(inputs.body,rig);
    for(const auto& [id,value]:face_parameters(inputs.face,rig,lips))values[id]=value;
    if(inputs.lip_sync!=LipSyncSource::FaceOnly){
        if(inputs.audio_opening)for(const auto& [id,value]:audio_parameters(*inputs.audio_opening,rig,lips)){
            auto [it,inserted]=values.try_emplace(id,value);
            if(!inserted)it->second=inputs.lip_sync==LipSyncSource::MaxBlend?std::max(it->second,value):value;
        }
        if(inputs.articulation)for(const auto& [id,value]:articulation_parameters(*inputs.articulation,rig,lips))
            values[id]=value;
    }
    return values;
}
}
