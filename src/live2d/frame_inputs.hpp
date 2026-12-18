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
    std::optional<HeadPose> head_rest;
};
// Only mapped rig parameters enter the tracking layer. Face overrides body;
// explicit audio modes resolve overlapping authored lip IDs deterministically.
inline Values frame_parameters(const FrameInputs& inputs,const std::vector<Parameter>& rig,
                               const std::vector<std::string>& lips){
    auto values=body_parameters(inputs.body,rig);
    for(const auto& [id,value]:face_parameters(inputs.face,rig,lips,inputs.head_rest))values[id]=value;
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
// The caller owns stable load-time bindings and pre-sized scratch storage.
// Duplicate-ID packages retain the legacy first/last writer map semantics.
inline void frame_parameters_into(const FrameInputs& inputs,const std::vector<Parameter>& rig,
    const std::vector<std::string>& lips,const CompiledParameters& compiled,IndexedValues& out){
    std::fill(out.begin(),out.end(),std::nullopt);
    if(!compiled.unique){
        const auto mapped=frame_parameters(inputs,rig,lips);
        for(size_t i=0;i<rig.size();++i)if(auto it=mapped.find(rig[i].id);it!=mapped.end())out[i]=it->second;
        return;
    }
    body_parameters_into(inputs.body,rig,compiled,out);
    face_parameters_into(inputs.face,rig,compiled,out,inputs.head_rest);
    if(inputs.lip_sync==LipSyncSource::FaceOnly)return;
    if(inputs.audio_opening)audio_parameters_into(*inputs.audio_opening,rig,compiled,out,inputs.lip_sync==LipSyncSource::MaxBlend);
    if(inputs.articulation)for(size_t i=0;i<rig.size();++i){
        const auto& b=compiled.bindings[i];
        if(!b.usable||!b.vowel)continue;
        const auto& p=rig[i];const auto a=*inputs.articulation;
        const float w=vowel_weight(a,static_cast<Vowel>(b.vowel));
        out[i]=p.neutral+w*(p.maximum-p.neutral);
    }
}

}
