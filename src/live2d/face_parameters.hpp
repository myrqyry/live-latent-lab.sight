#pragma once
#include "core/tracking_signal_bus.hpp"
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace sight::live2d {
struct Parameter { std::string id; float minimum, neutral, maximum; };
using Values=std::map<std::string,float>;
struct HeadPose { float yaw, pitch, roll; };
std::optional<HeadPose> face_head_pose(const TrackingSignal*);
using IndexedValues=std::vector<std::optional<float>>;
enum class ParameterRole {
    Other,EyeL,EyeR,MouthOpen,MouthForm,BrowLY,BrowRY,BrowLAngle,BrowRAngle,
    EyeLSmile,EyeRSmile,Cheek,Pucker,Funnel,GazeX,GazeY,HeadX,HeadY,HeadZ,
    BodyX,BodyY,BodyZ,BodyLean,ArmL,ArmR,Breath
};
struct ParameterBinding {
    ParameterRole role=ParameterRole::Other;
    bool usable=false,face_valid=false,lip=false,blink=false;
    unsigned vowel=0;
};
struct CompiledParameters {
    std::vector<ParameterBinding> bindings;
    bool unique=true;
};
CompiledParameters compile_parameters(const std::vector<Parameter>&,
    const std::vector<std::string>& lips={},const std::vector<std::string>& blinks={});
void face_parameters_into(const TrackingSignal*,const std::vector<Parameter>&,
    const CompiledParameters&,IndexedValues&);
void face_parameters_into(const TrackingSignal*,const std::vector<Parameter>&,
    const CompiledParameters&,IndexedValues&,std::optional<HeadPose> rest);
void body_parameters_into(const TrackingSignal*,const std::vector<Parameter>&,
    const CompiledParameters&,IndexedValues&);
void audio_parameters_into(float,const std::vector<Parameter>&,
    const CompiledParameters&,IndexedValues&,bool max_blend);
std::string_view standard_parameter(std::string_view id);
// Only actual rig parameters supplied by the runtime may be written.
// Explicit lip IDs come from the package, not guessed from numeric order.
Values face_parameters(const TrackingSignal*,const std::vector<Parameter>&,
                       const std::vector<std::string>& lip_ids={});
Values face_parameters(const TrackingSignal*,const std::vector<Parameter>&,
    const std::vector<std::string>&,std::optional<HeadPose> rest);
Values body_parameters(const TrackingSignal*,const std::vector<Parameter>&);
Values audio_parameters(float,const std::vector<Parameter>&,const std::vector<std::string>& lip_ids={});
}
