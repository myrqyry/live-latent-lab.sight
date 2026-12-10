#include "face_parameters.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <string_view>
namespace sight::live2d {
namespace {
using Maybe=std::optional<float>;
Maybe score(const TrackingData& data,std::string_view name){
    if(data.blendshapes.size()!=data.blendshape_names.size()||data.blendshapes.size()>64)return {};
    Maybe value;
    for(size_t i=0;i<data.blendshape_names.size();++i){
        if(data.blendshape_names[i]!=name)continue;
        if(value||!std::isfinite(data.blendshapes[i]))return {};
        value=std::clamp(data.blendshapes[i],0.f,1.f);
    }
    return value;
}
Maybe difference(const TrackingData& data,std::string_view positive,std::string_view negative){
    auto p=score(data,positive),n=score(data,negative);
    if(!p&&!n)return {};
    return p.value_or(0)-n.value_or(0);
}
Maybe average(Maybe a,Maybe b){
    if(a&&b)return (*a+*b)*.5f;
    return a?a:b;
}
}
std::string_view standard_parameter(std::string_view id){
    // Explicit legacy Cubism 2-style IDs used in converted MOC3 rigs.
    static constexpr std::pair<std::string_view,std::string_view> aliases[]={
        {"PARAM_EYE_L_OPEN","ParamEyeLOpen"},{"PARAM_EYE_R_OPEN","ParamEyeROpen"},
        {"PARAM_MOUTH_OPEN_Y","ParamMouthOpenY"},{"PARAM_MOUTH_FORM","ParamMouthForm"},
        {"PARAM_EYE_BALL_X","ParamEyeBallX"},{"PARAM_EYE_BALL_Y","ParamEyeBallY"},
        {"PARAM_ANGLE_X","ParamAngleX"},{"PARAM_ANGLE_Y","ParamAngleY"},
        {"PARAM_ANGLE_Z","ParamAngleZ"},{"PARAM_BREATH","ParamBreath"},
        {"PARAM_BROW_L_Y","ParamBrowLY"},{"PARAM_BROW_R_Y","ParamBrowRY"},
        {"PARAM_BROW_L_ANGLE","ParamBrowLAngle"},{"PARAM_BROW_R_ANGLE","ParamBrowRAngle"},
        {"PARAM_EYE_L_SMILE","ParamEyeLSmile"},{"PARAM_EYE_R_SMILE","ParamEyeRSmile"},
        {"PARAM_CHEEK","ParamCheek"},{"PARAM_MOUTH_PUCKER","ParamMouthPucker"},
        {"PARAM_MOUTH_FUNNEL","ParamMouthFunnel"},
        {"PARAM_BODY_ANGLE_X","ParamBodyAngleX"},{"PARAM_BODY_ANGLE_Y","ParamBodyAngleY"},
        {"PARAM_BODY_ANGLE_Z","ParamBodyAngleZ"}
    };
    for(auto [legacy,modern]:aliases)if(id==legacy)return modern;
    return id;
}
Values face_parameters(const TrackingSignal* face,const std::vector<Parameter>& rig,
                       const std::vector<std::string>& lip_ids){
    Values out;
    if(!face||face->kind!=TrackingKind::Face||face->data.landmarks.size()<468)return out;
    const auto& data=face->data;
    const auto left=score(data,"eyeBlinkLeft"),right=score(data,"eyeBlinkRight");
    const auto jaw=score(data,"jawOpen");
    const auto mouth=average(difference(data,"mouthSmileLeft","mouthFrownLeft"),
                             difference(data,"mouthSmileRight","mouthFrownRight"));
    const auto gaze_x=average(difference(data,"eyeLookOutLeft","eyeLookInLeft"),
                              difference(data,"eyeLookInRight","eyeLookOutRight"));
    const auto gaze_y=average(difference(data,"eyeLookUpLeft","eyeLookDownLeft"),
                              difference(data,"eyeLookUpRight","eyeLookDownRight"));
    const auto inner=score(data,"browInnerUp");
    auto brow=[&](std::string_view outer_name,std::string_view down_name){
        const auto up=average(inner,score(data,outer_name)),down=score(data,down_name);
        return !up&&!down?Maybe{}:Maybe{up.value_or(0)-down.value_or(0)};
    };
    auto brow_angle=[&](std::string_view outer_name){
        const auto outer=score(data,outer_name);
        return !inner&&!outer?Maybe{}:Maybe{inner.value_or(0)-outer.value_or(0)};
    };
    const auto brow_l=brow("browOuterUpLeft","browDownLeft"),brow_r=brow("browOuterUpRight","browDownRight");
    const auto brow_angle_l=brow_angle("browOuterUpLeft"),brow_angle_r=brow_angle("browOuterUpRight");
    const auto squint_l=score(data,"eyeSquintLeft"),squint_r=score(data,"eyeSquintRight");
    const auto cheek=score(data,"cheekPuff"),pucker=score(data,"mouthPucker"),funnel=score(data,"mouthFunnel");
    Maybe yaw,pitch,roll;
    if(data.has_head_transform&&std::all_of(data.head_transform.begin(),data.head_transform.end(),
                                           [](float f){return std::isfinite(f);})){
        const auto& m=data.head_transform;
        const float x=std::hypot(m[0],m[4]),yz=std::hypot(m[9],m[10]);
        if(x>1e-5f&&yz>1e-5f){
            constexpr float degrees=57.2957795131f;
            // Starting convention from the existing Sight head rotation.
            // Live model visual calibration remains a separate gate.
            yaw=degrees*std::atan2(m[8],x);
            pitch=-degrees*std::atan2(m[9],m[10]);
            roll=degrees*std::atan2(m[4],m[0]);
        }
    }
    std::set<std::string> seen,duplicates;
    for(auto& p:rig)if(!seen.insert(p.id).second)duplicates.insert(p.id);
    for(auto& p:rig){
        if(p.id.empty()||duplicates.contains(p.id)||!std::isfinite(p.minimum)||!std::isfinite(p.neutral)||
           !std::isfinite(p.maximum)||p.minimum>p.neutral||p.neutral>p.maximum)continue;
        const auto id=standard_parameter(p.id);
        Maybe value;
        auto signed_value=[&](Maybe s)->Maybe{
            if(!s)return {};
            return p.neutral+*s*(*s<0?p.neutral-p.minimum:p.maximum-p.neutral);
        };
        auto positive_value=[&](Maybe s)->Maybe{
            if(!s)return {};
            return p.neutral+*s*(p.maximum-p.neutral);
        };
        if(id=="ParamEyeLOpen"&&left)value=p.neutral-*left*(p.neutral-p.minimum);
        else if(id=="ParamEyeROpen"&&right)value=p.neutral-*right*(p.neutral-p.minimum);
        else if((lip_ids.empty()?id=="ParamMouthOpenY":
                 std::find(lip_ids.begin(),lip_ids.end(),p.id)!=lip_ids.end())&&jaw)
            value=p.neutral+*jaw*(p.maximum-p.neutral);
        else if(id=="ParamMouthForm")value=signed_value(mouth);
        else if(id=="ParamBrowLY")value=signed_value(brow_l);
        else if(id=="ParamBrowRY")value=signed_value(brow_r);
        else if(id=="ParamBrowLAngle")value=signed_value(brow_angle_l);
        else if(id=="ParamBrowRAngle")value=signed_value(brow_angle_r);
        else if(id=="ParamEyeLSmile")value=positive_value(squint_l);
        else if(id=="ParamEyeRSmile")value=positive_value(squint_r);
        else if(id=="ParamCheek")value=positive_value(cheek);
        else if(id=="ParamMouthPucker")value=positive_value(pucker);
        else if(id=="ParamMouthFunnel")value=positive_value(funnel);
        else if(id=="ParamEyeBallX")value=signed_value(gaze_x);
        else if(id=="ParamEyeBallY")value=signed_value(gaze_y);
        else if(id=="ParamAngleX"&&yaw)value=p.neutral+*yaw;
        else if(id=="ParamAngleY"&&pitch)value=p.neutral+*pitch;
        else if(id=="ParamAngleZ"&&roll)value=p.neutral+*roll;
        if(value&&std::isfinite(*value))out.emplace(p.id,std::clamp(*value,p.minimum,p.maximum));
    }
    return out;
}
namespace {
bool usable(const Parameter& p){
    return !p.id.empty()&&std::isfinite(p.minimum)&&std::isfinite(p.neutral)&&
        std::isfinite(p.maximum)&&p.minimum<=p.neutral&&p.neutral<=p.maximum;
}
}
Values audio_parameters(float opening,const std::vector<Parameter>& rig,const std::vector<std::string>& lips){
    Values out;opening=std::isfinite(opening)?std::clamp(opening,0.f,1.f):0.f;
    for(const auto& p:rig)if(usable(p)&&(lips.empty()?standard_parameter(p.id)=="ParamMouthOpenY":
        std::find(lips.begin(),lips.end(),p.id)!=lips.end()))
        out.emplace(p.id,p.neutral+opening*(p.maximum-p.neutral));
    return out;
}
Values body_parameters(const TrackingSignal* body,const std::vector<Parameter>& rig){
    Values out;
    // MediaPipe world pose only: never interpret normalized image depth as meters.
    if(!body||body->kind!=TrackingKind::Body||body->data.world_landmarks.size()!=33)return out;
    const auto& points=body->data.world_landmarks;
    auto valid=[&](unsigned i){const auto& p=points[i];return std::isfinite(p.confidence)&&p.confidence>=.5f&&
        std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z);};
    if(!valid(11)||!valid(12)||!valid(23)||!valid(24))return out;
    const auto& l=points[11];const auto& r=points[12];
    const auto& lh=points[23];const auto& rh=points[24];
    const float sx=l.x-r.x,sy=l.y-r.y,sz=l.z-r.z;
    const float tx=(l.x+r.x-lh.x-rh.x)*.5f,ty=(l.y+r.y-lh.y-rh.y)*.5f,tz=(l.z+r.z-lh.z-rh.z)*.5f;
    const float span=std::hypot(sx,sz),height=std::hypot(tx,ty);
    if(span<.03f||height<.03f)return out;
    constexpr float degrees=57.2957795131f;
    const float yaw=degrees*std::atan2(sz,std::abs(sx));
    const float pitch=degrees*std::atan2(tz,height);
    const float roll=degrees*std::atan2(sy,span);
    const float lean=degrees*std::atan2(tx,std::abs(ty));
    auto arm=[&](unsigned shoulder,unsigned elbow)->Maybe{
        if(!valid(elbow))return {};
        const auto& a=points[shoulder];const auto& b=points[elbow];
        const float dx=b.x-a.x,dy=b.y-a.y,dz=b.z-a.z;
        const float length=std::hypot(dx,dy,dz);
        if(length<.03f)return {};
        // Authored swing, not a skeletal IK solution: outward lift from resting arm.
        return std::clamp((shoulder==11?dx:-dx)/length,0.f,1.f);
    };
    for(const auto& p:rig){
        if(!usable(p))continue;
        Maybe v;
        const auto id=standard_parameter(p.id);
        if(id=="ParamBodyAngleX")v=p.neutral+yaw;
        else if(id=="ParamBodyAngleY")v=p.neutral+pitch;
        else if(id=="ParamBodyAngleZ")v=p.neutral+roll;
        else if(p.id=="ParamBodyLean")v=p.neutral+lean;
        else if(p.id=="ParamArmLSwing"){if(auto a=arm(11,13))v=p.neutral+*a*(p.maximum-p.neutral);}
        else if(p.id=="ParamArmRSwing"){if(auto a=arm(12,14))v=p.neutral+*a*(p.maximum-p.neutral);}
        if(v&&std::isfinite(*v))out.emplace(p.id,std::clamp(*v,p.minimum,p.maximum));
    }
    return out;
}
}
