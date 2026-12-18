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
namespace {
bool usable(const Parameter& p){
    return !p.id.empty()&&std::isfinite(p.minimum)&&std::isfinite(p.neutral)&&
        std::isfinite(p.maximum)&&p.minimum<=p.neutral&&p.neutral<=p.maximum;
}
ParameterRole role(std::string_view id){
    using R=ParameterRole;
    static constexpr std::pair<std::string_view,R> roles[]={
        {"ParamEyeLOpen",R::EyeL},{"ParamEyeROpen",R::EyeR},{"ParamMouthOpenY",R::MouthOpen},
        {"ParamMouthForm",R::MouthForm},{"ParamBrowLY",R::BrowLY},{"ParamBrowRY",R::BrowRY},
        {"ParamBrowLAngle",R::BrowLAngle},{"ParamBrowRAngle",R::BrowRAngle},
        {"ParamEyeLSmile",R::EyeLSmile},{"ParamEyeRSmile",R::EyeRSmile},{"ParamCheek",R::Cheek},
        {"ParamMouthPucker",R::Pucker},{"ParamMouthFunnel",R::Funnel},{"ParamEyeBallX",R::GazeX},
        {"ParamEyeBallY",R::GazeY},{"ParamAngleX",R::HeadX},{"ParamAngleY",R::HeadY},{"ParamAngleZ",R::HeadZ},
        {"ParamBodyAngleX",R::BodyX},{"ParamBodyAngleY",R::BodyY},{"ParamBodyAngleZ",R::BodyZ},
        {"ParamBodyLean",R::BodyLean},{"ParamArmLSwing",R::ArmL},{"ParamArmRSwing",R::ArmR},{"ParamBreath",R::Breath}
    };
    for(auto [name,r]:roles)if(id==name)return r;
    return R::Other;
}
}
CompiledParameters compile_parameters(const std::vector<Parameter>& rig,
    const std::vector<std::string>& lips,const std::vector<std::string>& blinks){
    CompiledParameters out;out.bindings.reserve(rig.size());
    std::set<std::string_view> seen,duplicates;
    for(const auto& p:rig)if(!seen.insert(p.id).second)duplicates.insert(p.id);
    out.unique=duplicates.empty();
    for(const auto& p:rig){
        ParameterBinding b;
        b.role=role(standard_parameter(p.id));b.usable=usable(p);
        b.face_valid=b.usable&&!duplicates.contains(p.id);
        b.lip=lips.empty()?b.role==ParameterRole::MouthOpen:
            std::find(lips.begin(),lips.end(),p.id)!=lips.end();
        b.blink=b.role==ParameterRole::EyeL||b.role==ParameterRole::EyeR||
            std::find(blinks.begin(),blinks.end(),p.id)!=blinks.end();
        static constexpr std::string_view vowels[]={"","ParamA","ParamI","ParamU","ParamE","ParamO"};
        if(std::find(lips.begin(),lips.end(),p.id)==lips.end())
            for(unsigned i=1;i<6;++i)if(p.id==vowels[i])b.vowel=i;
        out.bindings.push_back(b);
    }
    return out;
}
std::optional<HeadPose> face_head_pose(const TrackingSignal* face){
    if(!face||face->kind!=TrackingKind::Face||face->data.landmarks.size()<468)return {};
    const auto& data=face->data;
    const auto& m=data.head_transform;
    if(!data.has_head_transform||!std::all_of(m.begin(),m.end(),[](float f){return std::isfinite(f);}))return {};
    const float x=std::hypot(m[0],m[4]),yz=std::hypot(m[9],m[10]);
    if(x<=1e-5f||yz<=1e-5f)return {};
    constexpr float degrees=57.2957795131f;
    return HeadPose{degrees*std::atan2(m[8],x),-degrees*std::atan2(m[9],m[10]),degrees*std::atan2(m[4],m[0])};
}
namespace {
template<class Emit>
void map_face(const TrackingSignal* face,const std::vector<Parameter>& rig,
              const CompiledParameters& compiled,Emit emit,std::optional<HeadPose> rest){
    if(!face||face->kind!=TrackingKind::Face||face->data.landmarks.size()<468)return;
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
    auto pose=face_head_pose(face);
    if(pose&&rest){
        pose->yaw=std::remainder(pose->yaw-rest->yaw,360.f);
        pose->pitch=std::remainder(pose->pitch-rest->pitch,360.f);
        pose->roll=std::remainder(pose->roll-rest->roll,360.f);
    }
    using R=ParameterRole;
    for(size_t i=0;i<rig.size();++i){
        const auto& p=rig[i];const auto& b=compiled.bindings[i];
        if(!b.face_valid)continue;
        const auto id=b.role;
        Maybe value;
        auto signed_value=[&](Maybe s)->Maybe{
            if(!s)return {};
            return p.neutral+*s*(*s<0?p.neutral-p.minimum:p.maximum-p.neutral);
        };
        auto positive_value=[&](Maybe s)->Maybe{
            if(!s)return {};
            return p.neutral+*s*(p.maximum-p.neutral);
        };
        if(id==R::EyeL&&left)value=p.neutral-*left*(p.neutral-p.minimum);
        else if(id==R::EyeR&&right)value=p.neutral-*right*(p.neutral-p.minimum);
        else if(b.lip&&jaw)
            value=p.neutral+*jaw*(p.maximum-p.neutral);
        else if(id==R::MouthForm)value=signed_value(mouth);
        else if(id==R::BrowLY)value=signed_value(brow_l);
        else if(id==R::BrowRY)value=signed_value(brow_r);
        else if(id==R::BrowLAngle)value=signed_value(brow_angle_l);
        else if(id==R::BrowRAngle)value=signed_value(brow_angle_r);
        else if(id==R::EyeLSmile)value=positive_value(squint_l);
        else if(id==R::EyeRSmile)value=positive_value(squint_r);
        else if(id==R::Cheek)value=positive_value(cheek);
        else if(id==R::Pucker)value=positive_value(pucker);
        else if(id==R::Funnel)value=positive_value(funnel);
        else if(id==R::GazeX)value=signed_value(gaze_x);
        else if(id==R::GazeY)value=signed_value(gaze_y);
        else if(id==R::HeadX&&pose)value=p.neutral+pose->yaw;
        else if(id==R::HeadY&&pose)value=p.neutral+pose->pitch;
        else if(id==R::HeadZ&&pose)value=p.neutral+pose->roll;
        if(value&&std::isfinite(*value))emit(i,std::clamp(*value,p.minimum,p.maximum));
    }
}
template<class Emit>
void map_audio(float opening,const std::vector<Parameter>& rig,const CompiledParameters& compiled,Emit emit){
    opening=std::isfinite(opening)?std::clamp(opening,0.f,1.f):0.f;
    for(size_t i=0;i<rig.size();++i){
        const auto& p=rig[i];const auto& b=compiled.bindings[i];
        if(b.usable&&b.lip)emit(i,p.neutral+opening*(p.maximum-p.neutral));
    }
}
template<class Emit>
void map_body(const TrackingSignal* body,const std::vector<Parameter>& rig,
              const CompiledParameters& compiled,Emit emit){
    // MediaPipe world pose only: never interpret normalized image depth as meters.
    if(!body||body->kind!=TrackingKind::Body||body->data.world_landmarks.size()!=33)return;
    const auto& points=body->data.world_landmarks;
    auto valid=[&](unsigned i){const auto& p=points[i];return std::isfinite(p.confidence)&&p.confidence>=.5f&&
        std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z);};
    if(!valid(11)||!valid(12)||!valid(23)||!valid(24))return;
    const auto& l=points[11];const auto& r=points[12];
    const auto& lh=points[23];const auto& rh=points[24];
    const float sx=l.x-r.x,sy=l.y-r.y,sz=l.z-r.z;
    const float tx=(l.x+r.x-lh.x-rh.x)*.5f,ty=(l.y+r.y-lh.y-rh.y)*.5f,tz=(l.z+r.z-lh.z-rh.z)*.5f;
    const float span=std::hypot(sx,sz),height=std::hypot(tx,ty);
    if(span<.03f||height<.03f)return;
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
    using R=ParameterRole;
    for(size_t i=0;i<rig.size();++i){
        const auto& p=rig[i];const auto& b=compiled.bindings[i];
        if(!b.usable)continue;
        Maybe v;
        const auto id=b.role;
        if(id==R::BodyX)v=p.neutral+yaw;
        else if(id==R::BodyY)v=p.neutral+pitch;
        else if(id==R::BodyZ)v=p.neutral+roll;
        else if(id==R::BodyLean)v=p.neutral+lean;
        else if(id==R::ArmL){if(auto a=arm(11,13))v=p.neutral+*a*(p.maximum-p.neutral);}
        else if(id==R::ArmR){if(auto a=arm(12,14))v=p.neutral+*a*(p.maximum-p.neutral);}
        if(v&&std::isfinite(*v))emit(i,std::clamp(*v,p.minimum,p.maximum));
    }
}
}
Values face_parameters(const TrackingSignal* face,const std::vector<Parameter>& rig,const std::vector<std::string>& lips){
    return face_parameters(face,rig,lips,std::nullopt);
}
Values face_parameters(const TrackingSignal* face,const std::vector<Parameter>& rig,const std::vector<std::string>& lips,std::optional<HeadPose> rest){
    Values out;auto compiled=compile_parameters(rig,lips);
    map_face(face,rig,compiled,[&](size_t i,float v){out.emplace(rig[i].id,v);},rest);return out;
}
Values body_parameters(const TrackingSignal* body,const std::vector<Parameter>& rig){
    Values out;auto compiled=compile_parameters(rig);
    map_body(body,rig,compiled,[&](size_t i,float v){out.emplace(rig[i].id,v);});return out;
}
Values audio_parameters(float opening,const std::vector<Parameter>& rig,const std::vector<std::string>& lips){
    Values out;auto compiled=compile_parameters(rig,lips);
    map_audio(opening,rig,compiled,[&](size_t i,float v){out.emplace(rig[i].id,v);});return out;
}
void face_parameters_into(const TrackingSignal* face,const std::vector<Parameter>& rig,const CompiledParameters& compiled,IndexedValues& out){
    face_parameters_into(face,rig,compiled,out,std::nullopt);
}
void face_parameters_into(const TrackingSignal* face,const std::vector<Parameter>& rig,const CompiledParameters& compiled,IndexedValues& out,std::optional<HeadPose> rest){
    map_face(face,rig,compiled,[&](size_t i,float v){out[i]=v;},rest);
}
void body_parameters_into(const TrackingSignal* body,const std::vector<Parameter>& rig,const CompiledParameters& compiled,IndexedValues& out){
    map_body(body,rig,compiled,[&](size_t i,float v){out[i]=v;});
}
void audio_parameters_into(float opening,const std::vector<Parameter>& rig,const CompiledParameters& compiled,IndexedValues& out,bool max_blend){
    map_audio(opening,rig,compiled,[&](size_t i,float v){out[i]=max_blend&&out[i]?std::max(*out[i],v):v;});
}
}
