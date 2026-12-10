#include "live2d/model_package.hpp"
#include "live2d/face_parameters.hpp"
#include "live2d/frame_inputs.hpp"
#include "live2d/audio_articulation.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <unistd.h>
using namespace sight::live2d;
namespace fs=std::filesystem;
int main(int argc,char** argv){
    if(argc==2){
        Package pkg;std::string error;
        if(!inspect_package(argv[1],pkg,error)){std::cerr<<error<<'\n';return 1;}
        std::cout<<"LIVE2D_PACKAGE_INTAKE textures="<<pkg.textures.size()
                 <<" motions="<<pkg.motions.size()<<" expressions="<<pkg.expressions.size()
                 <<" lip_ids="<<pkg.lip_ids.size()<<" blink_ids="<<pkg.blink_ids.size()<<'\n';
        return 0;
    }
    char temp[]="/tmp/sight-live2d-intake-XXXXXX";
    assert(mkdtemp(temp));fs::path root(temp);
    struct Cleanup{fs::path p;~Cleanup(){fs::remove_all(p);}} cleanup{root};
    fs::create_directories(root/"avatar/textures");
    auto file=root/"avatar"/"test.model3.json";
    std::ofstream(root/"avatar/model.moc3",std::ios::binary)<<"MOC3fixture";
    std::ofstream(root/"avatar/textures/atlas.png",std::ios::binary)<<"texture fixture";
    std::ofstream(root/"avatar/idle.motion3.json")<<"{}";
    std::ofstream(root/"avatar/happy.exp3.json")<<"{}";
    std::ofstream(root/"outside.png")<<"not inside model directory";
    auto write=[&](std::string_view s){std::ofstream(file)<<s;};
    write(R"({"Version":3,"FileReferences":{"Moc":"model.moc3","Textures":["textures/atlas.png"],"Motions":{"Idle":[{"File":"idle.motion3.json","FadeInTime":0.5}]},"Expressions":[{"Name":"Happy","File":"happy.exp3.json"}]},"Groups":[{"Target":"Parameter","Name":"LipSync","Ids":["ParamA"]},{"Target":"Parameter","Name":"EyeBlink","Ids":["ParamEyeLOpen","ParamEyeROpen"]}]})");
    Package pkg;std::string error;
    assert(inspect_package(file,pkg,error));
    assert(pkg.textures.size()==1&&pkg.motions.size()==1&&pkg.expressions.size()==1&&pkg.lip_ids==std::vector<std::string>{"ParamA"});
    assert(pkg.motions[0].group=="Idle"&&pkg.motions[0].fade_in==.5f);
    assert(pkg.blink_ids.size()==2&&pkg.moc==fs::canonical(root/"avatar/model.moc3"));
    write(R"({"Version":3,"FileReferences":{"Moc":"model.moc3","Textures":["../outside.png"]}})");
    assert(!inspect_package(file,pkg,error)&&pkg.moc.empty()&&!error.empty());
    fs::create_symlink(root/"outside.png",root/"avatar/escape.png");
    write(R"({"Version":3,"FileReferences":{"Moc":"model.moc3","Textures":["escape.png"]}})");
    assert(!inspect_package(file,pkg,error));
    write(R"({"Version":3,"FileReferences":{"Moc":"model.moc3","Textures":["missing.png"]}})");
    assert(!inspect_package(file,pkg,error));
    write(R"({"Version":2,"FileReferences":{"Moc":"model.moc3","Textures":["textures/atlas.png"]}})");
    assert(!inspect_package(file,pkg,error));
    write(R"({"Version":3,"FileReferences":{"Moc":"model.moc3","Textures":["textures/atlas.png"]}})");
    std::ofstream(root/"avatar/model.moc3",std::ios::binary|std::ios::trunc)<<"not moc";
    assert(!inspect_package(file,pkg,error));
    sight::TrackingSignal face;face.kind=sight::TrackingKind::Face;
    face.data.landmarks.resize(478);
    face.data.blendshape_names={"eyeBlinkRight","jawOpen","mouthSmileLeft","eyeBlinkLeft","mouthSmileRight","eyeLookOutLeft","eyeLookInRight"};
    face.data.blendshapes={.25f,.8f,.6f,.75f,.4f,.4f,.4f};
    const std::vector<Parameter> rig={{"ParamEyeLOpen",0,1,1},{"ParamEyeROpen",0,1,1},
        {"ParamA",0,0,2},{"ParamMouthForm",-1,0,1},{"ParamEyeBallX",-1,0,1},
        {"ParamAngleX",-30,0,30},{"ParamAngleY",-20,0,20},{"ParamAngleZ",-10,0,10},
        {"Unrelated",0,0,1}};
    auto values=face_parameters(&face,rig,{"ParamA","Nonexistent"});
    auto close=[](float a,float b){return std::abs(a-b)<.001f;};
    assert(close(values.at("ParamEyeLOpen"),.25)&&close(values.at("ParamEyeROpen"),.75));
    assert(close(values.at("ParamA"),1.6)&&close(values.at("ParamMouthForm"),.5));
    assert(close(values.at("ParamEyeBallX"),.4));
    assert(!values.contains("Nonexistent")&&!values.contains("Unrelated")&&!values.contains("ParamAngleX"));
    const std::vector<Parameter> old_rig={{"PARAM_EYE_L_OPEN",0,1,1},
        {"PARAM_EYE_R_OPEN",0,1,1},{"PARAM_MOUTH_OPEN_Y",0,0,1},{"PARAM_MOUTH_FORM",-1,0,1}};
    auto legacy=face_parameters(&face,old_rig);
    assert(close(legacy.at("PARAM_EYE_L_OPEN"),.25f)&&close(legacy.at("PARAM_EYE_R_OPEN"),.75f));
    assert(close(legacy.at("PARAM_MOUTH_OPEN_Y"),.8f)&&close(legacy.at("PARAM_MOUTH_FORM"),.5f));
    auto expressive=face;
    expressive.data.blendshape_names={"browInnerUp","browOuterUpLeft","browOuterUpRight",
        "browDownLeft","browDownRight","eyeSquintLeft","eyeSquintRight","cheekPuff","mouthPucker","mouthFunnel"};
    expressive.data.blendshapes={.6f,.8f,.2f,.1f,.8f,.7f,.3f,.4f,.9f,.5f};
    const std::vector<Parameter> expressive_rig={
        {"ParamBrowLY",-1,0,1},{"PARAM_BROW_R_Y",-2,0,1},
        {"ParamBrowLAngle",-1,0,1},{"ParamBrowRAngle",-1,0,1},
        {"ParamEyeLSmile",0,0,1},{"PARAM_EYE_R_SMILE",0,0,1},
        {"ParamCheek",0,0,1},{"ParamMouthPucker",0,0,1},{"ParamMouthFunnel",0,0,1},
        {"Unrelated",0,0,1}};
    auto ev=face_parameters(&expressive,expressive_rig);
    assert(ev.contains("ParamBrowLY")&&ev.contains("PARAM_BROW_R_Y"));
    assert(close(ev.at("ParamBrowLY"),.6f)&&close(ev.at("PARAM_BROW_R_Y"),-.8f));
    assert(close(ev.at("ParamBrowLAngle"),-.2f)&&close(ev.at("ParamBrowRAngle"),.4f));
    assert(close(ev.at("ParamEyeLSmile"),.7f)&&close(ev.at("PARAM_EYE_R_SMILE"),.3f));
    assert(close(ev.at("ParamCheek"),.4f)&&close(ev.at("ParamMouthPucker"),.9f)&&close(ev.at("ParamMouthFunnel"),.5f));
    assert(!ev.contains("Unrelated"));
    expressive.data.blendshapes[5]=NAN;
    ev=face_parameters(&expressive,expressive_rig);
    assert(!ev.contains("ParamEyeLSmile")&&ev.contains("PARAM_EYE_R_SMILE"));
    face.data.has_head_transform=true;
    face.data.head_transform={.8660254f,0,.5f,0, 0,1,0,0, -.5f,0,.8660254f,0, 0,0,0,1};
    values=face_parameters(&face,rig,{"ParamA"});
    assert(close(values.at("ParamAngleX"),-30)&&close(values.at("ParamAngleY"),0));
    face.data.blendshapes[1]=NAN;face.data.head_transform[0]=NAN;
    values=face_parameters(&face,rig,{"ParamA"});
    assert(!values.contains("ParamA")&&!values.contains("ParamAngleX"));
    face.data.landmarks.clear();assert(face_parameters(&face,rig,{"ParamA"}).empty());
    assert(face_parameters(nullptr,rig).empty());
    sight::TrackingSignal body;body.kind=sight::TrackingKind::Body;
    body.data.world_landmarks.resize(33,{0,0,0,0});
    auto& world=body.data.world_landmarks;
    world[11]={.2f,-.5f,.1f,1};world[12]={-.2f,-.4f,-.1f,1};
    world[23]={.1f,0,0,1};world[24]={-.1f,0,0,1};
    world[13]={.4f,-.4f,.1f,1};world[14]={-.4f,-.3f,-.1f,1};
    const std::vector<Parameter> body_rig={{"ParamBodyAngleX",-30,0,30},{"ParamBodyAngleY",-30,0,30},
        {"ParamBodyAngleZ",-30,0,30},{"ParamBodyLean",-10,0,10},{"ParamArmLSwing",-1,0,1},
        {"ParamArmRSwing",-1,0,1},{"ParamAngleX",-30,0,30}};
    const auto bv=body_parameters(&body,body_rig);
    assert(std::abs(bv.at("ParamBodyAngleX"))>10&&std::abs(bv.at("ParamBodyAngleZ"))>5);
    assert(bv.at("ParamArmLSwing")>.5f&&bv.at("ParamArmRSwing")>.5f);
    assert(!bv.contains("ParamAngleX"));
    world[11].confidence=.1f;
    assert(body_parameters(&body,body_rig).empty());
    assert(body_parameters(nullptr,body_rig).empty());
    auto lip=audio_parameters(.5f,rig,{"ParamA"});
    assert(close(lip.at("ParamA"),1.f)&&lip.size()==1);
    assert(close(audio_parameters(NAN,rig,{"ParamA"}).at("ParamA"),0));
    std::array<float,3840> pcm{};
    auto synth=[&](float f1,float f2){for(size_t i=0;i<pcm.size();++i)
        pcm[i]=.12f*std::sin(6.2831853f*f1*i/48000)+.12f*std::sin(6.2831853f*f2*i/48000);};
    assert(analyze_articulation(pcm,48000).shape==Vowel::None);
    synth(800,1800);auto aa=analyze_articulation(pcm,48000);assert(aa.shape==Vowel::A&&aa.weight>0);
    synth(400,2600);assert(analyze_articulation(pcm,48000).shape==Vowel::E);
    synth(400,1200);assert(analyze_articulation(pcm,48000).shape==Vowel::U);
    pcm[0]=NAN;assert(analyze_articulation(pcm,48000).shape==Vowel::None);
    const std::vector<Parameter> vowels={{"ParamA",0,0,1},{"ParamE",0,0,1},{"ParamMouthOpenY",0,0,1}};
    auto av=articulation_parameters(aa,vowels,{});
    assert(av.at("ParamA")>0&&av.at("ParamE")==0&&!av.contains("ParamMouthOpenY"));
    av=articulation_parameters(aa,vowels,{"ParamA"});assert(!av.contains("ParamA"));
    // The same mixer is used by native Cubism and portable avatars.
    face.data.landmarks.resize(478);
    face.data.blendshape_names={"jawOpen","eyeBlinkLeft"};
    face.data.blendshapes={.8f,.5f};
    world[11].confidence=1;
    const std::vector<Parameter> mixed_rig={
        {"ParamMouthOpenY",0,0,1},{"ParamEyeLOpen",0,1,1},
        {"ParamBodyAngleX",-30,0,30},{"ParamA",0,0,1},{"ParamE",0,0,1}};
    FrameInputs inputs{&face,&body,.2f,Articulation{Vowel::A,.7f},LipSyncSource::FaceOnly};
    auto mixed=frame_parameters(inputs,mixed_rig,{});
    assert(close(mixed.at("ParamMouthOpenY"),.8f)&&close(mixed.at("ParamEyeLOpen"),.5f));
    assert(mixed.at("ParamBodyAngleX")>10&&!mixed.contains("ParamA"));
    inputs.lip_sync=LipSyncSource::AudioOnly;
    mixed=frame_parameters(inputs,mixed_rig,{});
    assert(close(mixed.at("ParamMouthOpenY"),.2f)&&close(mixed.at("ParamA"),.7f)&&close(mixed.at("ParamE"),0.f));
    assert(close(mixed.at("ParamEyeLOpen"),.5f)&&mixed.at("ParamBodyAngleX")>10);
    inputs.lip_sync=LipSyncSource::MaxBlend;
    mixed=frame_parameters(inputs,mixed_rig,{});
    assert(close(mixed.at("ParamMouthOpenY"),.8f));
    inputs.audio_opening=.95f;
    assert(close(frame_parameters(inputs,mixed_rig,{}).at("ParamMouthOpenY"),.95f));
    inputs.audio_opening.reset();inputs.articulation.reset();
    assert(close(frame_parameters(inputs,mixed_rig,{}).at("ParamMouthOpenY"),.8f));
    std::cout<<"LIVE2D_INTAKE_TEST manifest=1 sandbox=1 missing=1 version=1 moc_header=1 named_tracking=1 bounds=1 missing_values=1\n";
}
