#include "core/tracking_signal_bus.hpp"
#include "live2d/audio_tap.hpp"
#include <obs-module.h>
#include <graphics/graphics.h>
#include <chrono>
#include <thread>
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <fstream>
#include <cstdlib>
#include <algorithm>
#include <filesystem>
#include <unistd.h>
#include <ctime>
#include <util/platform.h>
using Frame=std::vector<uint8_t>;
constexpr unsigned W=512,H=768;
static Frame draw(obs_source_t* source){
    Frame out;
    obs_enter_graphics();
    auto* rt=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(rt&&gs_texrender_begin(rt,W,H)){
        vec4 clear{};gs_clear(GS_CLEAR_COLOR,&clear,0,0);
        gs_projection_push();gs_matrix_push();gs_matrix_identity();gs_ortho(0,float(W),0,float(H),-100,100);
        gs_blend_state_push();gs_enable_blending(true);
        gs_blend_function(GS_BLEND_ONE,GS_BLEND_INVSRCALPHA);
        obs_source_video_render(source);
        gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(rt);
        auto* stage=gs_stagesurface_create(W,H,GS_RGBA);
        if(stage){
            gs_stage_texture(stage,gs_texrender_get_texture(rt));
            uint8_t* p=nullptr;uint32_t stride=0;
            if(gs_stagesurface_map(stage,&p,&stride)){
                if(stride>=W*4){out.resize(W*H*4);for(unsigned y=0;y<H;++y)memcpy(out.data()+y*W*4,p+y*stride,W*4);}
                gs_stagesurface_unmap(stage);
            }gs_stagesurface_destroy(stage);
        }
    }
    if(rt)gs_texrender_destroy(rt);
    obs_leave_graphics();return out;
}
static size_t visible(const Frame& f){size_t n=0;for(size_t i=3;i<f.size();i+=4)n+=f[i]>80;return n;}
static size_t changed(const Frame& a,const Frame& b){if(a.size()!=b.size()||a.empty())return 0;size_t n=0;for(size_t i=0;i<a.size();i+=4){bool diff=false;for(size_t c=0;c<4;++c)diff|=std::abs(int(a[i+c])-int(b[i+c]))>12;n+=diff;}return n;}
static bool transparent(const Frame& f){return f.size()==W*H*4&&f[3]==0&&f[W*4-1]==0&&f[f.size()-1]==0;}
static bool solid_color(const Frame& f){size_t n=0;for(size_t i=0;i<f.size();i+=4)n+=f[i+3]>200&&(std::abs(int(f[i])-int(f[i+2]))>15);return n>500;}
int main(int argc,char** argv){
    if(argc!=4||!obs_startup("en-US",nullptr,nullptr))return 2;
    obs_audio_info audio_info{};audio_info.samples_per_sec=48000;audio_info.speakers=SPEAKERS_STEREO;
    if(!obs_reset_audio(&audio_info)){obs_shutdown();return 5;}
    obs_source_info tone_info{};
    tone_info.id="sight_p2l_test_audio";tone_info.type=OBS_SOURCE_TYPE_INPUT; tone_info.output_flags=OBS_SOURCE_AUDIO;
    tone_info.get_name=[](void*)->const char*{return "P2L smoke audio";};
    tone_info.create=[](obs_data_t*,obs_source_t* source)->void*{return source;};
    tone_info.destroy=[](void*){};
    obs_register_source(&tone_info);
    auto* tone=obs_source_create(tone_info.id,"P2L audio fixture",nullptr,nullptr);
    obs_video_info v{};v.graphics_module="libobs-opengl";v.fps_num=30;v.fps_den=1;
    v.base_width=W;v.base_height=H;v.output_width=W;v.output_height=H;v.output_format=VIDEO_FORMAT_RGBA;v.scale_type=OBS_SCALE_DISABLE;
    if(obs_reset_video(&v)!=OBS_VIDEO_SUCCESS){obs_shutdown();return 3;}
    obs_module_t* mod=nullptr;
    if(obs_open_module(&mod,argv[1],argv[3])!=MODULE_SUCCESS||!obs_init_module(mod)){obs_shutdown();return 4;}
    auto make=[&](const char* name,const char* channel,const char* path){
        auto* c=obs_data_create();obs_data_set_string(c,"model_path",path);obs_data_set_string(c,"face_channel",channel);
        obs_data_set_int(c,"width",W);obs_data_set_int(c,"height",H);obs_data_set_bool(c,"idle",false);
        auto* s=obs_source_create("lll.sight.native_p2lrt_source",name,c,nullptr);obs_data_release(c);return s;
    };
    auto* a=make("native PSD2Live A","live2d-a",argv[2]);
    auto* b=make("native PSD2Live B","live2d-b",argv[2]);
    bool registered=a&&b&&obs_source_get_width(a)==W&&obs_source_get_height(a)==H;
    Frame neutral,other,pose,missing;
    auto wait=[&](obs_source_t* s,Frame& frame,auto predicate){for(int i=0;i<100;++i){frame=draw(s);if(predicate(frame))return true;std::this_thread::sleep_for(std::chrono::milliseconds(45));}return false;};
    if(const char* expected=std::getenv("SIGHT_P2L_BLEND_FIXTURE")){
        auto status=[&](){
            auto* props=obs_source_properties(a);
            auto* info=props?obs_properties_get(props,"status"):nullptr;
            std::string result=info?obs_property_description(info):"";
            if(props)obs_properties_destroy(props);
            return result;
        };
        const bool software=registered&&wait(a,neutral,[&](const Frame& f){
            return visible(f)>3000&&status().find("Ready: software,")!=std::string::npos;
        });
        auto* c=obs_data_create();obs_data_set_bool(c,"gpu_meshes",true);
        obs_source_update(a,c);obs_data_release(c);
        const std::string want=std::string(expected)=="gpu"?"Ready: GPU mesh":"Ready: software fallback";
        const bool routed=software&&wait(a,pose,[&](const Frame& f){
            return visible(f)>3000&&status().find(want)!=std::string::npos;
        });
        int max_error=0,max_alpha=0;
        double mean_error=999;
        if(routed&&neutral.size()==pose.size()){
            double total=0;
            for(size_t i=0;i<neutral.size();++i)total+=std::abs(int(neutral[i])-int(pose[i]));
            mean_error=total/neutral.size();
            // Interior pixels: base only, blend, blended foreground, overlay
            // outside the base, and entirely transparent background.
            for(auto [x,y]:std::vector<std::pair<unsigned,unsigned>>{{80,80},{180,180},{300,400},{424,200},{16,16}}){
                const size_t pos=(size_t(y)*W+x)*4;
                for(unsigned k=0;k<4;++k)max_error=std::max(max_error,std::abs(int(neutral[pos+k])-int(pose[pos+k])));
                max_alpha=std::max(max_alpha,std::abs(int(neutral[pos+3])-int(pose[pos+3])));
                std::cout<<"BLEND_PIXEL "<<x<<","<<y<<" cpu=";
                for(unsigned k=0;k<4;++k)std::cout<<int(neutral[pos+k])<<",";
                std::cout<<" gpu=";
                for(unsigned k=0;k<4;++k)std::cout<<int(pose[pos+k])<<",";
                std::cout<<std::endl;
            }
        }
        std::cout<<"P2L_BLEND_FIXTURE software="<<software<<" routed="<<routed
                 <<" max_error="<<max_error<<" alpha_error="<<max_alpha<<" mean_error="<<mean_error<<" status="<<status()<<std::endl;
        if(a)obs_source_release(a);if(b)obs_source_release(b);if(tone)obs_source_release(tone);obs_shutdown();
        return !(software&&routed&&max_error<=3&&max_alpha<=2&&mean_error<1.0);
    }
    bool loaded=registered&&wait(a,neutral,[&](const Frame& f){return transparent(f)&&solid_color(f)&&visible(f)>3000&&visible(f)<W*H*9/10;});
    bool second=loaded&&wait(b,other,[&](const Frame& f){return transparent(f)&&visible(f)>3000;});
    sight::TrackingData face;face.landmarks.resize(478);
    face.blendshape_names={"jawOpen","eyeBlinkLeft","eyeBlinkRight","mouthSmileLeft","mouthSmileRight"};
    face.blendshapes={.95f,.95f,.8f,.8f,.8f};face.has_head_transform=true;
    face.head_transform={.8660254f,0,.5f,0,0,1,0,0,-.5f,0,.8660254f,0,0,0,0,1};
    auto owner=sight::TrackingSignalBus::new_publisher_id();
    if(std::getenv("SIGHT_TEST_HEAD_REST")){
        auto click=[&](obs_source_t* source,const char* button){
            auto* props=obs_source_properties(source);
            auto* property=obs_properties_get(props,button);
            const bool ok=property&&obs_property_button_clicked(property,source);
            auto* info=obs_properties_get(props,"head_rest_status");
            std::string message=ok&&info?obs_property_description(info):"";
            obs_properties_destroy(props);
            return message;
        };
        auto move=face;move.blendshape_names.clear();move.blendshapes.clear();
        auto publish=[&](const auto& sample){
            sight::TrackingSignalBus::publish("live2d-a",owner,sight::TrackingKind::Face,sample,W,H);
        };
        auto render_match=[&](obs_source_t* source,Frame& frame,auto predicate,const auto& sample){
            return wait(source,frame,[&](const Frame& f){
                publish(sample);
                return visible(f)>3000&&predicate(f);
            });
        };
        auto matches=[&](const Frame& f){return changed(f,neutral)<20;};
        auto different=[&](const Frame& f){return changed(f,neutral)>500;};
        const bool missing_pose=click(a,"capture_head_rest").find("No fresh")!=std::string::npos;
        const bool uncalibrated=render_match(a,pose,different,move);
        publish(move);
        const bool captured=click(a,"capture_head_rest").find("captured")!=std::string::npos;
        const bool centered=render_match(a,pose,matches,move);
        const bool facial=render_match(a,pose,different,face);
        auto* settings=obs_source_get_settings(a);
        auto* snapshot=obs_data_create_from_json(obs_data_get_json(settings));
        obs_data_release(settings);
        auto* reopened=obs_source_create("lll.sight.native_p2lrt_source","PSD2Live rest reopen",snapshot,nullptr);
        obs_data_release(snapshot);
        const bool saved=reopened&&render_match(reopened,pose,matches,move);
        if(reopened)obs_source_release(reopened);
        char temporary[]="/tmp/sight-head-rest.XXXXXX";
        const auto* test_dir=mkdtemp(temporary);
        const auto copy=test_dir?std::filesystem::path(test_dir)/"another-rig.p2lrt":std::filesystem::path{};
        std::error_code file_error;
        if(test_dir)std::filesystem::copy_file(argv[2],copy,file_error);
        auto rig=[&](const char* path){
            auto* patch=obs_data_create();obs_data_set_string(patch,"model_path",path);
            obs_source_update(a,patch);obs_data_release(patch);
        };
        bool other_asset=false,return_to_asset=false,revision=false;
        if(test_dir&&!file_error){
            rig(copy.c_str());other_asset=render_match(a,pose,different,move);
            publish(move);click(a,"capture_head_rest");
            // Force a reload of the same path after touching only the disposable copy.
            rig(argv[2]);return_to_asset=render_match(a,pose,matches,move);
            std::filesystem::last_write_time(copy,std::filesystem::last_write_time(copy)+std::chrono::seconds(2));
            rig(copy.c_str());revision=render_match(a,pose,different,move);
            rig(argv[2]);render_match(a,pose,matches,move);
        }
        const bool reset=click(a,"reset_head_rest").find("reset")!=std::string::npos&&render_match(a,pose,different,move);
        const bool independent=changed(draw(b),other)==0&&visible(other)>3000;
        std::cout<<"head rest: missing="<<missing_pose<<" original="<<uncalibrated<<" captured="<<captured
                 <<" center="<<centered<<" expressions="<<facial<<" serialized="<<saved
                 <<" other_asset="<<other_asset<<" return_to_asset="<<return_to_asset<<" new_revision="<<revision
                 <<" reset="<<reset<<" other_source="<<independent<<std::endl;
        sight::TrackingSignalBus::withdraw("live2d-a",owner);
        obs_source_release(a);obs_source_release(b);obs_source_release(tone);obs_shutdown();
        if(test_dir){std::filesystem::remove(copy,file_error);rmdir(test_dir);}
        return !(second&&missing_pose&&uncalibrated&&captured&&centered&&facial&&saved&&
                 other_asset&&return_to_asset&&revision&&reset&&independent);
    }
    bool tracking=false,independent=false,loss=false,invalid=false,malformed=false,reload=false,resize=false;
    size_t delta=0;
    if(second){
        if(auto* path=std::getenv("SIGHT_P2L_RGBA")){
            std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(neutral.data()),neutral.size());
        }
        sight::TrackingSignalBus::publish("live2d-a",owner,sight::TrackingKind::Face,face,W,H);
        tracking=wait(a,pose,[&](const Frame& f){delta=changed(neutral,f);return delta>500&&visible(f)>3000;});
        independent=changed(draw(b),other)==0;
        sight::TrackingSignalBus::withdraw("live2d-a",owner);
        loss=wait(a,missing,[&](const Frame& f){return changed(neutral,f)<20;});
        auto* c=obs_data_create();obs_data_set_int(c,"width",256);obs_data_set_int(c,"height",384);
        obs_source_update(a,c);obs_data_release(c);
        resize=wait(a,missing,[&](const Frame& f){
            return obs_source_get_width(a)==256&&obs_source_get_height(a)==384&&visible(f)>500&&visible(f)<visible(neutral)/2;
        });
        c=obs_data_create();obs_data_set_int(c,"width",W);obs_data_set_int(c,"height",H);
        obs_data_set_string(c,"model_path","/no-such/sight.p2lrt");obs_source_update(a,c);obs_data_release(c);
        auto rejected=[&](const Frame& f,const char* reason){
            auto* props=obs_source_properties(a);auto* info=props?obs_properties_get(props,"status"):nullptr;
            const std::string status=info?obs_property_description(info):"";
            if(props)obs_properties_destroy(props);
            return f.size()==W*H*4&&visible(f)==0&&status.find(reason)!=std::string::npos;
        };
        invalid=wait(a,missing,[&](const Frame& f){return rejected(f,"Missing");});
        const auto corrupt=std::filesystem::temp_directory_path()/("sight-p2l-invalid-"+std::to_string(getpid())+".p2lrt");
        {std::ofstream file(corrupt,std::ios::binary);file<<"not a portable model";}
        c=obs_data_create();obs_data_set_string(c,"model_path",corrupt.c_str());obs_source_update(a,c);obs_data_release(c);
        malformed=wait(a,missing,[&](const Frame& f){return rejected(f,"rejected");});
        std::filesystem::remove(corrupt);
        c=obs_data_create();obs_data_set_string(c,"model_path",argv[2]);obs_source_update(a,c);obs_data_release(c);
        reload=wait(a,missing,[&](const Frame& f){return transparent(f)&&visible(f)>3000;});
    }
    bool body_motion=false,body_loss=false,body_independent=false;
    size_t body_delta=0;
    if(reload){
        auto* c=obs_data_create();obs_data_set_string(c,"body_channel","live2d-body-test");
        obs_source_update(a,c);obs_data_release(c);
        sight::TrackingData body;
        body.world_landmarks.resize(33,{0,0,0,0});
        body.world_landmarks[11]={.25f,-.5f,.18f,1};
        body.world_landmarks[12]={-.15f,-.36f,-.12f,1};
        body.world_landmarks[23]={.08f,0,0,1};
        body.world_landmarks[24]={-.18f,0,0,1};
        body.world_landmarks[13]={.5f,-.35f,.18f,1};
        body.world_landmarks[14]={-.45f,-.25f,-.12f,1};
        sight::TrackingSignalBus::publish("live2d-body-test",owner,sight::TrackingKind::Body,body,W,H);
        body_motion=wait(a,pose,[&](const Frame& f){body_delta=changed(neutral,f);return visible(f)>3000&&body_delta>100;});
        body_independent=changed(draw(b),other)==0;
        sight::TrackingSignalBus::withdraw("live2d-body-test",owner);
        body_loss=wait(a,missing,[&](const Frame& f){return changed(neutral,f)<20;});
        std::cout<<"SIGHT_P2L_BODY moved="<<body_motion<<" pixels="<<body_delta<<" independent="<<body_independent<<" loss="<<body_loss<<std::endl;
    }
    bool resumed=false;
    if(reload){
        std::this_thread::sleep_for(std::chrono::milliseconds(650));
        sight::TrackingSignalBus::publish("live2d-a",owner,sight::TrackingKind::Face,face,W,H);
        resumed=wait(a,missing,[&](const Frame& f){return transparent(f)&&visible(f)>3000&&changed(neutral,f)>500;});
        sight::TrackingSignalBus::withdraw("live2d-a",owner);
    }
    bool audio_motion=false,audio_independent=false,audio_silence=false,audio_muted=false,audio_removed=false,audio_unmuted=false,audio_zero=false;
    size_t audio_delta=0;
    bool articulation_ok=!std::getenv("SIGHT_P2L_ARTICULATION");
    if(resumed&&tone){
        auto* c=obs_data_create();obs_data_set_string(c,"audio_source_uuid",obs_source_get_uuid(tone));
        obs_data_set_double(c,"lip_gain",4);obs_source_update(a,c);obs_data_release(c);
        loss=loss&&wait(a,missing,[&](const Frame& f){return changed(neutral,f)<20;});
        auto pump=[&](float amplitude){
            float samples[480];for(unsigned i=0;i<480;++i)samples[i]=amplitude*std::sin(float(i)*.13f);
            obs_source_audio packet{};packet.data[0]=reinterpret_cast<const uint8_t*>(samples);
            packet.data[1]=packet.data[0];packet.frames=480;packet.speakers=SPEAKERS_STEREO;
            packet.format=AUDIO_FORMAT_FLOAT_PLANAR;packet.samples_per_sec=48000;packet.timestamp=os_gettime_ns();
            obs_source_output_audio(tone,&packet);
        };
        for(int i=0;i<120;++i){
            pump(.6f);pose=draw(a);audio_delta=changed(neutral,pose);
            if(audio_delta>40&&visible(pose)>3000){audio_motion=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if(std::getenv("SIGHT_P2L_ARTICULATION")){
            // The TML fixture has visibly bound A/E vowel parameters; Forma
            // currently has unbound IDs and is not a vowel-shape fixture.
            auto resonant=[&](float f1,float f2){
                float samples[480];for(unsigned i=0;i<480;++i)
                    samples[i]=.12f*std::sin(6.2831853f*f1*i/48000)+.12f*std::sin(6.2831853f*f2*i/48000);
                obs_source_audio packet{};packet.data[0]=reinterpret_cast<const uint8_t*>(samples);
                packet.data[1]=packet.data[0];packet.frames=480;packet.speakers=SPEAKERS_STEREO;
                packet.format=AUDIO_FORMAT_FLOAT_PLANAR;packet.samples_per_sec=48000;packet.timestamp=os_gettime_ns();
                obs_source_output_audio(tone,&packet);
            };
            // Observe a second, independent tap on the real libobs audio
            // source, in addition to the avatar's rendered-pixel acceptance.
            sight::live2d::AudioTap probe;
            using sight::live2d::Vowel;
            using sight::live2d::vowel_weight;
            probe.sync(obs_source_get_uuid(tone),true);
            sight::live2d::Articulation sample;
            bool overlap=false;
            auto settle=[&](float f1,float f2){
                Frame f;
                for(int i=0;i<65;++i){
                    resonant(f1,f2);f=draw(a);sample=probe.articulation();
                    if(f2==2600&&vowel_weight(sample,Vowel::A)>.02f&&vowel_weight(sample,Vowel::E)>.02f)
                        overlap=true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                return f;
            };
            auto baseline=settle(800,1800);
            auto* settings=obs_data_create();obs_data_set_bool(settings,"audio_articulation",true);
            obs_source_update(a,settings);obs_data_release(settings);
            auto vowel_a=settle(800,1800);
            const bool a_settled=vowel_weight(sample,Vowel::A)>.1f&&vowel_weight(sample,Vowel::E)<.01f;
            auto vowel_e=settle(400,2600);
            const bool e_settled=vowel_weight(sample,Vowel::E)>.1f&&vowel_weight(sample,Vowel::A)<.01f;
            auto difference=changed(vowel_a,vowel_e),added=changed(baseline,vowel_a);
            const bool shape_clear=wait(a,missing,[&](const Frame& f){return changed(neutral,f)<20;});
            // Without packets the tap must eventually return exactly to neutral.
            auto zero=[](const auto& value){
                for(unsigned i=1;i<=5;++i)if(vowel_weight(value,static_cast<Vowel>(i))!=0)return false;
                return true;
            };
            bool tap_clear=false;
            for(int i=0;i<70;++i){
                if(zero(probe.articulation())){tap_clear=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            settle(800,1800);
            const bool active_before_mute=vowel_weight(sample,Vowel::A)>.1f;
            obs_source_set_muted(tone,true);
            const bool tap_muted=active_before_mute&&zero(probe.articulation());
            obs_source_set_muted(tone,false);
            const bool no_stale_unmute=zero(probe.articulation());
            probe.sync(obs_source_get_uuid(tone),false);
            const bool disabled=zero(probe.articulation());
            articulation_ok=added>10&&difference>10&&shape_clear&&overlap&&a_settled&&e_settled&&tap_clear&&tap_muted&&no_stale_unmute&&disabled;
            std::cout<<"SIGHT_P2L_ARTICULATION changed="<<difference<<" versus_rms="<<added<<" clear="<<shape_clear
                <<" crossfade="<<overlap<<" settled_a="<<a_settled<<" settled_e="<<e_settled
                <<" tap_clear="<<tap_clear<<" tap_muted="<<tap_muted<<" no_stale_unmute="<<no_stale_unmute
                <<" disabled="<<disabled<<std::endl;
            settings=obs_data_create();obs_data_set_bool(settings,"audio_articulation",false);
            obs_source_update(a,settings);obs_data_release(settings);
        }
        audio_independent=changed(draw(b),other)==0;
        audio_silence=wait(a,missing,[&](const Frame& f){return changed(neutral,f)<20;});
        obs_source_set_muted(tone,true);
        for(int i=0;i<20;++i){pump(.6f);pose=draw(a);std::this_thread::sleep_for(std::chrono::milliseconds(20));}
        audio_muted=changed(neutral,pose)<20;
        obs_source_set_muted(tone,false);
        for(int i=0;i<100;++i){
            pump(.6f);pose=draw(a);
            if(changed(neutral,pose)>40&&visible(pose)>3000){audio_unmuted=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        for(int i=0;i<30;++i){pump(0);pose=draw(a);std::this_thread::sleep_for(std::chrono::milliseconds(20));}
        audio_zero=changed(neutral,pose)<20;
        // Remove during actual audio motion, not while the avatar is already neutral.
        bool active_before_remove=false;
        for(int i=0;i<100;++i){
            pump(.6f);pose=draw(a);
            if(changed(neutral,pose)>40&&visible(pose)>3000){active_before_remove=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        obs_source_remove(tone);
        audio_removed=active_before_remove&&wait(a,missing,[&](const Frame& f){return changed(neutral,f)<20;});
    }
    bool gpu=false,gpu_track=false,gpu_back=false,gpu_pose_equal=false;
    double mae=999,alpha_mae=999,pose_mae=999;
    auto error_between=[](const Frame& x,const Frame& y){
        if(x.size()!=y.size()||x.empty())return std::pair{999.,999.};
        double sum=0,alpha=0;size_t relevant=0;
        for(size_t i=0;i<x.size();i+=4){
            if(x[i+3]||y[i+3]){
                ++relevant;for(int j=0;j<4;++j)sum+=std::abs(int(x[i+j])-int(y[i+j]));
                alpha+=std::abs(int(x[i+3])-int(y[i+3]));
            }
        }
        return relevant?std::pair{sum/(relevant*4),alpha/relevant}:std::pair{999.,999.};
    };
    if(reload&&audio_removed){
        auto* c=obs_data_create();obs_data_set_string(c,"audio_source_uuid","");
        obs_data_set_bool(c,"gpu_meshes",true);obs_source_update(a,c);obs_data_release(c);
        auto gpu_ready=[&](const Frame& f){
            auto* props=obs_source_properties(a);auto* info=props?obs_properties_get(props,"status"):nullptr;
            std::string status=info?obs_property_description(info):"";
            if(props)obs_properties_destroy(props);
            return f.size()==neutral.size()&&visible(f)>3000&&status.find("GPU mesh")!=std::string::npos;
        };
        gpu=wait(a,pose,gpu_ready);
        if(gpu){
            auto error=error_between(pose,neutral);mae=error.first;alpha_mae=error.second;
            auto baseline=pose;
            sight::TrackingSignalBus::publish("live2d-a",owner,sight::TrackingKind::Face,face,W,H);
            gpu_track=wait(a,pose,[&](const Frame& f){return gpu_ready(f)&&changed(baseline,f)>500;});
            auto gpu_pose=pose;
            // Re-render the same live tracking snapshot through the software path.
            c=obs_data_create();obs_data_set_bool(c,"gpu_meshes",false);obs_source_update(a,c);obs_data_release(c);
            for(int i=0;i<100;++i){
                sight::TrackingSignalBus::publish("live2d-a",owner,sight::TrackingKind::Face,face,W,H);
                auto f=draw(a);
                pose_mae=error_between(f,gpu_pose).first;
                auto* props=obs_source_properties(a);auto* info=props?obs_properties_get(props,"status"):nullptr;
                const std::string status=info?obs_property_description(info):"";
                if(props)obs_properties_destroy(props);
                if(visible(f)>3000&&pose_mae<5&&status.find("Ready: software,")!=std::string::npos){gpu_pose_equal=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            sight::TrackingSignalBus::withdraw("live2d-a",owner);
        }
        c=obs_data_create();obs_data_set_bool(c,"gpu_meshes",false);obs_source_update(a,c);obs_data_release(c);
        gpu_back=wait(a,pose,[&](const Frame& f){return changed(neutral,f)<20&&visible(f)>3000;});
    }
    bool authored_choices=false,authored_motion=false,authored_expression=false,authored_clear=false;
    size_t motion_delta=0,expression_delta=0;
    if(gpu_back){
        auto* props=obs_source_properties(a);
        auto choice=[&](const char* key,const char* label){
            auto* list=props?obs_properties_get(props,key):nullptr;
            if(list)for(size_t i=0;i<obs_property_list_item_count(list);++i){
                const char* name=obs_property_list_item_name(list,i);
                const char* id=obs_property_list_item_string(list,i);
                if(name&&id&&std::string(name).find(label)!=std::string::npos)return std::string(id);
            }
            return std::string();
        };
        auto clip=choice("motion_clip","Nod"),expr=choice("expression","Smile");
        if(props)obs_properties_destroy(props);
        authored_choices=!clip.empty()&&!expr.empty();
        if(authored_choices){
            auto* c=obs_data_create();obs_data_set_string(c,"motion_clip",clip.c_str());obs_source_update(a,c);obs_data_release(c);
            Frame first;
            authored_motion=wait(a,first,[&](const Frame& f){motion_delta=changed(neutral,f);return visible(f)>3000&&motion_delta>100;});
            authored_motion=authored_motion&&wait(a,pose,[&](const Frame& f){return visible(f)>3000&&changed(first,f)>100;});
            c=obs_data_create();obs_data_set_string(c,"motion_clip","");obs_source_update(a,c);obs_data_release(c);
            authored_clear=wait(a,pose,[&](const Frame& f){return changed(neutral,f)<20;});
            c=obs_data_create();obs_data_set_string(c,"expression",expr.c_str());obs_source_update(a,c);obs_data_release(c);
            authored_expression=wait(a,pose,[&](const Frame& f){expression_delta=changed(neutral,f);return visible(f)>3000&&expression_delta>20;});
            c=obs_data_create();obs_data_set_string(c,"expression","");obs_source_update(a,c);obs_data_release(c);
            authored_clear=authored_clear&&wait(a,pose,[&](const Frame& f){return changed(neutral,f)<20;});
        }
    }
    bool gestures_ok=!std::getenv("SIGHT_P2L_GESTURES");
    if(!gestures_ok&&authored_clear){
        auto trigger=[&](obs_source_t* target,const char* clip){
            calldata_t args;calldata_init(&args);calldata_set_string(&args,"clip",clip);
            const bool called=proc_handler_call(obs_source_get_proc_handler(target),"sight_p2l_gesture_v1",&args);
            const bool accepted=called&&calldata_bool(&args,"accepted");calldata_free(&args);return accepted;
        };
        auto manifest=[](obs_source_t* target){
            calldata_t args;calldata_init(&args);
            std::string result;
            if(proc_handler_call(obs_source_get_proc_handler(target),"mqr_source_actions_v1",&args)){
                if(const char* raw=calldata_string(&args,"json"))result=raw;
            }
            calldata_free(&args);return result;
        };
        auto source_action=[](obs_source_t* target,const char* id){
            calldata_t args;calldata_init(&args);calldata_set_string(&args,"id",id);
            const bool accepted=proc_handler_call(obs_source_get_proc_handler(target),"mqr_source_action_v1",&args)&&calldata_bool(&args,"accepted");
            calldata_free(&args);return accepted;
        };
        const auto advertised=manifest(a);
        bool contract=advertised.find("gesture.bow")!=std::string::npos&&advertised.find("gesture.greet")!=std::string::npos&&
            advertised.find("gesture.cheer")!=std::string::npos&&advertised.find("gesture.dance")!=std::string::npos&&
            !source_action(a,"Idle")&&!source_action(a,"gesture.unknown");
        draw(a);
        const bool admitted=source_action(a,"gesture.bow");
        const bool acted=admitted&&wait(a,pose,[&](const Frame& f){return visible(f)>3000&&changed(neutral,f)>500;});
        const bool action_clear=wait(a,pose,[&](const Frame& f){return visible(f)>3000&&changed(neutral,f)<20;});
        contract=contract&&acted&&action_clear&&changed(draw(b),other)==0;
        std::cout<<"SIGHT_P2L_ACTION contract="<<contract<<" admitted="<<admitted<<" moved="<<acted<<" clear="<<action_clear<<std::endl;
        gestures_ok=contract&&!trigger(a,"No such motion")&&!trigger(a,"Idle");
        // A hidden source does not accumulate deferred gesture commands.
        std::this_thread::sleep_for(std::chrono::milliseconds(650));
        gestures_ok=gestures_ok&&!trigger(a,"Bow")&&!source_action(a,"gesture.bow");
        for(const auto* clip:{"Greet","Bow","Cheer","Dance"}){
            draw(a);
            const bool accepted=trigger(a,clip);
            size_t pixels=0;
            const bool moved=accepted&&wait(a,pose,[&](const Frame& f){pixels=changed(neutral,f);return pixels>500&&visible(f)>3000;});
            const bool independent=changed(draw(b),other)==0;
            const bool recovered=wait(a,pose,[&](const Frame& f){return visible(f)>3000&&changed(neutral,f)<20;});
            gestures_ok=gestures_ok&&accepted&&moved&&independent&&recovered;
            std::cout<<"SIGHT_P2L_GESTURE "<<clip<<" accepted="<<accepted<<" moved="<<moved<<" pixels="<<pixels<<" independent="<<independent<<" recovered="<<recovered<<std::endl;
        }
        auto* weak=obs_source_get_weak_source(a);
        struct Lookup{obs_weak_source_t* weak;obs_hotkey_id id=OBS_INVALID_HOTKEY_ID;} lookup{weak};
        obs_enum_hotkeys([](void* ctx,obs_hotkey_id id,obs_hotkey_t* key){
            auto& q=*static_cast<Lookup*>(ctx);
            if(obs_hotkey_get_registerer_type(key)==OBS_HOTKEY_REGISTERER_SOURCE&&
               obs_hotkey_get_registerer(key)==q.weak&&std::string(obs_hotkey_get_name(key))=="sight.p2l.bow"){
                q.id=id;return false;
            }return true;
        },&lookup);
        obs_weak_source_release(weak);
        draw(a);
        if(lookup.id!=OBS_INVALID_HOTKEY_ID){
            obs_hotkey_enable_callback_rerouting(true);
            obs_hotkey_trigger_routed_callback(lookup.id,true);
            obs_hotkey_trigger_routed_callback(lookup.id,false);
            obs_hotkey_enable_callback_rerouting(false);
        }
        const bool hotkey=lookup.id!=OBS_INVALID_HOTKEY_ID&&wait(a,pose,[&](const Frame& f){return visible(f)>3000&&changed(neutral,f)>500;});
        const bool hotkey_clear=wait(a,pose,[&](const Frame& f){return visible(f)>3000&&changed(neutral,f)<20;});
        gestures_ok=gestures_ok&&hotkey&&hotkey_clear;
        std::cout<<"SIGHT_P2L_GESTURE_HOTKEY activated="<<hotkey<<" clear="<<hotkey_clear<<std::endl;
    }
    std::cout<<"SIGHT_P2L_AUTHORED choices="<<authored_choices<<" motion="<<authored_motion<<" motion_pixels="<<motion_delta
        <<" expression="<<authored_expression<<" expression_pixels="<<expression_delta<<" clear="<<authored_clear<<std::endl;
    std::cout<<"SIGHT_P2L_GPU active="<<gpu<<" mae="<<mae<<" alpha_mae="<<alpha_mae
        <<" tracking="<<gpu_track<<" pose_mae="<<pose_mae<<" pose_equal="<<gpu_pose_equal<<" software_back="<<gpu_back<<std::endl;
    std::cout<<"SIGHT_P2L_AUDIO motion="<<audio_motion<<" changed="<<audio_delta<<" independent="<<audio_independent
        <<" silence="<<audio_silence<<" muted="<<audio_muted<<" unmuted="<<audio_unmuted<<" zero="<<audio_zero<<" removed="<<audio_removed<<std::endl;
    // Optional actual-process benchmark. Same source, output size, workload and
    // readback for both renderers; no claims about isolated GPU execution time.
    if(std::getenv("SIGHT_P2L_BENCH")&&authored_clear){
        using Clock=std::chrono::steady_clock;
        for(bool mesh:{false,true}){
            auto* c=obs_data_create();obs_data_set_bool(c,"gpu_meshes",mesh);obs_source_update(a,c);obs_data_release(c);
            Frame f;
            if(!wait(a,f,[&](const Frame& x){return visible(x)>3000;}))continue;
            auto start=Clock::now();auto cpu=std::clock();
            std::vector<double> samples;size_t frames=0,changes=0;
            Frame previous;
            while(Clock::now()-start<std::chrono::seconds(5)){
                const auto tick=Clock::now();
                auto tracking_face=face;
                const float phase=std::chrono::duration<float>(tick-start).count()*3.f;
                tracking_face.blendshapes[0]=.5f+.48f*std::sin(phase);
                tracking_face.head_transform[8]=.4f*std::sin(phase);
                sight::TrackingSignalBus::publish("live2d-a",owner,sight::TrackingKind::Face,tracking_face,W,H);
                const auto before=Clock::now();auto next=draw(a);
                samples.push_back(std::chrono::duration<double,std::milli>(Clock::now()-before).count());
                if(visible(next)>3000){++frames;if(changed(previous,next)>20)++changes;}
                previous=std::move(next);
                std::this_thread::sleep_until(tick+std::chrono::milliseconds(16));
            }
            auto wall=std::chrono::duration<double>(Clock::now()-start).count();
            double used=double(std::clock()-cpu)/CLOCKS_PER_SEC;
            std::sort(samples.begin(),samples.end());
            std::cout<<"SIGHT_P2L_BENCH mesh="<<mesh<<" wall="<<wall<<" cpu_seconds="<<used
                     <<" frames="<<frames<<" changed="<<changes<<" median_ms="<<samples[samples.size()/2]
                     <<" p95_ms="<<samples[(samples.size()-1)*95/100]<<std::endl;
            sight::TrackingSignalBus::withdraw("live2d-a",owner);
        }
    }
    if(tone)obs_source_release(tone);
    std::cout<<"SIGHT_P2L_RENDER registered="<<registered<<" loaded="<<loaded<<" pixels="<<visible(neutral)
        <<" second="<<second<<" tracked="<<tracking<<" changed="<<delta<<" independent="<<independent
        <<" resumed="<<resumed<<" loss="<<loss<<" resize="<<resize<<" invalid="<<invalid<<" malformed="<<malformed<<" reload="<<reload<<std::endl;
    if(a)obs_source_release(a);if(b)obs_source_release(b);obs_shutdown();
    return !(registered&&loaded&&second&&tracking&&independent&&loss&&resize&&invalid&&malformed&&reload&&resumed&&audio_motion&&audio_independent&&audio_silence&&audio_muted&&audio_unmuted&&audio_zero&&audio_removed&&gpu&&gpu_track&&gpu_pose_equal&&gpu_back&&mae<5&&alpha_mae<5&&authored_choices&&authored_motion&&authored_expression&&authored_clear&&body_motion&&body_independent&&body_loss&&articulation_ok&&gestures_ok);
}
