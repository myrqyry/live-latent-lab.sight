#include "../src/u2net-filter.cpp"
#include <future>
#include <iostream>
OBS_DECLARE_MODULE()
#define CHECK(x) do{if(!(x)){std::cerr<<"FAIL: "<<#x<<"\n";return 1;}}while(0)
int main(){
    using namespace std::chrono_literals;
    CHECK(obs_startup("en-US",nullptr,nullptr));
    struct ObsGuard{~ObsGuard(){obs_wait_for_destroy_queue();obs_shutdown();}} obs_guard;
    obs_source_info info{};
    info.id="sight_handoff_fixture";info.type=OBS_SOURCE_TYPE_INPUT;info.output_flags=OBS_SOURCE_VIDEO;
    info.get_name=[](void*){return "Handoff fixture";};
    info.create=[](obs_data_t*,obs_source_t* source)->void*{return source;};
    info.destroy=[](void*){};
    obs_register_source(&info);
    auto* target=obs_source_create_private(info.id,"target",nullptr);
    auto* replacement=obs_source_create_private(info.id,"replacement",nullptr);
    struct Sources{obs_source_t*a;obs_source_t*b;~Sources(){if(a)obs_source_release(a);if(b)obs_source_release(b);}} sources{target,replacement};
    CHECK(target&&replacement);

    U2NetFilter f;f.model_ready=true;f.model_generation=1;
    const auto now=std::chrono::steady_clock::now();
    MatteRevision tag;tag.binding=19;
    sight::SourceIdentity source{};source[0]='f';
    constexpr uint64_t framing_revision=7;
    f.capture_scratch.assign(16,17);
    auto nonblocking=[&](std::mutex&m,auto task){
        std::unique_lock guard(m);
        auto result=std::async(std::launch::async,task);
        bool ready=result.wait_for(500ms)==std::future_status::ready;
        guard.unlock();return ready&&result.get();
    };
    CHECK(nonblocking(f.input_mutex,[&]{return !try_submit(&f,1,320,2,2,2,2,now,tag,source,framing_revision);}));
    CHECK(!f.frame_pending&&f.capture_scratch.size()==16);
    CHECK(!try_submit(&f,0,320,2,2,2,2,now,tag,source,framing_revision));
    CHECK(try_submit(&f,1,320,2,2,2,2,now,tag,source,framing_revision)&&f.frame_pending&&f.input_rgba[0]==17);
    CHECK(!try_submit(&f,1,320,2,2,2,2,now,tag,source,framing_revision));
    CHECK(f.frame_revision.binding==tag.binding&&f.frame_source==source&&f.frame_framing_revision==framing_revision);
    f.output_mask.assign(4,90);f.raw_mask.assign(4,20);f.output_width=f.output_height=2;
    f.output_generation=1;f.new_output=true;
    uint32_t w=0,h=0;uint64_t generation=0;
    CHECK(nonblocking(f.output_mutex,[&]{return !try_copy_matte(&f,false,w,h,generation);}));
    CHECK(f.new_output&&f.upload_scratch.empty());
    CHECK(try_copy_matte(&f,false,w,h,generation)&&w==2&&h==2&&generation==1);
    CHECK(f.output_mask[0]==90&&f.upload_scratch[0]==90);
    f.new_output=true;
    CHECK(try_copy_matte(&f,true,w,h,generation)&&f.upload_scratch[0]==20&&f.raw_mask[0]==20);
    f.model_generation=2;f.new_output=true;
    CHECK(!try_copy_matte(&f,false,w,h,generation));
    CHECK(observe_matte_target(&f,target,320,180));
    const auto before=f.model_generation.load();
    f.output_sequence=99;f.output_mask.assign(4,42);
    CHECK(observe_matte_target(&f,target,320,180)&&f.model_generation==before);
    CHECK(nonblocking(f.input_mutex,[&]{return !observe_matte_target(&f,replacement,320,180);}));
    CHECK(nonblocking(f.output_mutex,[&]{return !observe_matte_target(&f,replacement,320,180);}));
    CHECK(f.output_sequence==99&&f.model_generation==before);
    CHECK(f.capture_target.matches(target)&&!f.capture_target.matches(replacement));
    CHECK(observe_matte_target(&f,replacement,320,180));
    CHECK(f.model_generation==before+1&&f.output_sequence==0&&f.output_mask.empty());
    CHECK(f.capture_target.matches(replacement)&&!f.capture_target.matches(target));
    CHECK(!f.frame_pending&&f.wants_frame);
    std::cout<<"SIGHT_CUTOUT_HANDOFF_PASS=1\n";
}
