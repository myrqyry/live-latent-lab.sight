// Only for isolated smoke: deterministic timing inputs, real CUDA inference.
#include <atomic>
#include <cstdint>
static std::atomic<uint64_t> timing{1000000};
extern "C" uint64_t obs_get_average_frame_time_ns(){return timing.load();}
extern "C" void sight_fixture_set_render_ns(uint64_t ns){timing.store(ns);}

// Optional counter injection. Ordinary timing-only tests retain real counters.
#include <dlfcn.h>
struct video_output;
static std::atomic<int> counter_mode{-1};
static std::atomic<uint32_t> render_total{1000},render_missed{100},encode_total{1000},encode_missed{100};
extern "C" void sight_fixture_set_frame_misses(int mode){counter_mode=mode;}
extern "C" uint32_t obs_get_total_frames(){
    if(counter_mode.load()>=0)return render_total.fetch_add(30)+30;
    return reinterpret_cast<uint32_t(*)()>(dlsym(RTLD_NEXT,"obs_get_total_frames"))();
}
extern "C" uint32_t obs_get_lagged_frames(){
    const int mode=counter_mode.load();
    if(mode>=0)return render_missed.fetch_add((mode&1)?1:0)+((mode&1)?1:0);
    return reinterpret_cast<uint32_t(*)()>(dlsym(RTLD_NEXT,"obs_get_lagged_frames"))();
}
extern "C" uint32_t video_output_get_total_frames(const video_output* video){
    if(counter_mode.load()>=0)return encode_total.fetch_add(30)+30;
    return reinterpret_cast<uint32_t(*)(const video_output*)>(dlsym(RTLD_NEXT,"video_output_get_total_frames"))(video);
}
extern "C" uint32_t video_output_get_skipped_frames(const video_output* video){
    const int mode=counter_mode.load();
    if(mode>=0)return encode_missed.fetch_add((mode&2)?1:0)+((mode&2)?1:0);
    return reinterpret_cast<uint32_t(*)(const video_output*)>(dlsym(RTLD_NEXT,"video_output_get_skipped_frames"))(video);
}
