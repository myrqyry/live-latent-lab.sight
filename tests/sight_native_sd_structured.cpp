#include "engines/stable_diffusion_backend.hpp"
#include <cstdio>
#include <stdexcept>
#define CHECK(x) do{if(!(x)){std::fprintf(stderr,"SD_STRUCTURED_FAIL line=%d %s: %s\n",__LINE__,#x,backend.last_error().c_str());return 1;}}while(false)
int main(int argc,char**argv){
    using Backend=lll::engines::StableDiffusionBackend;
    Backend backend;
    CHECK(argc==3);
    Backend::EngineConfig c{};c.model_path=argv[1];c.taesd_path=argv[2];
    c.backend_device="CUDA0";c.use_gpu=true;c.num_threads=2;
    CHECK(backend.initialize_result(c).ok()&&backend.model_version()=="SD 1.x");
    Backend::GenerationParams p{};p.prompt="forest cottage";p.width=p.height=128;
    p.seed=42;p.steps=1;p.cfg_scale=1;p.strength=.35f;
    p.sample_method_name="lcm";p.scheduler_name="lcm";p.continuous_denoise=true;
    std::vector<uint8_t> init(128*128*3);
    for(unsigned y=0;y<128;++y)for(unsigned x=0;x<128;++x){
        auto k=(y*128+x)*3;init[k]=uint8_t(x*2);init[k+1]=uint8_t(y*2);init[k+2]=uint8_t((x^y)*2);
    }
    p.init_image=init.data();
    auto baseline=backend.generate(p);
    CHECK(baseline.data.size()==128*128*3);
    // Real inference must produce identical output with padded BGRA input.
    std::vector<uint8_t> padded(128*520,231);
    for(unsigned y=0;y<128;++y)for(unsigned x=0;x<128;++x){
        const auto i=(y*128+x)*3,j=y*520+x*4;
        padded[j]=init[i+2];padded[j+1]=init[i+1];padded[j+2]=init[i];
    }
    auto typed=p;
    typed.init_image=nullptr;
    typed.init_view=lll::framework::ImageView{padded.data(),padded.size(),128,128,520,lll::framework::PixelFormat::BGRA8};
    CHECK(backend.generate(typed).data==baseline.data);
    typed.init_view->size_bytes=1;
    CHECK(backend.generate(typed).data.empty());
    typed.init_view->size_bytes=padded.size();
    typed.init_image=init.data();
    CHECK(backend.generate(typed).data.empty());
    unsigned callbacks=0;
    float observed_elapsed=-1.f;
    lll::framework::VisionEngine& engine=backend;
    CHECK(engine.set_progress_observer([&](const lll::framework::ProgressInfo& info){
        ++callbacks;observed_elapsed=info.elapsed_sec;
        return false; // request cooperative cancellation
    }));
    auto cancelled=engine.generate_result(p);
    CHECK(callbacks>0&&observed_elapsed>=0&&cancelled.value.data.empty()&&!cancelled.ok()&&cancelled.error==lll::framework::EngineError::CANCELLED);
    CHECK(engine.set_progress_observer([](const lll::framework::ProgressInfo&)->bool{throw std::runtime_error("test");}));
    CHECK(engine.generate_result(p).error==lll::framework::EngineError::INTERNAL_ERROR);
    CHECK(engine.set_progress_observer({}));
    CHECK(engine.generate_result(p).value.data==baseline.data);
    std::printf("SD_STRUCTURED typed_equal=1 rejected=1 cancelled=1 callback_failure=1 restored=1 callbacks=%u elapsed=%f pass=1\n",callbacks,observed_elapsed);
}
