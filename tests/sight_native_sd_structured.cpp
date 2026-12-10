#include "engines/stable_diffusion_backend.hpp"
#include <cstdio>
#include <stdexcept>
#define CHECK(x) do{if(!(x)){std::fprintf(stderr,"SD_STRUCTURED_FAIL line=%d %s: %s\n",__LINE__,#x,backend.last_error().c_str());return 1;}}while(false)
int main(int argc,char**argv){
    using Backend=lll::engines::StableDiffusionBackend;
    Backend backend;
    CHECK(argc==3||argc==5);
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
    auto preview_request=p;
    preview_request.steps=8;preview_request.strength=.85f;
    const auto without_preview=engine.generate_result(preview_request);
    CHECK(without_preview.ok());
    CHECK(engine.capabilities().supports_decoded_preview);
    preview_request.preview_interval=1;
    int preview_count=0;bool intermediate=false,competing_rejected=false;
    Backend competing;
    CHECK(engine.set_progress_observer([&](const lll::framework::ProgressInfo& info){
        if(info.preview){
            if(!info.preview->valid()||info.preview->width!=128||info.preview->height!=128||
               info.step<=0||info.total_steps<info.step)throw std::runtime_error("invalid preview");
            ++preview_count;intermediate|=info.step<info.total_steps;
            if(preview_count==1)competing_rejected=competing.generate_result(p).error==lll::framework::EngineError::DEVICE_ERROR;
        }
        return true;
    }));
    const auto with_preview=engine.generate_result(preview_request);
    CHECK(with_preview.ok()&&with_preview.value.data==without_preview.value.data&&preview_count>1&&intermediate&&competing_rejected);
    CHECK(engine.set_progress_observer([&](const lll::framework::ProgressInfo& info){return !info.preview;}));
    CHECK(engine.generate_result(preview_request).error==lll::framework::EngineError::CANCELLED);
    CHECK(engine.set_progress_observer({}));
    CHECK(engine.generate_result(preview_request).error==lll::framework::EngineError::INVALID_PARAMS);
    int stray=0;
    CHECK(engine.set_progress_observer([&](const lll::framework::ProgressInfo& info){if(info.preview)++stray;return true;}));
    CHECK(engine.generate_result(p).value.data==baseline.data&&stray==0);
    CHECK(engine.set_progress_observer({}));
    std::printf("SD_DECODED_PREVIEW count=%d final_exact=1 cancel=1 restored=1\n",preview_count);
    if(argc==5){
        using lll::framework::EngineError;
        using lll::framework::LoRASpec;
        auto different=[](const auto&a,const auto&b){
            if(a.empty()||a.size()!=b.size())return -1.;
            double sum=0;for(size_t i=0;i<a.size();++i)sum+=std::abs(int(a[i])-int(b[i]));
            return sum/a.size();
        };
        CHECK(engine.capabilities().supports_multi_lora&&engine.capabilities().max_loras==2);
        p.loras=std::vector<LoRASpec>{{argv[3],.7f}};
        auto first=engine.generate_result(p);
        CHECK(first.ok()&&different(first.value.data,baseline.data)>.01);
        p.loras->push_back({argv[4],.6f});
        auto mixed=engine.generate_result(p);
        CHECK(mixed.ok()&&different(first.value.data,mixed.value.data)>.01);
        CHECK(engine.generate_result(p).value.data==mixed.value.data);
        (*p.loras)[0].weight=.25f;
        auto changed=engine.generate_result(p);
        CHECK(changed.ok()&&different(changed.value.data,mixed.value.data)>.01);
        p.loras->push_back({argv[3],1.f});
        CHECK(engine.generate_result(p).error==EngineError::INVALID_PARAMS);
        p.loras=std::vector<LoRASpec>{{argv[3],.7f},{argv[3],.6f}};
        CHECK(engine.generate_result(p).error==EngineError::INVALID_PARAMS);
        p.loras=std::vector<LoRASpec>{{argv[3],3.f}};
        CHECK(engine.generate_result(p).error==EngineError::INVALID_PARAMS);
        p.loras=std::vector<LoRASpec>{{"/nonexistent/sight-test-lora.safetensors",1.f}};
        CHECK(engine.generate_result(p).error==EngineError::MISSING_FILE);
        p.loras=std::vector<LoRASpec>{{argv[3],0.f},{argv[4],0.f}};
        CHECK(engine.generate_result(p).value.data==baseline.data);
        p.loras=std::vector<LoRASpec>{};
        CHECK(engine.generate_result(p).value.data==baseline.data);
        p.loras.reset();
        CHECK(engine.generate_result(p).value.data==baseline.data);
        std::printf("SD_RUNTIME_LORA first_mae=%g mixed_mae=%g changed_mae=%g restored=1 pass=1\n",
                    different(first.value.data,baseline.data),different(first.value.data,mixed.value.data),different(changed.value.data,mixed.value.data));
    }
    std::printf("SD_STRUCTURED typed_equal=1 rejected=1 cancelled=1 callback_failure=1 restored=1 callbacks=%u elapsed=%f pass=1\n",callbacks,observed_elapsed);
}
