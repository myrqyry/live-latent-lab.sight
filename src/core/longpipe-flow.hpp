#pragma once
#include "flow-matte.hpp"
#include "subject_matte_history.hpp"
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
#include "cuda-warp-client.hpp"
#include <cstdlib>
#endif
#include <chrono>
#include <string>
#include <memory>
#include <stdexcept>
#if defined(USE_ONNX_MEDIAPIPE) && defined(SIGHT_ANIMEGAN_ONLY)
#include "onnx_session.hpp"
#endif

namespace sight {
// Worker-owned previous/current NCHW planes in graph input order.
// Keep the previous frame in place; only the current half needs packing.
class LongpipeCanvasPair {
    std::vector<float> frames_;
    size_t previous_size_=0;
public:
    bool has_previous(size_t count)const{return count&&previous_size_==count;}
    void reset(){previous_size_=0;}
    void remember(const std::vector<float>&canvas){
        frames_.resize(2*canvas.size());
        std::copy(canvas.begin(),canvas.end(),frames_.begin());
        previous_size_=canvas.size();
    }
    std::vector<float>& prepare(const std::vector<float>&canvas){
        if(!has_previous(canvas.size()))throw std::logic_error("Flow canvas history mismatch");
        std::copy(canvas.begin(),canvas.end(),frames_.begin()+previous_size_);
        return frames_;
    }
};

// One optional auxiliary session on the existing matte worker. No render
// callback, extra capture, timer or independent queue.
class LongpipeFlow {
    using Clock=std::chrono::steady_clock;
    unsigned w_=0,h_=0,sw_=0,sh_=0,cw_=0,ch_=0,bw_=0,bh_=0,fw_=0,fh_=0;
    Clock::time_point previous_time_{};
    LongpipeCanvasPair canvas_pair_;
    std::vector<float> flow_;
    std::vector<uint8_t> previous_rgb_,previous_alpha_;
    MatteWarpScratch warp_scratch_;
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
    CudaWarpClient cuda_warp_;
    bool small_warp_=false;
#endif
#if defined(USE_ONNX_MEDIAPIPE) && defined(SIGHT_ANIMEGAN_ONLY)
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
#endif
    std::string status_,provider_,pair_;
    bool ready_=false,active_=false;
    uint64_t runs_=0,cuda_warp_runs_=0;
public:
    void reset(){
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
        cuda_warp_.release();
#endif
        canvas_pair_.reset();previous_rgb_.clear();previous_alpha_.clear();
        w_=h_=sw_=sh_=0;previous_time_={};
        if(ready_){active_=false;status_="Flow ready — "+provider_+"; "+pair_;}
    }
    bool ready()const{return ready_;}
    uint64_t runs()const{return runs_;}
    uint64_t cuda_warp_runs()const{return cuda_warp_runs_;}
    uint64_t graph_replays()const{
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
        return cuda_warp_.graph_replays();
#else
        return 0;
#endif
    }
    const std::string&status()const{return status_;}
    std::string detail(float retention)const{
        if(ready_&&!(retention>0))
            return status_+"; not running while Matte stabilization is off";
        return status_;
    }
    void load(const std::string&path,unsigned cw,unsigned ch,bool prefer_gpu,bool require_cuda){
        reset();ready_=active_=false;runs_=cuda_warp_runs_=0;
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
        cuda_warp_.configure({});small_warp_=false;
#endif
        status_.clear();provider_.clear();pair_.clear();flow_.clear();
#if defined(USE_ONNX_MEDIAPIPE) && defined(SIGHT_ANIMEGAN_ONLY)
        session_.reset();env_.reset();
#endif
        if(path.empty()){status_="No Longpipe flow selected; using ordinary stabilization when enabled.";return;}
#if defined(USE_ONNX_MEDIAPIPE) && defined(SIGHT_ANIMEGAN_ONLY)
        try{
            struct Tier {const char* label;unsigned cw,ch,bw,bh,fw,fh;};
            // Official refined matte canvas, base resolution and backward-flow grid.
            constexpr Tier tiers[]={{"XS",384,240,128,80,64,40},{"Small",384,224,192,112,48,28},
                {"Medium",512,320,256,160,64,40},{"Large",640,400,256,160,64,40},
                {"XL",1280,768,320,192,80,48}};
            cw_=cw;ch_=ch;bw_=bh_=fw_=fh_=0;
            for(const auto&t:tiers){
                const bool landscape=cw==t.cw&&ch==t.ch;
                const bool portrait=cw==t.ch&&ch==t.cw;
                if(!landscape&&!portrait)continue;
                bw_=landscape?t.bw:t.bh;bh_=landscape?t.bh:t.bw;
                fw_=landscape?t.fw:t.fh;fh_=landscape?t.fh:t.fw;
                pair_=std::string(t.label)+(landscape?" landscape (":" portrait (")
                    +std::to_string(cw)+"x"+std::to_string(ch)+")";
                break;
            }
            if(!bw_)throw std::runtime_error("Unsupported Longpipe matte canvas "+
                std::to_string(cw)+"x"+std::to_string(ch));
            const auto contract="Expected "+pair_+" flow: float32 frames [1,6,"+
                std::to_string(ch)+","+std::to_string(cw)+"] and float32 flow [1,2,"+
                std::to_string(fh_)+","+std::to_string(fw_)+"].";
            env_=std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING,"LongpipeFlow");
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(2);options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            const char*provider=nullptr;
            session_=lll::open_onnx_session(*env_,path.c_str(),options,prefer_gpu,&provider,require_cuda);
            if(session_->GetInputCount()!=1||session_->GetOutputCount()!=1)
                throw std::runtime_error(contract);
            Ort::AllocatorWithDefaultOptions a;
            auto in_type=session_->GetInputTypeInfo(0),out_type=session_->GetOutputTypeInfo(0);
            const auto in=in_type.GetTensorTypeAndShapeInfo(),out=out_type.GetTensorTypeAndShapeInfo();
            if(in.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
                out.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
                in.GetShape()!=std::vector<int64_t>{1,6,ch_,cw_}||
                out.GetShape()!=std::vector<int64_t>{1,2,fh_,fw_}||
                std::string(session_->GetInputNameAllocated(0,a).get())!="frames"||
                std::string(session_->GetOutputNameAllocated(0,a).get())!="flow")
                throw std::runtime_error(contract);
            ready_=true;provider_=provider?provider:"provider unknown";status_="Flow ready — "+provider_+"; "+pair_;
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
            // Explicit opt-in; 640 requires its own flag. Never for CPU ORT.
            const char* requested=std::getenv("SIGHT_LONGPIPE_CUDA_WARP");
            const char* small=std::getenv("SIGHT_LONGPIPE_CUDA_WARP_SMALL");
            small_warp_=small&&std::string_view(small)=="1"&&std::max(cw_,ch_)==640;
            if(requested&&std::string_view(requested)=="1"&&
               (std::max(cw_,ch_)==1280||small_warp_)&&provider_.find("CUDA")!=std::string::npos){
                // An optional backend setup error must not disable the flow model.
                try{cuda_warp_.configure(CudaWarpClient::sibling_library());}catch(...){}
            }
#endif
        }catch(const std::exception&e){
            session_.reset();env_.reset();status_="Flow unavailable; using ordinary stabilization. "+std::string(e.what()).substr(0,384);
        }
#else
        status_="Flow unavailable in this build; using ordinary stabilization.";
#endif
    }
    // Return changed alpha count. On inference failure keep fresh alpha,
    // release the auxiliary session, and fall back on later frames.
    size_t apply(std::vector<uint8_t>&alpha,const std::vector<uint8_t>&rgb,
        const std::vector<float>&canvas,unsigned w,unsigned h,unsigned sw,unsigned sh,
        Clock::time_point captured,float retention)
    {
        if(!ready_||!(retention>0)){reset();return 0;}
        const size_t n=size_t(w)*h,cn=size_t(cw_)*ch_*3;
        if(!w||!h||w>1280||h>1280||!sw||!sh||alpha.size()!=n||rgb.size()!=3*n||canvas.size()!=cn){
            reset();return 0;
        }
        size_t changed=0;
#if defined(USE_ONNX_MEDIAPIPE) && defined(SIGHT_ANIMEGAN_ONLY)
        const bool comparable=w==w_&&h==h_&&sw==sw_&&sh==sh_&&canvas_pair_.has_previous(cn)&&
           captured>previous_time_&&captured-previous_time_<=std::chrono::milliseconds(500);
        if(!comparable)reset();
        if(comparable&&flow_stationary(previous_rgb_,rgb,w,h)){
            changed=blend_stationary_matte(alpha,rgb,previous_alpha_,previous_rgb_,retention);
            active_=false;
            status_="Flow ready — "+provider_+"; "+pair_+"; stationary stabilization";
        }else if(comparable){
            try{
                auto& frames=canvas_pair_.prepare(canvas);
                const int64_t shape[]={1,6,ch_,cw_};
                auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
                auto input=Ort::Value::CreateTensor<float>(mem,frames.data(),frames.size(),shape,4);
                const char*ins[]={"frames"};const char*outs[]={"flow"};
                auto result=session_->Run(Ort::RunOptions{nullptr},ins,&input,1,outs,1);
                if(result.size()!=1||!result[0].IsTensor())throw std::runtime_error("Missing flow tensor");
                auto info=result[0].GetTensorTypeAndShapeInfo();
                if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
                   info.GetShape()!=std::vector<int64_t>{1,2,fh_,fw_})throw std::runtime_error("Unexpected flow shape");
                auto*p=result[0].GetTensorData<float>();
                flow_.assign(p,p+size_t(fw_)*fh_*2);
                if(!std::all_of(flow_.begin(),flow_.end(),[](float v){return std::isfinite(v);}))
                    throw std::runtime_error("Nonfinite flow");
                bool used_cuda=false;
#ifdef SIGHT_HAVE_LONGPIPE_CUDA_WARP
                if(n>=750000||(small_warp_&&n>=200000&&n<=256000))used_cuda=cuda_warp_.try_apply(alpha,rgb,previous_alpha_,previous_rgb_,
                    w,h,flow_,fw_,fh_,bw_,bh_,retention,changed);
#endif
                if(used_cuda)++cuda_warp_runs_;
                else changed=warp_matte(alpha,rgb,previous_alpha_,previous_rgb_,w,h,flow_,fw_,fh_,bw_,bh_,retention,warp_scratch_);
                ++runs_;
                if(!active_){active_=true;status_="Flow active — "+provider_+"; "+pair_;}
            }catch(const std::exception&e){
                ready_=false;session_.reset();env_.reset();reset();flow_.clear();
                status_="Flow failed; using ordinary stabilization. "+std::string(e.what()).substr(0,384);
                return 0;
            }
        }
#endif
        canvas_pair_.remember(canvas);previous_rgb_=rgb;previous_alpha_=alpha;
        w_=w;h_=h;sw_=sw;sh_=sh;previous_time_=captured;
        return changed;
    }
};
}
