#include "object_categories.hpp"
#pragma once
// Native adapter for the onnx-community RF-DETR Nano export:
// RGB [0,1], 384x384 stretch, normalized cxcywh and raw COCO logits.
// This deliberately does not auto-detect other RF-DETR export contracts.
#include "object_tracks.hpp"
#include "onnx_session.hpp"
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
namespace sight {
class RfdetrDetector {
    static constexpr int side=384, queries=300, classes=91;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"SightRFDETR"};
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> labels_;
    std::vector<float> tensor_;
    std::string error_,provider_;
public:
    const std::string& error() const{return error_;}
    const std::string& provider() const{return provider_;}
    bool load(const std::string& model,const std::string& labels,bool require_cuda=true){
        session_.reset();labels_.clear();provider_.clear();error_.clear();
        try{
            std::ifstream f(labels);
            std::string line;
            while(std::getline(f,line)){
                if(!line.empty()&&line.back()=='\r')line.pop_back();
                if(line.size()>96||labels_.size()>=classes)
                    throw std::runtime_error("Invalid RF-DETR labels");
                labels_.push_back(line);
            }
            if(labels_.size()!=classes||labels_[1]!="person"||labels_[18]!="dog"||
               labels_[2]!="bicycle")
                throw std::runtime_error("Expected COCO-91 label slots");
            Ort::SessionOptions opt;
            opt.SetIntraOpNumThreads(2);opt.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            const char* configured=nullptr;
            auto s=lll::open_onnx_session(env_,model.c_str(),opt,true,&configured,require_cuda);
            if(s->GetInputCount()!=1||s->GetOutputCount()!=2)
                throw std::runtime_error("Expected RF-DETR Nano input and two outputs");
            Ort::AllocatorWithDefaultOptions a;
            const auto n=s->GetInputNameAllocated(0,a);
            const auto t=s->GetInputTypeInfo(0);
            const auto ti=t.GetTensorTypeAndShapeInfo();
            const auto shape=ti.GetShape();
            if(std::string_view(n.get())!="pixel_values"||
               ti.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
               shape.size()!=4||(shape[0]!=1&&shape[0]!=-1)||shape[1]!=3||
               (shape[2]!=side&&shape[2]!=-1)||(shape[3]!=side&&shape[3]!=-1))
                throw std::runtime_error("Unsupported RF-DETR input contract");
            bool boxes=false,logits=false;
            for(size_t i=0;i<2;++i){
                auto name=s->GetOutputNameAllocated(i,a);
                auto type=s->GetOutputTypeInfo(i);
                auto info=type.GetTensorTypeAndShapeInfo();
                auto dims=info.GetShape();
                if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
                   dims.size()!=3||(dims[0]!=1&&dims[0]!=-1)||dims[1]!=queries)
                    throw std::runtime_error("Unsupported RF-DETR output shape");
                boxes|=std::string_view(name.get())=="pred_boxes"&&dims[2]==4;
                logits|=std::string_view(name.get())=="logits"&&dims[2]==classes;
            }
            if(!boxes||!logits)throw std::runtime_error("Unsupported RF-DETR output names");
            tensor_.resize(3*side*side);
            provider_=configured?configured:"unknown";
            session_=std::move(s);return true;
        }catch(const std::exception& e){error_=e.what();return false;}
    }
    // A single worker owns the session and scratch tensor.
    bool detect(const uint8_t* rgba,unsigned w,unsigned h,float threshold,
                std::vector<ObjectDetection>& out,int max_results=16,const ObjectCategories& categories={}){
        out.clear();error_.clear();
        if(!categories.valid){error_="Enter nonempty comma-separated object category labels";return false;}
        if(!session_||!rgba||w<8||h<8||w>4096||h>4096||
           !std::isfinite(threshold)||threshold<.25f||threshold>1.f||
           max_results<1||max_results>16){
            error_="Invalid RF-DETR frame, threshold or session";return false;
        }
        try{
            for(int y=0;y<side;++y){
                const float sy=std::clamp((y+.5f)*h/side-.5f,0.f,float(h-1));
                const unsigned y0=unsigned(sy),y1=std::min(y0+1,h-1);
                const float fy=sy-y0;
                for(int x=0;x<side;++x){
                    const float sx=std::clamp((x+.5f)*w/side-.5f,0.f,float(w-1));
                    const unsigned x0=unsigned(sx),x1=std::min(x0+1,w-1);
                    const float fx=sx-x0;
                    for(int c=0;c<3;++c){
                        const float a=rgba[(size_t(y0)*w+x0)*4+c]*(1-fx)+rgba[(size_t(y0)*w+x1)*4+c]*fx;
                        const float b=rgba[(size_t(y1)*w+x0)*4+c]*(1-fx)+rgba[(size_t(y1)*w+x1)*4+c]*fx;
                        tensor_[size_t(c)*side*side+y*side+x]=(a*(1-fy)+b*fy)/255.f;
                    }
                }
            }
            const int64_t dims[]={1,3,side,side};
            auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
            auto input=Ort::Value::CreateTensor<float>(mem,tensor_.data(),tensor_.size(),dims,4);
            const char* in="pixel_values";
            const char* names[]={"pred_boxes","logits"};
            auto results=session_->Run(Ort::RunOptions{nullptr},&in,&input,1,names,2);
            if(results.size()!=2||results[0].GetTensorTypeAndShapeInfo().GetShape()!=
               std::vector<int64_t>{1,queries,4}||
               results[1].GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{1,queries,classes})
                throw std::runtime_error("Invalid RF-DETR runtime output shape");
            const auto* boxes=results[0].GetTensorData<float>();
            const auto* logits=results[1].GetTensorData<float>();
            if(threshold==1.f)return true;
            const float cutoff=std::log(threshold/(1.f-threshold));
            struct Candidate{float logit;int query,cls;};
            std::vector<Candidate> candidates;
            for(int q=0;q<queries;++q)
                for(int c=1;c<classes;++c){
                    const float z=logits[q*classes+c];
                    if(!labels_[c].empty()&&categories.accepts(labels_[c])&&std::isfinite(z)&&z>=cutoff)
                        candidates.push_back({z,q,c});
                }
            std::stable_sort(candidates.begin(),candidates.end(),
                 [](const auto& a,const auto& b){return a.logit>b.logit;});
            for(const auto& v:candidates){
                const float* b=boxes+v.query*4;
                if(!std::all_of(b,b+4,[](float z){return std::isfinite(z);})||
                   b[2]<=0.f||b[3]<=0.f)continue;
                const float x=std::clamp(b[0]-b[2]*.5f,0.f,1.f);
                const float y=std::clamp(b[1]-b[3]*.5f,0.f,1.f);
                const float r=std::clamp(b[0]+b[2]*.5f,0.f,1.f);
                const float bot=std::clamp(b[1]+b[3]*.5f,0.f,1.f);
                ObjectDetection d{x,y,r-x,bot-y,1.f/(1.f+std::exp(-v.logit)),labels_[v.cls],v.cls};
                if(valid_object(d))out.push_back(std::move(d));
                if(out.size()==size_t(max_results))break;
            }
            return true;
        }catch(const std::exception& e){out.clear();error_=e.what();return false;}
    }
};
}
