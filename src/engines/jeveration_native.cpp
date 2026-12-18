#include "jeveration_native.hpp"
#include "jeveration_prompt.hpp"
#include "common/gpu-init-admission.hpp"
#include <onnxruntime_cxx_api.h>
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace lll::engines::jeveration {
namespace {
namespace fs = std::filesystem;
constexpr int64_t N=128,H=2560,K=8192,D=64,C=77;
constexpr size_t hw=512*512;
struct Asset { const char* path; uint64_t bytes; const char* digest; bool git_blob; };
constexpr Asset assets[] = {
#include "jeveration_assets.inc"
};
#include "jeveration_conditional_assets.inc"
#include "jeveration_dense_assets.inc"
std::mutex gpu_admission; // This engine's instances only, not other Sight engines.
struct CancelException {};
void check(const Cancelled& cancel) { if(cancel && cancel()) throw CancelException{}; }
template<class T> bool finite(const std::vector<T>& v) {
    return std::all_of(v.begin(),v.end(),[](T x){return std::isfinite(x);});
}
template<size_t Count> void verify_assets(const fs::path& root,const Asset (&manifest)[Count],const Cancelled& cancel={}) {
    for(const auto& a: manifest) {
        check(cancel);
        auto path=root/a.path;
        if(!fs::is_regular_file(path)||fs::file_size(path)!=a.bytes)
            throw std::runtime_error(std::string("Missing or wrong-size asset: ")+a.path);
        std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
        if(!ctx||EVP_DigestInit_ex(ctx.get(),a.git_blob?EVP_sha1():EVP_sha256(),nullptr)!=1)
            throw std::runtime_error("Digest initialization failed");
        if(a.git_blob){
            auto prefix="blob "+std::to_string(a.bytes);
            prefix.push_back('\0');
            if(EVP_DigestUpdate(ctx.get(),prefix.data(),prefix.size())!=1)throw std::runtime_error("Digest failed");
        }
        std::ifstream f(path,std::ios::binary);
        std::array<char,64*1024> chunk{};
        uint64_t bytes=0;
        while(f.read(chunk.data(),chunk.size())||f.gcount()){
            check(cancel);
            bytes+=uint64_t(f.gcount());
            if(EVP_DigestUpdate(ctx.get(),chunk.data(),size_t(f.gcount()))!=1)throw std::runtime_error("Digest failed");
        }
        if(!f.eof()||bytes!=a.bytes)throw std::runtime_error("Asset read failed");
        unsigned char digest[EVP_MAX_MD_SIZE];unsigned len=0;
        if(EVP_DigestFinal_ex(ctx.get(),digest,&len)!=1)throw std::runtime_error("Digest failed");
        std::ostringstream hex;
        for(unsigned i=0;i<len;i++)hex<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(digest[i]);
        if(hex.str()!=a.digest)throw std::runtime_error(std::string("Asset digest mismatch: ")+a.path);
    }
}
template<size_t Count> std::string first_size_issue(const fs::path& root,const Asset (&manifest)[Count],const char* label){
    for(const auto& a:manifest){
        std::error_code ec;
        const auto path=root/a.path;
        if(!fs::is_regular_file(path,ec))return std::string(label)+": missing file "+a.path;
        if(fs::file_size(path,ec)!=a.bytes||ec)return std::string(label)+": wrong file size "+a.path;
    }
    return {};
}
void verify(const fs::path& root,const Cancelled& cancel={}) {verify_assets(root,assets,cancel);}
template<class T> Ort::Value tensor(std::vector<T>& v,std::initializer_list<int64_t> dims){
    auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    return Ort::Value::CreateTensor<T>(mem,v.data(),v.size(),dims.begin(),dims.size());
}
template<class... T> std::vector<Ort::Value> inputs(T&&... values){
    std::vector<Ort::Value> r;r.reserve(sizeof...(T));(r.emplace_back(std::forward<T>(values)),...);return r;
}
std::vector<float> run(Ort::Env& env,const fs::path& model,const std::string& graph,
    std::initializer_list<const char*> names,std::vector<Ort::Value> in,const char* output,size_t count,const Cancelled& cancel){
    check(cancel);
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(2);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.DisableMemPattern();
    OrtCUDAProviderOptions cuda{};
    cuda.device_id=0;cuda.gpu_mem_limit=4ULL*1024*1024*1024;
    cuda.arena_extend_strategy=1;cuda.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;cuda.do_copy_in_default_stream=1;
    opts.AppendExecutionProvider_CUDA(cuda);
    Ort::Session session(env,(model/graph).c_str(),opts);
    check(cancel);
    auto out=session.Run(Ort::RunOptions{nullptr},names.begin(),in.data(),in.size(),&output,1);
    check(cancel);
    auto info=out[0].GetTensorTypeAndShapeInfo();
    if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||info.GetElementCount()!=count)
        throw std::runtime_error("Unexpected output: "+graph);
    const auto* ptr=out[0].GetTensorData<float>();
    std::vector<float> result(ptr,ptr+count);
    if(!finite(result))throw std::runtime_error("Nonfinite output: "+graph);
    return result; // session destroyed before next graph
}
}
std::string model_files_issue(const std::filesystem::path& base,const ModelRoots& roots,SetupMode mode){
    if(base.empty())return "Choose the base model folder";
    if(auto issue=first_size_issue(base,assets,"base model");!issue.empty())return issue;
    if(mode==SetupMode::conditional){
        if(auto issue=first_size_issue(roots.edit.backbone,extended_assets,"conditional backbone");!issue.empty())return issue;
        if(auto issue=first_size_issue(roots.edit.vision,vision_assets,"conditional vision");!issue.empty())return issue;
        return first_size_issue(roots.edit.decoder,source_decoder_assets,"conditional decoder");
    }
    if(mode==SetupMode::dense){
        if(auto issue=first_size_issue(roots.dense.backbone,dense_backbone_assets,"dense backbone");!issue.empty())return issue;
        if(auto issue=first_size_issue(roots.dense.vision,vision_assets,"dense vision");!issue.empty())return issue;
        return first_size_issue(roots.dense.heads,dense_head_assets,"dense heads");
    }
    return {};
}
bool validate(const Inputs& x){
    auto ids=[](const auto& v,int64_t limit){return std::all_of(v.begin(),v.end(),[limit](auto id){return id>=0&&id<limit;});};
    return !x.prompt_ids.empty()&&x.prompt_ids.size()<=512&&ids(x.prompt_ids,248070)&&
        x.state.size()==N*D&&finite(x.state)&&std::isfinite(x.t)&&x.t>=0&&x.t<=1&&
        x.noise.size()==N*K&&finite(x.noise)&&x.clip_ids.size()==C&&ids(x.clip_ids,49408);
}
struct NativeEngine::Impl {
    mutable std::mutex mutex;
    fs::path model;
    std::string error;
};
NativeEngine::NativeEngine():impl_(std::make_unique<Impl>()){}
NativeEngine::~NativeEngine()=default;
bool NativeEngine::initialize(const fs::path& directory,Cancelled cancel){
    std::lock_guard lock(impl_->mutex);
    impl_->model.clear();impl_->error.clear();
    try{
        auto root=fs::canonical(directory);
        verify(root,cancel);
        auto providers=Ort::GetAvailableProviders();
        if(std::find(providers.begin(),providers.end(),"CUDAExecutionProvider")==providers.end())
            throw std::runtime_error("CUDA provider unavailable");
        impl_->model=std::move(root);return true;
    }catch(const CancelException&){impl_->error="Cancelled";return false;}
    catch(const std::exception& e){impl_->error=e.what();return false;}
}
void NativeEngine::shutdown(){std::lock_guard lock(impl_->mutex);impl_->model.clear();}
std::string NativeEngine::last_error()const{std::lock_guard lock(impl_->mutex);return impl_->error;}
Result NativeEngine::generate(const Inputs& x,Cancelled cancel,Progress progress){
    return run_job(&x,nullptr,0,std::move(cancel),std::move(progress));
}
Result NativeEngine::generate_prompt(const std::string& prompt,uint32_t seed,Cancelled cancel,Progress progress){
    return run_job(nullptr,&prompt,seed,std::move(cancel),std::move(progress));
}
Result NativeEngine::generate_edit(const EditRequest& edit,uint32_t seed,Cancelled cancel,Progress progress){
    return run_job(nullptr,nullptr,seed,std::move(cancel),std::move(progress),&edit);
}
Result NativeEngine::run_job(const Inputs* input,const std::string* prompt,uint32_t seed,Cancelled cancel,Progress progress,const EditRequest* edit){
    std::unique_lock own(impl_->mutex,std::try_to_lock);
    if(!own.owns_lock())return {Status::busy,{},{},"Engine busy"};
    if(impl_->model.empty()||(input&&!validate(*input)))return {Status::error,{},{},"Uninitialized engine or invalid input"};
    std::unique_lock admission(gpu_admission,std::try_to_lock);
    if(!admission.owns_lock())return {Status::busy,{},{},"Jeveration GPU busy"};
    try{
        check(cancel);
        if(edit&&!valid_edit_task(edit->task))throw std::runtime_error("Unsupported conditional task");
        if(edit&&(edit->source_rgb.size()!=3*hw||edit->assets.backbone.empty()||edit->assets.vision.empty()||edit->assets.decoder.empty()))
            throw std::runtime_error("Edit requires qualified asset roots and 512x512 RGB");
        lll_gpu_init::Lease shared;
        const auto admission_status=shared.try_acquire();
        if(admission_status!=lll_gpu_init::Admission::acquired)
            return {admission_status==lll_gpu_init::Admission::busy?Status::busy:Status::error,{},{},lll_gpu_init::error(admission_status)};
        // Re-verify the immutable local checkpoint before reading graphs.
        verify(impl_->model,cancel);
        Inputs prepared;
        fs::path backbone,vision_root,decoder_root;
        if(edit){
            backbone=fs::canonical(edit->assets.backbone);
            vision_root=fs::canonical(edit->assets.vision);
            decoder_root=fs::canonical(edit->assets.decoder);
            verify_assets(backbone,extended_assets,cancel);
            verify_assets(vision_root,vision_assets,cancel);
            verify_assets(decoder_root,source_decoder_assets,cancel);
            prepared=prepare_verified_edit(impl_->model,edit->instruction,edit->decoder_text,seed);
        }
        if(prompt)prepared=prepare_verified_prompt(impl_->model,*prompt,seed);
        const auto& x=input?*input:prepared;
        if(!validate(x))throw std::runtime_error("Invalid prepared inputs");
        if(!edit&&x.prompt_ids.size()>=4&&x.prompt_ids[0]==248045&&x.prompt_ids[1]==846&&x.prompt_ids[2]==198&&x.prompt_ids[3]==248053)
            throw std::runtime_error("Source prompt requires the conditional pipeline");
        check(cancel);
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"sight-jeveration");
        int completed=0;
        auto stage_at=[&](const fs::path& root,const std::string& graph,std::initializer_list<const char*> names,
            std::vector<Ort::Value> in,const char* output,size_t count){
            auto result=run(env,root,graph,names,std::move(in),output,count,cancel);
            if(progress)progress(++completed,edit?14:13);
            check(cancel);
            return result;
        };
        auto stage=[&](const std::string& graph,std::initializer_list<const char*> names,std::vector<Ort::Value> in,const char* output,size_t count){
            return stage_at(impl_->model,graph,names,std::move(in),output,count);
        };
        std::vector<float> vision;
        std::vector<uint8_t> gray;
        if(edit&&edit->task==EditTask::colorize)gray=condition_source_rgb(edit->task,edit->source_rgb);
        if(edit){
            auto patches=patchify_rgb(gray.empty()?edit->source_rgb:gray);
            std::vector<int64_t> grid{1,32,32};
            vision=stage_at(vision_root,"vision_encoder_q4.onnx",{"pixel_values","image_grid_thw"},inputs(tensor(patches,{1024,1536}),tensor(grid,{1,3})),"image_features",256*H);
        }
        auto ids=x.prompt_ids;auto state=x.state;std::vector<float> t{x.t};auto clip=x.clip_ids;
        const int64_t L=ids.size();
        auto tail=stage("decision_embed_fp16.onnx",{"state","t"},inputs(tensor(state,{1,N,D}),tensor(t,{1})),"tail",N*H);
        auto hidden=stage("embed_tokens_q4f16.onnx",{"input_ids"},inputs(tensor(ids,{1,L})),"inputs_embeds",L*H);
        if(edit)hidden.insert(hidden.begin()+4*H,vision.begin(),vision.end());
        hidden.insert(hidden.end(),tail.begin(),tail.end());
        const int64_t length=L+N+(edit?256:0);std::vector<int64_t> pos(3*length);
        for(int axis=0;axis<3;axis++)for(int64_t i=0;i<length;i++){
            int64_t value=i;
            if(edit&&i>=4){
                if(i<260){auto cell=i-4;value=4+(axis==0?0:axis==1?cell/16:cell%16);}
                else value=20+i-260;
            }
            pos[axis*length+i]=value;
        }
        for(int i=0;i<8;i++)hidden=stage_at(edit?backbone:impl_->model,"backbone_int8/chunk_"+std::to_string(i)+".onnx",{"hidden_in","position_ids"},
            inputs(tensor(hidden,{1,length,H}),tensor(pos,{3,1,length})),i==7?"hidden":"hidden_out",(i==7?N:length)*H);
        auto logits=stage("head_fp16.onnx",{"hidden","state","t"},inputs(tensor(hidden,{1,N,H}),tensor(state,{1,N,D}),tensor(t,{1})),"logits",N*K);
        std::vector<int64_t> codes(N);
        for(int64_t i=0;i<N;i++){
            double best=-std::numeric_limits<double>::infinity();
            for(int64_t k=0;k<K;k++){double v=double(logits[i*K+k])+double(x.noise[i*K+k]);if(v>best){best=v;codes[i]=k;}}
        }
        auto guidance=stage("clip_text_fp16.onnx",{"clip_ids"},inputs(tensor(clip,{1,C})),"text_guidance",C*768);
        std::vector<float> image;
        if(edit){
            const auto& pixels=gray.empty()?edit->source_rgb:gray;
            std::vector<float> source(3*hw);
            for(size_t i=0;i<hw;i++)for(size_t c=0;c<3;c++)source[c*hw+i]=float(pixels[3*i+c])/255.f;
            std::vector<int64_t> task{static_cast<int64_t>(edit->task)};
            image=stage_at(decoder_root,"source_decoder_fp16.onnx",{"codes","text_guidance","source","task"},inputs(tensor(codes,{1,N}),tensor(guidance,{1,C,768}),tensor(source,{1,3,512,512}),tensor(task,{1})),"image",3*hw);
        }else image=stage("decoder_fp16.onnx",{"codes","text_guidance"},inputs(tensor(codes,{1,N}),tensor(guidance,{1,C,768})),"image",3*hw);
        std::vector<uint8_t> rgb(image.size());
        for(size_t c=0;c<3;c++)for(size_t i=0;i<hw;i++)rgb[3*i+c]=uint8_t(std::round(double(std::clamp(image[c*hw+i],0.f,1.f))*255.));
        check(cancel);
        return {Status::success,std::move(rgb),std::move(codes),{}};
    }catch(const CancelException&){return {Status::cancelled,{},{},"Cancelled"};}
    catch(const std::exception& e){return {Status::error,{},{},e.what()};}
}
DenseResult NativeEngine::predict_dense(const DenseRequest& req,Cancelled cancel,Progress progress){
    auto error=[](Status status,std::string reason){return DenseResult{status,{},0,0,0,std::move(reason)};};
    std::unique_lock own(impl_->mutex,std::try_to_lock);
    if(!own.owns_lock())return error(Status::busy,"Engine busy");
    if(impl_->model.empty())return error(Status::error,"Uninitialized engine");
    std::unique_lock admission(gpu_admission,std::try_to_lock);
    if(!admission.owns_lock())return error(Status::busy,"Jeveration GPU busy");
    try{
        check(cancel);
        int channels=dense_channels(req.task);
        if(!dense_dimensions(req.width,req.height)||req.rgb.size()!=size_t(req.width)*req.height*3)
            throw std::runtime_error("Invalid dense source dimensions");
        lll_gpu_init::Lease shared;
        auto status=shared.try_acquire();
        if(status!=lll_gpu_init::Admission::acquired)return error(status==lll_gpu_init::Admission::busy?Status::busy:Status::error,lll_gpu_init::error(status));
        auto backbone=fs::canonical(req.assets.backbone),vision_root=fs::canonical(req.assets.vision),heads=fs::canonical(req.assets.heads);
        verify(impl_->model,cancel);
        verify_assets(backbone,dense_backbone_assets,cancel);
        verify_assets(vision_root,vision_assets,cancel);
        verify_assets(heads,dense_head_assets,cancel);
        auto ids=prepare_verified_dense(impl_->model,req.task);
        auto patches=dense_patchify(req.rgb,req.width,req.height);
        check(cancel);
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"sight-jeveration-dense");
        int completed=0;
        auto stage=[&](const fs::path& root,const std::string& graph,std::initializer_list<const char*> names,std::vector<Ort::Value> in,const char* output,size_t count){
            auto r=run(env,root,graph,names,std::move(in),output,count,cancel);
            if(progress)progress(++completed,12);check(cancel);return r;
        };
        constexpr int64_t Q=432;
        std::vector<int64_t> grid{1,36,48};
        auto vision=stage(vision_root,"vision_encoder_q4.onnx",{"pixel_values","image_grid_thw"},inputs(tensor(patches,{1728,1536}),tensor(grid,{1,3})),"image_features",Q*H);
        auto queries=stage(heads,"queries.onnx",{"vision"},inputs(tensor(vision,{1,Q,H})),"queries",Q*H);
        auto text=int64_t(ids.size()),length=text+2*Q;
        auto hidden=stage(impl_->model,"embed_tokens_q4f16.onnx",{"input_ids"},inputs(tensor(ids,{1,text})),"inputs_embeds",text*H);
        hidden.insert(hidden.begin()+4*H,vision.begin(),vision.end());
        hidden.insert(hidden.end(),queries.begin(),queries.end());
        auto pos=dense_positions(text);
        for(int i=0;i<8;i++)hidden=stage(backbone,"backbone_int8/chunk_"+std::to_string(i)+".onnx",{"hidden_in","position_ids"},inputs(tensor(hidden,{1,length,H}),tensor(pos,{3,1,length})),i==7?"hidden":"hidden_out",(i==7?Q:length)*H);
        auto windows=stage(heads,std::string(dense_name(req.task))+".onnx",{"hidden"},inputs(tensor(hidden,{1,Q,H})),"windows",Q*256*channels);
        auto values=convert_dense(req.task,assemble_dense(windows,channels,req.width,req.height),req.width,req.height);
        check(cancel);return {Status::success,std::move(values),req.width,req.height,req.task==DenseTask::normal?3:1,{}};
    }catch(const CancelException&){return error(Status::cancelled,"Cancelled");}
    catch(const std::exception& e){return error(Status::error,e.what());}
}
}
