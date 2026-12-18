#include "jeveration_prompt.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

extern "C" int32_t sight_jev_encode(const uint8_t*, size_t, const uint8_t*, size_t, bool, int64_t*, size_t);
namespace lll::engines::jeveration {
namespace {
constexpr size_t N=128,D=64,K=8192;
constexpr double pi=3.14159265358979323846;
// Adapted from Apache-2.0 linoyts/Jeveration-WebGPU, revision
// 58726ce39396d4ea1f3d516c62319e6c441cb7e3. Preserve browser seed semantics.
struct Rng {
    uint32_t a,b,c,d;
    explicit Rng(uint32_t seed) {
        uint32_t s=seed?seed:1;
        auto sm=[&]{
            s+=0x9e3779b9u;
            uint32_t z=(s^(s>>16))*0x85ebca6bu;
            z=(z^(z>>13))*0xc2b2ae35u;
            return z^(z>>16);
        };
        a=sm();b=sm();c=sm();d=sm();
    }
    static uint32_t rot(uint32_t x,unsigned k){return (x<<k)|(x>>(32-k));}
    uint32_t u32(){
        auto r=rot(b*5u,7)*9u,t=b<<9;
        c^=a;d^=b;b^=c;a^=d;c^=t;d=rot(d,11);return r;
    }
    double uniform(){return (double(u32())+.5)/4294967296.;}
    double normal(){const auto u=uniform(),v=uniform();return std::sqrt(-2*std::log(u))*std::cos(2*pi*v);}
};
std::vector<uint8_t> read_bytes(const std::filesystem::path& path,size_t cap) {
    auto size=std::filesystem::file_size(path);
    if(!size||size>cap)throw std::runtime_error("Invalid preprocessing asset size");
    std::vector<uint8_t> bytes(size);
    std::ifstream f(path,std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(bytes.data()),bytes.size()))throw std::runtime_error("Preprocessing asset read failed");
    return bytes;
}
std::vector<float> floats(const std::filesystem::path& path,size_t n) {
    auto b=read_bytes(path,n*4);
    if(b.size()!=n*4)throw std::runtime_error("Incorrect FP32 asset size");
    std::vector<float> v(n);
    for(size_t i=0;i<n;i++){
        uint32_t bits=uint32_t(b[i*4])|(uint32_t(b[i*4+1])<<8)|(uint32_t(b[i*4+2])<<16)|(uint32_t(b[i*4+3])<<24);
        static_assert(sizeof(float)==4);
        std::memcpy(&v[i],&bits,4);
        if(!std::isfinite(v[i]))throw std::runtime_error("Invalid FP32 asset");
    }
    return v;
}
}
static Inputs prepare(const std::filesystem::path& root,const std::string& prompt,uint32_t seed,const std::string* decoder_text){
    if(prompt.empty()||prompt.size()>8192||std::all_of(prompt.begin(),prompt.end(),[](char c){return c==' '||c=='\t'||c=='\r'||c=='\n';}))
        throw std::runtime_error("Prompt must contain 1–8192 UTF-8 bytes");
    auto encode=[&](bool clip,std::vector<int64_t>& ids,const std::string& text){
        auto model=read_bytes(root/"tokenizer"/(clip?"clip":"qwen")/"tokenizer.json",32*1024*1024);
        auto n=sight_jev_encode(model.data(),model.size(),reinterpret_cast<const uint8_t*>(text.data()),text.size(),clip,ids.data(),ids.size());
        if(n<0||size_t(n)>ids.size())throw std::runtime_error("Native tokenizer failed");
        if(!clip)ids.resize(n);
    };
    Inputs in;std::vector<int64_t> qwen(128);
    encode(false,qwen,prompt);
    if(decoder_text&&(decoder_text->empty()||decoder_text->size()>8192||
       std::all_of(decoder_text->begin(),decoder_text->end(),[](char c){return c==' '||c=='\t'||c=='\r'||c=='\n';})))
        throw std::runtime_error("Decoder text must contain 1–8192 UTF-8 bytes");
    if(decoder_text&&(qwen.empty()||qwen.size()>114))throw std::runtime_error("Instruction exceeds 114-token conditional budget");
    in.clip_ids.resize(77);encode(true,in.clip_ids,decoder_text?*decoder_text:prompt);
    // Exact constants from the pinned, verified prompt_template.json and sampling.json.
    in.prompt_ids=decoder_text?std::vector<int64_t>{248045,846,198,248053,248054}:std::vector<int64_t>{248045,846,198,30097,449,2099,25,220};
    in.prompt_ids.insert(in.prompt_ids.end(),qwen.begin(),qwen.end());
    const std::array<int64_t,9> tail{248046,198,248045,74455,198,248068,271,248069,271};
    in.prompt_ids.insert(in.prompt_ids.end(),tail.begin(),tail.end());
    auto book=floats(root/"assets/codebook_std.bin",K*D),mask=floats(root/"assets/mask_emb.bin",D);
    Rng rng(seed);std::array<bool,N> masked{};std::array<uint32_t,N> codes{};
    for(auto& m:masked)m=rng.uniform()<.6;
    for(auto& c:codes)c=rng.u32()%K;
    constexpr double sigma=.1;const auto a=std::sqrt(1-sigma*sigma);
    in.state.resize(N*D);size_t count=0;
    for(size_t i=0;i<N;i++){
        if(masked[i])count++;
        for(size_t j=0;j<D;j++)in.state[i*D+j]=float(a*(masked[i]?mask[j]:book[codes[i]*D+j])+sigma*rng.normal());
    }
    in.t=float(count)/N;in.noise.resize(N*K);
    for(auto& n:in.noise)n=float(-std::log(-std::log(rng.uniform())));
    return in;
}
Inputs prepare_verified_prompt(const std::filesystem::path& root,const std::string& prompt,uint32_t seed){
    return prepare(root,prompt,seed,nullptr);
}
Inputs prepare_verified_edit(const std::filesystem::path& root,const std::string& instruction,const std::string& decoder_text,uint32_t seed){
    return prepare(root,instruction,seed,&decoder_text);
}
std::vector<int64_t> prepare_verified_dense(const std::filesystem::path& root,DenseTask task){
    std::string text=dense_instruction(task);
    auto model=read_bytes(root/"tokenizer/qwen/tokenizer.json",32*1024*1024);
    std::vector<int64_t> body(128);
    auto n=sight_jev_encode(model.data(),model.size(),reinterpret_cast<const uint8_t*>(text.data()),text.size(),false,body.data(),body.size());
    if(n<=0||n>=128)throw std::runtime_error("Invalid dense instruction tokens");
    std::vector<int64_t> ids{248045,846,198,248053,248054};
    ids.insert(ids.end(),body.begin(),body.begin()+n);
    const std::array<int64_t,9> tail{248046,198,248045,74455,198,248068,271,248069,271};
    ids.insert(ids.end(),tail.begin(),tail.end());
    return ids;
}
std::vector<float> patchify_rgb(const std::vector<uint8_t>& rgb){
    if(rgb.size()!=512*512*3)throw std::runtime_error("Expected exactly 512x512 RGB");
    std::vector<float> out(1024*1536);size_t i=0;
    for(int r=0;r<32;r+=2)for(int c=0;c<32;c+=2)
        for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
            for(int channel=0;channel<3;channel++)for(int frame=0;frame<2;frame++)
                for(int y=0;y<16;y++)for(int x=0;x<16;x++)
                    out[i++]=float(rgb[((r+dy)*16+y)*512*3+((c+dx)*16+x)*3+channel])/127.5f-1.f;
    return out;
}
}
