#pragma once
// Synapse Relay v1 native client. Call only from a worker lane.
// Exact certificate pin is checked before the pairing token is sent.
#include <openssl/bio.h>
#include <openssl/ssl.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/crypto.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <map>
#include <optional>
#include <set>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#endif

namespace synapse_relay {
using Bytes=std::vector<uint8_t>;
using Digest=std::array<uint8_t,32>;
constexpr uint32_t magic=0x534e5231, maxSide=512, maxBody=44+3*maxSide*maxSide;
inline unsigned decimal(std::string_view s,unsigned maximum){
    unsigned n=0;auto result=std::from_chars(s.data(),s.data()+s.size(),n);
    if(s.empty()||result.ec!=std::errc()||result.ptr!=s.data()+s.size()||n>maximum)throw std::runtime_error("Invalid pairing numeric field");
    return n;
}
inline Digest hexDigest(std::string_view s){
    if(s.size()!=64)throw std::runtime_error("Invalid pairing digest length");
    auto nibble=[](char c)->int{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;if(c>='A'&&c<='F')return c-'A'+10;return -1;};
    Digest out{};
    for(size_t i=0;i<out.size();++i){int a=nibble(s[i*2]),b=nibble(s[i*2+1]);if(a<0||b<0)throw std::runtime_error("Invalid pairing digest");out[i]=uint8_t(a*16+b);}
    return out;
}
inline bool privateAddress(std::string_view address){
    std::array<unsigned,4> n{};size_t begin=0;
    try{for(size_t i=0;i<4;i++){size_t end=address.find('.',begin);if((i==3)!=(end==std::string_view::npos))return false;auto part=address.substr(begin,end==std::string_view::npos?end:end-begin);if(part.size()>1&&part.front()=='0')return false;n[i]=decimal(part,255);begin=end+1;}}catch(...){return false;}
    return n[0]==127||n[0]==10||(n[0]==172&&n[1]>=16&&n[1]<=31)||(n[0]==192&&n[1]==168)||(n[0]==100&&n[1]>=64&&n[1]<=127);
}
struct Pairing{
    std::string host;uint16_t port=0;Digest pin{},key{};
    ~Pairing(){OPENSSL_cleanse(key.data(),key.size());}
    static Pairing parse(std::string_view line){
        while(!line.empty()&&(line.back()=='\n'||line.back()=='\r'))line.remove_suffix(1);
        std::array<std::string_view,5> parts{};size_t begin=0;
        for(size_t i=0;i<parts.size();++i){size_t end=line.find(':',begin);if((i==parts.size()-1)!=(end==std::string_view::npos))throw std::runtime_error("Invalid pairing code");parts[i]=line.substr(begin,end==std::string_view::npos?end:end-begin);begin=end+1;}
        if(parts[0]!="SNR1"||!privateAddress(parts[1]))throw std::runtime_error("Pairing must use a private IPv4 address");
        Pairing p;p.host=std::string(parts[1]);p.port=uint16_t(decimal(parts[2],65535));if(!p.port)throw std::runtime_error("Invalid pairing port");
        p.pin=hexDigest(parts[3]);p.key=hexDigest(parts[4]);return p;
    }
    static Pairing load(const std::filesystem::path& path){
#ifndef _WIN32
        struct stat st{};if(stat(path.c_str(),&st)!=0||!S_ISREG(st.st_mode)||(st.st_mode&0077))throw std::runtime_error("Pairing file must be private (chmod 600)");
#endif
        std::ifstream in(path,std::ios::binary|std::ios::ate);
        if(!in||in.tellg()<=0||in.tellg()>256)throw std::runtime_error("Pairing file unavailable or invalid");
        std::string text(size_t(in.tellg()),'\0');in.seekg(0);in.read(text.data(),static_cast<std::streamsize>(text.size()));
        try{auto p=parse(text);OPENSSL_cleanse(text.data(),text.size());return p;}catch(...){OPENSSL_cleanse(text.data(),text.size());throw;}
    }
};
inline Digest modelDigest(const std::filesystem::path& file){
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if(!in||in.tellg()<=0||in.tellg()>8*1024*1024)throw std::runtime_error("Relay edge model must be a local ONNX file up to 8 MiB");
    in.seekg(0);
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!ctx||EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)throw std::runtime_error("Model digest unavailable");
    std::array<char,16384> buffer{};
    while(in){in.read(buffer.data(),buffer.size());auto n=in.gcount();if(n&&EVP_DigestUpdate(ctx.get(),buffer.data(),size_t(n))!=1)throw std::runtime_error("Model digest failed");}
    if(!in.eof())throw std::runtime_error("Model read failed");
    Digest result{};unsigned n=0;if(EVP_DigestFinal_ex(ctx.get(),result.data(),&n)!=1||n!=32)throw std::runtime_error("Model digest failed");return result;
}
inline void append32(Bytes& b,uint32_t n){for(int s=24;s>=0;s-=8)b.push_back(uint8_t(n>>s));}
inline void append64(Bytes& b,uint64_t n){for(int s=56;s>=0;s-=8)b.push_back(uint8_t(n>>s));}
inline uint32_t read32(const uint8_t*p){uint32_t n=0;for(int i=0;i<4;i++)n=(n<<8)|p[i];return n;}
inline uint64_t read64(const uint8_t*p){uint64_t n=0;for(int i=0;i<8;i++)n=(n<<8)|p[i];return n;}
#ifndef _WIN32
// A failed peer must not terminate OBS through SIGPIPE. Mask only this worker call.
struct SigpipeGuard{
    sigset_t signal{},old{},before{};bool active=false;
    SigpipeGuard(){sigemptyset(&signal);sigaddset(&signal,SIGPIPE);sigpending(&before);active=pthread_sigmask(SIG_BLOCK,&signal,&old)==0;}
    ~SigpipeGuard(){if(!active)return;sigset_t pending{};if(!sigismember(&old,SIGPIPE)&&!sigismember(&before,SIGPIPE)&&sigpending(&pending)==0&&sigismember(&pending,SIGPIPE)){int value=0;sigwait(&signal,&value);}pthread_sigmask(SIG_SETMASK,&old,nullptr);}
};
#endif
struct Capability {
    std::string task,provider;
    Digest model_sha256{};
    uint32_t max_side=0;
};
struct DiscoveryInfo {
    uint32_t protocol=0,thermal=0,worker_count=1;
    uint64_t completed=0;
    bool local_transport=false,tensor_v2=false;
    std::vector<Capability> capabilities;
    bool hasCapability(std::string_view task,const Digest& digest)const{
        return std::any_of(capabilities.begin(),capabilities.end(),[&](const Capability& c){return c.task==task&&c.model_sha256==digest;});
    }
};
namespace detail {
// Small bounded reader for the discovery schema, no external JSON dependency.
// Unknown fields are still syntax checked; duplicate object keys are rejected.
class JsonReader{
    std::string_view source_;size_t pos_=0;unsigned nodes_=0;
    [[noreturn]] static void bad(){throw std::runtime_error("Invalid relay discovery JSON");}
    void ws(){while(pos_<source_.size()&&(source_[pos_]==' '||source_[pos_]=='\t'||source_[pos_]=='\n'||source_[pos_]=='\r'))++pos_;}
    char peek(){ws();if(pos_==source_.size())bad();return source_[pos_];}
    bool take(char c){ws();if(pos_<source_.size()&&source_[pos_]==c){++pos_;return true;}return false;}
    void expect(char c){if(!take(c))bad();}
    void node(unsigned depth){if(++nodes_>256||depth>8)bad();}
    static int hex(char c){if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;if(c>='A'&&c<='F')return c-'A'+10;bad();}
    bool digit(){return pos_<source_.size()&&source_[pos_]>='0'&&source_[pos_]<='9';}
    std::string_view number(){
        ws();size_t start=pos_;if(pos_<source_.size()&&source_[pos_]=='-')++pos_;
        if(!digit())bad();
        if(source_[pos_]=='0')++pos_;else while(digit())++pos_;
        if(pos_<source_.size()&&source_[pos_]=='.'){++pos_;if(!digit())bad();while(digit())++pos_;}
        if(pos_<source_.size()&&(source_[pos_]=='e'||source_[pos_]=='E')){
            ++pos_;if(pos_<source_.size()&&(source_[pos_]=='+'||source_[pos_]=='-'))++pos_;if(!digit())bad();while(digit())++pos_;
        }
        return source_.substr(start,pos_-start);
    }
    void literal(std::string_view word){ws();if(source_.substr(pos_,word.size())!=word)bad();pos_+=word.size();}
public:
    explicit JsonReader(std::string_view source):source_(source){if(source.empty()||source.size()>4096)bad();}
    std::string string(){
        expect('"');std::string out;
        while(pos_<source_.size()){
            unsigned char c=static_cast<unsigned char>(source_[pos_++]);
            if(c=='"')return out;
            if(c<32||c>=128)bad(); // gateway emits bounded ASCII JSON
            if(c!='\\'){out.push_back(char(c));continue;}
            if(pos_==source_.size())bad();
            char esc=source_[pos_++];
            switch(esc){
                case '"':case '\\':case '/':out.push_back(esc);break;
                case 'b':out.push_back('\b');break;case 'f':out.push_back('\f');break;
                case 'n':out.push_back('\n');break;case 'r':out.push_back('\r');break;case 't':out.push_back('\t');break;
                case 'u':{
                    if(source_.size()-pos_<4)bad();
                    unsigned value=0;for(int i=0;i<4;++i)value=value*16+unsigned(hex(source_[pos_++]));
                    if(value>127)bad(); // discovery task and provider names are ASCII
                    out.push_back(char(value));break;
                }
                default:bad();
            }
        }
        bad();
    }
    uint64_t integer(uint64_t max){
        auto n=number();uint64_t value=0;auto r=std::from_chars(n.data(),n.data()+n.size(),value);
        if(r.ec!=std::errc()||r.ptr!=n.data()+n.size()||value>max)bad();
        return value;
    }
    template<class F>void object(F visitor,unsigned depth=0){
        node(depth);expect('{');std::set<std::string> names;if(take('}'))return;
        do{auto key=string();if(!names.insert(key).second||names.size()>64)bad();expect(':');visitor(key,depth+1);}
        while(take(','));expect('}');
    }
    template<class F>void array(F visitor,unsigned depth=0){
        node(depth);expect('[');if(take(']'))return;
        unsigned count=0;do{if(++count>64)bad();visitor(depth+1);}while(take(','));expect(']');
    }
    void skip(unsigned depth){
        node(depth);char c=peek();
        if(c=='{')object([&](const auto&,unsigned d){skip(d);},depth);
        else if(c=='[')array([&](unsigned d){skip(d);},depth);
        else if(c=='"')string();
        else if(c=='t')literal("true");
        else if(c=='f')literal("false");
        else if(c=='n')literal("null");
        else number();
    }
    void finish(){ws();if(pos_!=source_.size())bad();}
};
inline bool printable(const std::string& s,size_t max){
    return !s.empty()&&s.size()<=max&&std::all_of(s.begin(),s.end(),[](unsigned char c){return c>=32&&c<=126;});
}
inline bool capField(JsonReader& reader,Capability& cap,unsigned& fields,const std::string& key){
    if(key=="task"){cap.task=reader.string();fields|=1;}
    else if(key=="provider"){cap.provider=reader.string();fields|=2;}
    else if(key=="model_sha256"){cap.model_sha256=hexDigest(reader.string());fields|=4;}
    else if(key=="max_side"){cap.max_side=uint32_t(reader.integer(maxSide));fields|=8;}
    else return false;
    return true;
}
inline void validateCap(const Capability& cap,unsigned fields){
    if(fields!=15||!printable(cap.task,64)||!printable(cap.provider,64)||cap.max_side<8||cap.max_side%8)
        throw std::runtime_error("Invalid relay capability");
}
}
inline DiscoveryInfo parseDiscovery(std::string_view json){
    DiscoveryInfo info;Capability primary;unsigned primaryFields=0,fields=0;bool hasCaps=false;
    detail::JsonReader reader(json);
    reader.object([&](const std::string& key,unsigned depth){
        if(detail::capField(reader,primary,primaryFields,key))return;
        if(key=="protocol"){info.protocol=uint32_t(reader.integer(1));fields|=1;}
        else if(key=="thermal"){info.thermal=uint32_t(reader.integer(6));fields|=2;}
        else if(key=="completed"){info.completed=reader.integer(UINT64_C(9223372036854775807));fields|=4;}
        else if(key=="worker_count"){info.worker_count=uint32_t(reader.integer(4));if(!info.worker_count)throw std::runtime_error("Invalid relay worker count");}
        else if(key=="local_transport")info.local_transport=reader.integer(1)==1;
        else if(key=="tensor_v2")info.tensor_v2=reader.integer(1)==1;
        else if(key=="capabilities"){
            hasCaps=true;
            reader.array([&](unsigned d){
                if(info.capabilities.size()>=8)throw std::runtime_error("Too many relay capabilities");
                Capability cap;unsigned seen=0;
                reader.object([&](const std::string& k,unsigned child){
                    if(!detail::capField(reader,cap,seen,k))reader.skip(child);
                },d);
                detail::validateCap(cap,seen);
                if(info.hasCapability(cap.task,cap.model_sha256))throw std::runtime_error("Duplicate relay capability");
                info.capabilities.push_back(std::move(cap));
            },depth);
        }else reader.skip(depth);
    });
    reader.finish();detail::validateCap(primary,primaryFields);
    if(fields!=7||info.protocol!=1)throw std::runtime_error("Missing relay discovery fields");
    if(!hasCaps)info.capabilities.push_back(primary);
    else if(!info.hasCapability(primary.task,primary.model_sha256))throw std::runtime_error("Missing primary relay capability");
    return info;
}
constexpr size_t maxTensorBody=maxBody+256;
enum class TensorType:uint8_t { U8=0,I16=1,I32=2,F16=3,F32=4,UTF8=5 };
struct Tensor {
    TensorType dtype=TensorType::U8;
    std::vector<uint32_t> shape;
    Bytes data;
};
struct TensorResponse {
    uint64_t inference_us=0;
    std::vector<Tensor> tensors;
};
inline bool validUtf8(const Bytes& data){
    size_t i=0;
    while(i<data.size()){
        uint8_t c=data[i++];if(c<128)continue;
        unsigned n=0;uint32_t value=0,min=0;
        if(c>=0xc2&&c<=0xdf){n=1;value=c&31;min=0x80;}
        else if(c>=0xe0&&c<=0xef){n=2;value=c&15;min=0x800;}
        else if(c>=0xf0&&c<=0xf4){n=3;value=c&7;min=0x10000;}
        else return false;
        if(data.size()-i<n)return false;
        while(n--){uint8_t b=data[i++];if((b&0xc0)!=0x80)return false;value=(value<<6)|(b&63);}
        if(value<min||value>0x10ffff||(value>=0xd800&&value<=0xdfff))return false;
    }
    return true;
}
inline size_t tensorBytes(TensorType dtype,const std::vector<uint32_t>& shape){
    constexpr std::array<size_t,6> widths={1,2,4,2,4,1};
    unsigned type=static_cast<unsigned>(dtype);
    if(type>=widths.size()||shape.empty()||shape.size()>4||(dtype==TensorType::UTF8&&shape.size()!=1))throw std::runtime_error("Invalid typed tensor rank or dtype");
    size_t count=widths[type];
    for(auto dim:shape){if(!dim||dim>maxTensorBody/count)throw std::runtime_error("Invalid typed tensor dimensions");count*=dim;}
    return count;
}
inline void validateTensor(const Tensor& t){
    if(tensorBytes(t.dtype,t.shape)!=t.data.size()||(t.dtype==TensorType::UTF8&&!validUtf8(t.data)))throw std::runtime_error("Invalid typed tensor data");
}
inline void appendTensors(Bytes& body,const std::vector<Tensor>& tensors){
    if(tensors.empty()||tensors.size()>4)throw std::runtime_error("Invalid tensor count");
    body.push_back(uint8_t(tensors.size()));
    for(const Tensor& t:tensors){
        validateTensor(t);
        if(body.size()+2+4*t.shape.size()+4+t.data.size()>maxTensorBody-4)throw std::runtime_error("Typed request oversized");
        body.push_back(uint8_t(t.dtype));body.push_back(uint8_t(t.shape.size()));
        for(auto dim:t.shape)append32(body,dim);
        append32(body,uint32_t(t.data.size()));body.insert(body.end(),t.data.begin(),t.data.end());
    }
}
inline bool tensorIdentifier(std::string_view s,size_t maximum){
    return !s.empty()&&s.size()<=maximum&&std::all_of(s.begin(),s.end(),[](unsigned char c){return c>=33&&c<=126;});
}
// Request payload without the four-byte remaining deadline; Client writes
// the deadline after the TLS connection is ready, before the task metadata.
inline Bytes encodeTensorRequest(std::string_view task,const Digest& model,const std::map<std::string,int32_t>& params,const std::vector<Tensor>& tensors){
    if(!tensorIdentifier(task,64)||params.size()>8)throw std::runtime_error("Invalid typed task or parameters");
    Bytes body{0,uint8_t(task.size())};body.insert(body.end(),task.begin(),task.end());body.insert(body.end(),model.begin(),model.end());
    body.push_back(uint8_t(params.size()));
    for(const auto& p:params){
        if(!tensorIdentifier(p.first,32))throw std::runtime_error("Invalid typed parameter");
        body.push_back(uint8_t(p.first.size()));body.insert(body.end(),p.first.begin(),p.first.end());append32(body,uint32_t(p.second));
    }
    appendTensors(body,tensors);return body;
}
inline TensorResponse decodeTensorResponse(const Bytes& body){
    if(body.size()<9||body.size()>maxTensorBody)throw std::runtime_error("Invalid typed response length");
    size_t pos=0;
    auto need=[&](size_t n){if(n>body.size()-pos)throw std::runtime_error("Truncated typed response");};
    auto byte=[&](){need(1);return body[pos++];};
    auto word=[&](){need(4);auto v=read32(body.data()+pos);pos+=4;return v;};
    TensorResponse response;response.inference_us=read64(body.data());pos=8;
    auto count=byte();if(count<1||count>4)throw std::runtime_error("Invalid tensor count");
    for(unsigned i=0;i<count;++i){
        Tensor t;t.dtype=TensorType(byte());auto rank=byte();if(rank<1||rank>4)throw std::runtime_error("Invalid tensor rank");
        for(unsigned n=0;n<rank;++n)t.shape.push_back(word());
        auto size=word();if(size!=tensorBytes(t.dtype,t.shape))throw std::runtime_error("Invalid tensor length");
        need(size);t.data.assign(body.begin()+pos,body.begin()+pos+size);pos+=size;validateTensor(t);
        response.tensors.push_back(std::move(t));
    }
    if(pos!=body.size())throw std::runtime_error("Trailing typed tensor data");
    return response;
}

inline Bytes encodeTypedEdge(std::string_view task,const uint8_t* rgb,size_t count,uint32_t w,uint32_t h,uint32_t steps,const Digest& model){
    const bool teed=task=="sight.teed.rgb8.v1",pidi=task=="sight.pidinet.rgb8.v1";
    if(!rgb||(!teed&&!pidi)||w<8||h<8||w>maxSide||h>maxSide||w%8||h%8||steps>(teed?10u:1u)||count!=size_t(w)*h*3)throw std::runtime_error("Invalid typed edge request");
    Bytes body;body.reserve(count+96);body.push_back(0);body.push_back(uint8_t(task.size()));body.insert(body.end(),task.begin(),task.end());body.insert(body.end(),model.begin(),model.end());
    body.push_back(1);body.push_back(5);body.insert(body.end(),{'s','t','e','p','s'});append32(body,steps);
    body.push_back(1);body.push_back(0);body.push_back(3);append32(body,h);append32(body,w);append32(body,3);append32(body,uint32_t(count));body.insert(body.end(),rgb,rgb+count);
    return body;
}
inline uint64_t decodeTypedEdge(const Bytes& reply,uint32_t w,uint32_t h,Bytes& gray){
    if(w<8||h<8||w>maxSide||h>maxSide||w%8||h%8||reply.size()!=23+size_t(w)*h||reply[8]!=1||reply[9]!=0||reply[10]!=2||read32(reply.data()+11)!=h||read32(reply.data()+15)!=w||read32(reply.data()+19)!=w*h)
        throw std::runtime_error("Invalid typed edge result");
    uint64_t us=read64(reply.data());Bytes candidate(reply.begin()+23,reply.end());gray.swap(candidate);return us;
}

class Client{
    using Clock=std::chrono::steady_clock;
    Pairing pairing_;std::chrono::milliseconds timeout_;
    std::function<bool()> cancelled_;
    std::unique_ptr<SSL_CTX,decltype(&SSL_CTX_free)> ctx_{nullptr,SSL_CTX_free};
    mutable std::unique_ptr<BIO,decltype(&BIO_free_all)> connection_{nullptr,BIO_free_all};
    mutable bool persistent_=false,tensor_v2_=false;
    mutable Clock::time_point last_used_{};

    void check(Clock::time_point deadline)const{
        if(cancelled_&&cancelled_())throw std::runtime_error("Relay request superseded");
        if(Clock::now()>=deadline)throw std::runtime_error("Relay request timed out");
    }
    void pause(Clock::time_point deadline)const{check(deadline);std::this_thread::sleep_for(std::chrono::milliseconds(2));}
    void transfer(BIO*bio,uint8_t*data,size_t n,bool writing,Clock::time_point deadline)const{
        size_t offset=0;
        while(offset<n){check(deadline);size_t done=0;int ok=writing?BIO_write_ex(bio,data+offset,n-offset,&done):BIO_read_ex(bio,data+offset,n-offset,&done);
            if(ok==1&&done){offset+=done;continue;}if(!BIO_should_retry(bio))throw std::runtime_error("Relay connection closed");pause(deadline);}
    }
    Bytes request(uint32_t op,const Bytes& body)const{
        if(body.size()>(op==4?maxBody+252:maxBody))throw std::runtime_error("Relay request oversized");
#ifndef _WIN32
        SigpipeGuard no_signal;
#endif
        auto deadline=Clock::now()+timeout_;
        // Only reuse connections after a trusted discovery response explicitly
        // advertises the extension. Close before the gateway's 15 s idle cap.
        if(connection_&&Clock::now()-last_used_>=std::chrono::seconds(12))connection_.reset();
        if(connection_){
            uint8_t unexpected=0;size_t n=0;
            if(BIO_read_ex(connection_.get(),&unexpected,1,&n)==1||!BIO_should_retry(connection_.get()))connection_.reset();
        }
        if(!connection_){
            persistent_=false;tensor_v2_=false; // A restarted gateway may be an older version.
            std::unique_ptr<BIO,decltype(&BIO_free_all)> bio(BIO_new_ssl_connect(ctx_.get()),BIO_free_all);
            if(!bio)throw std::runtime_error("Relay connect unavailable");
            std::string endpoint=pairing_.host+":"+std::to_string(pairing_.port);
            BIO* transport=BIO_find_type(bio.get(),BIO_TYPE_CONNECT);
            if(!transport||BIO_set_conn_hostname(bio.get(),endpoint.c_str())!=1||BIO_set_nbio(transport,1)!=1)throw std::runtime_error("Relay connect setup failed");
            while(BIO_do_connect(bio.get())<=0){if(!BIO_should_retry(bio.get()))throw std::runtime_error("Relay connection failed");pause(deadline);}
            while(BIO_do_handshake(bio.get())<=0){if(!BIO_should_retry(bio.get()))throw std::runtime_error("Relay TLS handshake failed");pause(deadline);}
            SSL* ssl=nullptr;BIO_get_ssl(bio.get(),&ssl);
            std::unique_ptr<X509,decltype(&X509_free)> cert(ssl?SSL_get_peer_certificate(ssl):nullptr,X509_free);
            Digest actual{};unsigned n=0;
            if(!cert||X509_digest(cert.get(),EVP_sha256(),actual.data(),&n)!=1||n!=32||CRYPTO_memcmp(actual.data(),pairing_.pin.data(),32)!=0)throw std::runtime_error("Relay certificate pin mismatch; re-pair");
            connection_=std::move(bio);
        }
        // Once any request bytes may have been transmitted there is no replay.
        // A cancelled, timed-out or malformed transaction destroys the stream.
        auto bio=std::move(connection_);
        const bool extended=persistent_&&(op==2||op==3);
        if(op==4&&!tensor_v2_)throw std::runtime_error("Typed relay transport is not negotiated");
        Bytes deadline_field;
        if(extended||op==4){
            check(deadline);
            auto remaining=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-Clock::now()).count();
            append32(deadline_field,uint32_t(std::max<int64_t>(1,remaining)));
        }
        uint64_t seq=0;if(RAND_bytes(reinterpret_cast<uint8_t*>(&seq),sizeof(seq))!=1)throw std::runtime_error("Relay request identity unavailable");
        Bytes header;header.reserve(52);append32(header,magic);append32(header,extended?op|0x80000000u:op);append64(header,seq);append32(header,uint32_t(body.size()+deadline_field.size()));header.insert(header.end(),pairing_.key.begin(),pairing_.key.end());
        try{transfer(bio.get(),header.data(),header.size(),true,deadline);}catch(...){OPENSSL_cleanse(header.data(),header.size());throw;}
        OPENSSL_cleanse(header.data(),header.size());
        if(extended||op==4)transfer(bio.get(),deadline_field.data(),deadline_field.size(),true,deadline);
        if(!body.empty())transfer(bio.get(),const_cast<uint8_t*>(body.data()),body.size(),true,deadline);
        std::array<uint8_t,20> reply{};transfer(bio.get(),reply.data(),reply.size(),false,deadline);
        uint32_t status=read32(reply.data()+4),size=read32(reply.data()+16);
        const uint32_t limit=status==0?(op==4?maxBody+256:((op==2||op==3)?16+maxSide*maxSide:4096)):4096;
        if(read32(reply.data())!=magic||read64(reply.data()+8)!=seq||size>limit)throw std::runtime_error("Invalid relay response envelope");
        Bytes output(size);if(size)transfer(bio.get(),output.data(),output.size(),false,deadline);
        check(deadline);
        if(status)throw std::runtime_error("Relay rejected request (status "+std::to_string(status)+")");
        if(op==1){
            auto discovery=parseDiscovery(std::string_view(reinterpret_cast<const char*>(output.data()),output.size()));
            persistent_=discovery.local_transport;tensor_v2_=discovery.tensor_v2&&persistent_;
        }
        if(persistent_){connection_=std::move(bio);last_used_=Clock::now();}
        return output;
    }
public:
    Client(Pairing pairing,std::chrono::milliseconds timeout=std::chrono::milliseconds(1500),std::function<bool()> cancelled={}):pairing_(std::move(pairing)),timeout_(timeout),cancelled_(std::move(cancelled)){
        if(timeout_.count()<50||timeout_.count()>15000)throw std::runtime_error("Invalid relay timeout");
        ctx_.reset(SSL_CTX_new(TLS_client_method()));
        if(!ctx_||SSL_CTX_set_min_proto_version(ctx_.get(),TLS1_2_VERSION)!=1)throw std::runtime_error("TLS unavailable");
        SSL_CTX_set_verify(ctx_.get(),SSL_VERIFY_NONE,nullptr);
    }
    std::string discover()const{auto b=request(1,{});return std::string(b.begin(),b.end());}
    DiscoveryInfo discoverInfo()const{return parseDiscovery(discover());}
    TensorResponse tensor(std::string_view task,const Digest& model,const std::map<std::string,int32_t>& params,const std::vector<Tensor>& tensors)const{
        auto body=encodeTensorRequest(task,model,params,tensors);
        if(!connection_||!tensor_v2_||Clock::now()-last_used_>=std::chrono::seconds(12)){
            auto info=discoverInfo();if(!info.tensor_v2||!info.hasCapability(task,model))throw std::runtime_error("Typed task/model unavailable");
        }
        return decodeTensorResponse(request(4,body));
    }
    uint64_t typedEdge(std::string_view task,const uint8_t* rgb,size_t count,uint32_t w,uint32_t h,uint32_t steps,const Digest& model,Bytes& gray)const{
        auto body=encodeTypedEdge(task,rgb,count,w,h,steps,model);
        if(!connection_||!tensor_v2_||Clock::now()-last_used_>=std::chrono::seconds(12)){
            auto info=discoverInfo();if(!info.tensor_v2||!info.hasCapability(task,model))throw std::runtime_error("Typed task/model unavailable");
        }
        return decodeTypedEdge(request(4,body),w,h,gray);
    }
    uint64_t edge(uint32_t op,const uint8_t*rgb,size_t count,uint32_t w,uint32_t h,uint32_t steps,const Digest& model,Bytes&gray)const{
        if(!rgb||w<8||h<8||w>maxSide||h>maxSide||w%8||h%8||(op!=2&&op!=3)||steps>(op==2?10:1)||count!=size_t(w)*h*3)throw std::runtime_error("Invalid mobile edge frame");
        Bytes body;body.reserve(44+count);append32(body,w);append32(body,h);append32(body,steps);body.insert(body.end(),model.begin(),model.end());body.insert(body.end(),rgb,rgb+count);
        auto reply=request(op,body);
        if(reply.size()!=16+size_t(w)*h||read32(reply.data())!=w||read32(reply.data()+4)!=h)throw std::runtime_error("Invalid mobile edge result");
        uint64_t us=read64(reply.data()+8);Bytes candidate(reply.begin()+16,reply.end());gray.swap(candidate);return us;
    }
    uint64_t teed(const uint8_t*rgb,size_t count,uint32_t w,uint32_t h,uint32_t steps,const Digest& model,Bytes&gray)const{return edge(2,rgb,count,w,h,steps,model,gray);}
    uint64_t pidinet(const uint8_t*rgb,size_t count,uint32_t w,uint32_t h,bool safe,const Digest& model,Bytes&gray)const{return edge(3,rgb,count,w,h,safe?1:0,model,gray);}
};

// Latest-frame-wins worker. The input is moved, never allocated by the lane
// to copy a frame. Render/audio callers use try-lock only, and never perform
// network I/O or join the worker. A pending replacement cancels an older job.
struct EdgeJob {
    uint32_t op=2,w=0,h=0,steps=0;Digest model{};Bytes rgb;
};
struct EdgeResult {
    uint64_t generation=0,inference_us=0;Bytes gray;std::string error;
};
class LatestFrameLane {
    using Clock=std::chrono::steady_clock;
public:
    using Processor=std::function<EdgeResult(const EdgeJob&,const std::function<bool()>&)>;
private:
    struct Pending{EdgeJob job;uint64_t generation;Clock::time_point submitted;};
    struct Completed{EdgeResult result;Clock::time_point submitted;};
    Processor process_;
    std::chrono::milliseconds max_age_;
    std::mutex lock_;std::condition_variable cv_;
    std::optional<Pending> pending_;std::optional<Completed> result_;
    std::atomic<bool> stopped_{false};std::atomic<uint64_t> generation_{0};
    std::thread worker_;
    std::chrono::milliseconds failure_backoff_{500};
    bool valid(const EdgeJob& j)const{
        return (j.op==2||j.op==3)&&j.w>=8&&j.h>=8&&j.w<=maxSide&&j.h<=maxSide&&j.w%8==0&&j.h%8==0&&j.steps<=(j.op==2?10u:1u)&&j.rgb.size()==size_t(j.w)*j.h*3;
    }
    void run(){
        auto retry=Clock::time_point{};
        for(;;){
            Pending job;
            {
                std::unique_lock<std::mutex> guard(lock_);
                cv_.wait(guard,[&]{return stopped_.load()||pending_.has_value();});
                if(stopped_.load())return;
                if(Clock::now()<retry){
                    cv_.wait_until(guard,retry,[&]{return stopped_.load();});
                    if(stopped_.load())return;
                }
                job=std::move(*pending_);pending_.reset();
            }
            auto cancelled=[&]{return stopped_.load()||generation_.load()!=job.generation||Clock::now()-job.submitted>max_age_;};
            if(cancelled())continue;
            EdgeResult result;
            try{
                result=process_(job.job,cancelled);
                if(result.error.empty()&&result.gray.size()!=size_t(job.job.w)*job.job.h)
                    throw std::runtime_error("Unexpected worker output shape");
            }catch(const std::exception& e){result=EdgeResult{};result.error=e.what();}
            catch(...){result=EdgeResult{};result.error="Mobile inference failed";}
            if(cancelled())continue;
            if(!result.error.empty()){retry=Clock::now()+failure_backoff_;result.gray.clear();}
            result.generation=job.generation;
            {
                std::lock_guard<std::mutex> guard(lock_);
                if(!cancelled())result_=Completed{std::move(result),job.submitted};
            }
        }
    }
public:
    explicit LatestFrameLane(Processor processor,std::chrono::milliseconds max_age=std::chrono::milliseconds(3000))
        :process_(std::move(processor)),max_age_(max_age){
        if(!process_||max_age_.count()<50||max_age_.count()>15000)throw std::runtime_error("Invalid worker lane configuration");
        worker_=std::thread([this]{run();});
    }
    ~LatestFrameLane(){stop();}
    LatestFrameLane(const LatestFrameLane&)=delete;
    LatestFrameLane& operator=(const LatestFrameLane&)=delete;
    bool trySubmit(EdgeJob&& job){
        if(stopped_.load()||!valid(job))return false;
        std::unique_lock<std::mutex> guard(lock_,std::try_to_lock);
        if(!guard||stopped_.load())return false;
        auto generation=++generation_;
        pending_=Pending{std::move(job),generation,Clock::now()};
        cv_.notify_one();return true;
    }
    bool pollResult(EdgeResult& output){
        std::unique_lock<std::mutex> guard(lock_,std::try_to_lock);
        if(!guard||!result_||stopped_.load())return false;
        if(result_->result.generation!=generation_.load()||Clock::now()-result_->submitted>max_age_){result_.reset();return false;}
        output=std::move(result_->result);result_.reset();return true;
    }
    // Must be called by serialized control/teardown, not the render callback.
    void stop(){stopped_.store(true);cv_.notify_all();if(worker_.joinable())worker_.join();std::lock_guard<std::mutex> guard(lock_);pending_.reset();result_.reset();}
};

class RelayEdgeLane{
    struct Session {
        Pairing pairing;std::chrono::milliseconds timeout;bool typed;
        std::function<bool()> cancelled;std::unique_ptr<Client> client;
        EdgeResult process(const EdgeJob& job,const std::function<bool()>& cancel){
            struct Clear {std::function<bool()>& f;~Clear(){f={};}} clear{cancelled};
            cancelled=cancel;
            if(!client){
                client=std::make_unique<Client>(pairing,timeout,[this]{return cancelled&&cancelled();});
                try{auto info=client->discoverInfo();
                    if(!info.hasCapability(job.op==2?"sight.teed.rgb8.v1":"sight.pidinet.rgb8.v1",job.model))throw std::runtime_error("Mobile task/model unavailable");
                }catch(...){client.reset();throw;}
            }
            EdgeResult result;
            try{
                if(typed)result.inference_us=client->typedEdge(job.op==2?"sight.teed.rgb8.v1":"sight.pidinet.rgb8.v1",job.rgb.data(),job.rgb.size(),job.w,job.h,job.steps,job.model,result.gray);
                else result.inference_us=client->edge(job.op,job.rgb.data(),job.rgb.size(),job.w,job.h,job.steps,job.model,result.gray);
            }catch(...){client.reset();throw;}
            return result;
        }
    };
    std::shared_ptr<Session> session_;
    LatestFrameLane lane_;
public:
    RelayEdgeLane(Pairing pairing,std::chrono::milliseconds timeout=std::chrono::milliseconds(2000),bool typed=false)
        :session_(std::make_shared<Session>(Session{std::move(pairing),timeout,typed,{},{}})),
         lane_([s=session_](const EdgeJob& job,const std::function<bool()>& cancel){return s->process(job,cancel);}){}
    bool trySubmit(EdgeJob&& job){return lane_.trySubmit(std::move(job));}
    bool pollResult(EdgeResult& result){return lane_.pollResult(result);}
    void stop(){lane_.stop();session_->client.reset();}
};

} // namespace synapse_relay
