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
class Client{
    using Clock=std::chrono::steady_clock;
    Pairing pairing_;std::chrono::milliseconds timeout_;
    std::function<bool()> cancelled_;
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
        if(body.size()>maxBody)throw std::runtime_error("Relay request oversized");
#ifndef _WIN32
        SigpipeGuard no_signal;
#endif
        auto deadline=Clock::now()+timeout_;
        std::unique_ptr<SSL_CTX,decltype(&SSL_CTX_free)> ctx(SSL_CTX_new(TLS_client_method()),SSL_CTX_free);
        if(!ctx||SSL_CTX_set_min_proto_version(ctx.get(),TLS1_2_VERSION)!=1)throw std::runtime_error("TLS unavailable");
        // Explicit owner-paired certificate is the trust root. Never send a key
        // before comparing the actual certificate's DER SHA-256.
        SSL_CTX_set_verify(ctx.get(),SSL_VERIFY_NONE,nullptr);
        std::unique_ptr<BIO,decltype(&BIO_free_all)> bio(BIO_new_ssl_connect(ctx.get()),BIO_free_all);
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
        uint64_t seq=0;if(RAND_bytes(reinterpret_cast<uint8_t*>(&seq),sizeof(seq))!=1)throw std::runtime_error("Relay request identity unavailable");
        Bytes header;header.reserve(52);append32(header,magic);append32(header,op);append64(header,seq);append32(header,uint32_t(body.size()));header.insert(header.end(),pairing_.key.begin(),pairing_.key.end());
        try{transfer(bio.get(),header.data(),header.size(),true,deadline);}catch(...){OPENSSL_cleanse(header.data(),header.size());throw;}
        OPENSSL_cleanse(header.data(),header.size());
        if(!body.empty())transfer(bio.get(),const_cast<uint8_t*>(body.data()),body.size(),true,deadline);
        std::array<uint8_t,20> reply{};transfer(bio.get(),reply.data(),reply.size(),false,deadline);
        uint32_t status=read32(reply.data()+4),size=read32(reply.data()+16);
        const uint32_t limit=(op==2||op==3)&&status==0?16+maxSide*maxSide:4096;
        if(read32(reply.data())!=magic||read64(reply.data()+8)!=seq||size>limit)throw std::runtime_error("Invalid relay response envelope");
        Bytes output(size);if(size)transfer(bio.get(),output.data(),output.size(),false,deadline);
        if(status)throw std::runtime_error("Relay rejected request (status "+std::to_string(status)+")");
        return output;
    }
public:
    Client(Pairing pairing,std::chrono::milliseconds timeout=std::chrono::milliseconds(1500),std::function<bool()> cancelled={}):pairing_(std::move(pairing)),timeout_(timeout),cancelled_(std::move(cancelled)){
        if(timeout_.count()<50||timeout_.count()>15000)throw std::runtime_error("Invalid relay timeout");
    }
    std::string discover()const{auto b=request(1,{});return std::string(b.begin(),b.end());}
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
} // namespace synapse_relay
