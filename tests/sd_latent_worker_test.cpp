#include "core/sd_latent_client.hpp"
#include "core/sd_latent_stream.hpp"
#include <cassert>
#include <iostream>
#include <cstring>
using namespace sight::sdlatent;
using namespace sight::sdwire;
int main(int argc,char**argv){
 if(argc==3&&std::string_view(argv[1])=="decode"){
    Request r{};auto read_all=[](void*p,size_t n){auto*b=static_cast<uint8_t*>(p);while(n){auto k=read(0,b,n);if(k<=0)return false;b+=k;n-=size_t(k);}return true;};
    if(!read_all(&r,sizeof(r))||!valid(r,Role::decode,1))return 2;
    std::vector<uint8_t> payload(r.payload);if(!read_all(payload.data(),payload.size()))return 2;
    Reply bad{magic,r.role,r.sequence,r.width,r.height,UINT32_MAX};
    return write(1,&bad,sizeof(bad))==sizeof(bad)?0:2;
 }
 if(argc!=6)return 2;
 Client enc,dec,gen;
 auto no=[](){return false;};
 assert(enc.start(argv[1],argv[2],Role::encode));
 assert(dec.start(argv[1],argv[2],Role::decode));
 assert(gen.start(argv[1],argv[2],Role::denoise,argv[3]));
 constexpr uint32_t w=256,h=192;
 std::vector<uint8_t> rgb(w*h*3);
 for(unsigned y=0;y<h;y++)for(unsigned x=0;x<w;x++){auto i=(y*w+x)*3;rgb[i]=x;rgb[i+1]=y;rgb[i+2]=((x/16+y/16)%2)*220;}
 std::vector<float> z,q,edited;
 std::vector<uint8_t> image,reconstruction;
 assert(enc.encode(w,h,rgb,z,15000,no)&&z.size()==3072);
 assert(enc.encode(w,h,rgb,q,15000,no)&&q==z);
 assert(dec.decode(w,h,z,image,15000,no)&&image.size()==rgb.size());
 assert(dec.decode(w,h,z,reconstruction,15000,no)&&image==reconstruction);
 // Publish actual encoder-worker output, process using the Rust ABI,
 // and reconstruct from the independent decoder worker.
 Identity id;
 auto hex=[](const char* text,auto&dst){
    if(strlen(text)!=64)return false;
    auto nib=[](char c){return c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:-1;};
    for(size_t i=0;i<dst.size();i++){int a=nib(text[2*i]),b=nib(text[2*i+1]);if(a<0||b<0)return false;dst[i]=uint8_t(a*16+b);}
    return true;
 };
 assert(hex(argv[4],id.model)&&hex(argv[5],id.vae));
 Registry registry;auto a=registry.publish("source",id),b=registry.publish("edited",id);
 auto input=registry.subscribe("source",id),fast=registry.subscribe("edited",id),slow=registry.subscribe("edited",id);
 assert(a&&b&&input&&fast&&slow&&a->push(1,1,w/8,h/8,100,z));
 auto snap=input->poll();assert(snap.frame);
 std::vector<float> transformed(z.size());
 assert(sight_sd_latent_process_v1(snap.frame->meta,snap.frame->values.data(),z.size(),{},nullptr,0,
    {1,1,1,0,0,1},transformed.data(),transformed.size()));
 assert(b->push(1,1,w/8,h/8,100,transformed));
 auto f=fast->poll(),s=slow->poll();assert(f.frame&&f.frame==s.frame);
 assert(dec.decode(w,h,f.frame->values,reconstruction,15000,no)&&reconstruction!=image);
 for(unsigned i=2;i<=4;i++)assert(b->push(1,i,w/8,h/8,100+i,transformed));
 assert(slow->poll().skipped);
 enc.close();
 assert(dec.decode(w,h,z,reconstruction,15000,no)&&image==reconstruction);
 assert(gen.denoise(w,h,z,"colorful geometric landscape",42,.35f,1,q,30000,no)&&q!=z);
 std::vector<float> repeat;
 assert(gen.denoise(w,h,z,"colorful geometric landscape",42,.35f,1,repeat,15000,no)&&repeat==q);
#ifdef SIGHT_HAVE_SD_LATENT_TRANSITIONS
 std::vector<float> prompt_mix,noise_mix,both,again;
 assert(gen.denoise_transition(w,h,z,"colorful geometric landscape",42,.35f,1,"ocean coast",.5f,84,0,prompt_mix,15000,no)&&prompt_mix!=q);
 assert(gen.denoise_transition(w,h,z,"colorful geometric landscape",42,.35f,1,"",0,84,.5f,noise_mix,15000,no)&&noise_mix!=q&&noise_mix!=prompt_mix);
 assert(gen.denoise_transition(w,h,z,"colorful geometric landscape",42,.35f,1,"ocean coast",.5f,84,.5f,both,15000,no)&&both!=noise_mix&&both!=prompt_mix);
 assert(gen.denoise_transition(w,h,z,"colorful geometric landscape",42,.35f,1,"ocean coast",.5f,84,.5f,again,15000,no)&&again==both);
 assert(gen.denoise(w,h,z,"colorful geometric landscape",42,.35f,1,again,15000,no)&&again==q);
 assert(!gen.denoise_transition(w,h,z,"colorful geometric landscape",42,.35f,1,"ocean coast",1,84,.5f,again,15000,no)&&again.empty()&&!gen.active());
 assert(gen.start(argv[1],argv[2],Role::denoise,argv[3]));
 std::cout<<"SD_LATENT_TRANSITION_PASS=1 prompt=1 noise=1 combined=1 repeat=1 restored=1 invalid=1"<<std::endl;
#endif
 edited=z;std::fill_n(edited.begin(),768,0);
 assert(edited==transformed);
 assert(gen.denoise(w,h,transformed,"colorful geometric landscape",42,.35f,1,repeat,15000,no)&&repeat!=q);
 assert(dec.decode(w,h,q,reconstruction,15000,no)&&image!=reconstruction);
 assert(gen.denoise(w,h,q,"colorful geometric landscape",42,.35f,1,repeat,15000,no));
 auto child=gen.pid();auto yes=[](){return true;};
 assert(!gen.denoise(w,h,z,"test",42,.35f,1,repeat,15000,yes)&&!gen.active()&&repeat.empty());
 assert(kill(child,0)==-1&&errno==ESRCH);
 edited[0]=NAN;
 assert(!dec.decode(w,h,edited,reconstruction,15000,no)&&!dec.active()&&reconstruction.empty());
 assert(dec.start(argv[1],argv[2],Role::decode)&&dec.decode(w,h,z,reconstruction,15000,no)&&reconstruction==image);
 // Force an invalid wire header independently of the validating client.
 sight::nr::Process bad;assert(bad.start({argv[1],"decode",argv[2]}));
 Request r{};r.magic=magic;r.role=uint32_t(Role::decode);r.sequence=1;r.width=w;r.height=h;r.payload=UINT32_MAX;
 std::vector<uint8_t> bytes(sizeof(r)),response;memcpy(bytes.data(),&r,sizeof(r));
 assert(!bad.exchange(bytes,response,3000,no,sizeof(Reply)));bad.close();
 // Role and shape validation are fail-closed on the actual server.
 for(auto invalid:{0u,1u,2u}){
    sight::nr::Process malformed;assert(malformed.start({argv[1],"decode",argv[2]}));
    Request request;request.role=uint32_t(Role::decode);request.sequence=1;request.width=w;request.height=h;request.payload=latent_bytes(w,h);
    if(invalid==0)request.role=uint32_t(Role::encode);
    if(invalid==1)request.width=63;
    if(invalid==2)request.sequence=2;
    std::vector<uint8_t> raw(sizeof(request));memcpy(raw.data(),&request,sizeof(request));
    assert(!malformed.exchange(raw,response,3000,no,sizeof(Reply)));malformed.close();
 }
#ifdef SIGHT_HAVE_SD_LATENT_TRANSITIONS
 // Bypass the client and reject malformed extended requests before model
 // allocation, including nonfinite mix, oversized prompt and wrong role.
 for(unsigned invalid=0;invalid<3;++invalid){
    sight::nr::Process malformed;assert(malformed.start({argv[1],"denoise",argv[2],argv[3]}));
    Request request;request.magic=transition_magic;request.role=uint32_t(Role::denoise);
    request.sequence=1;request.width=w;request.height=h;request.payload=latent_bytes(w,h);
    request.strength=std::bit_cast<uint32_t>(.35f);request.steps=1;request.seed_lo=42;
    Transition extension;extension.seed_lo=84;extension.noise_mix=std::bit_cast<uint32_t>(.5f);
    if(invalid==0)extension.noise_mix=std::bit_cast<uint32_t>(std::numeric_limits<float>::quiet_NaN());
    if(invalid==1)extension.prompt=max_prompt+1;
    if(invalid==2)request.role=uint32_t(Role::decode);
    std::vector<uint8_t> raw(sizeof(request)+request.payload+sizeof(extension));
    memcpy(raw.data(),&request,sizeof(request));
    memcpy(raw.data()+sizeof(request),z.data(),request.payload);
    memcpy(raw.data()+sizeof(request)+request.payload,&extension,sizeof(extension));
    assert(!malformed.exchange(raw,response,3000,no,sizeof(Reply)));malformed.close();
 }
 std::cout<<"SD_LATENT_TRANSITION_MALFORMED_PASS=1"<<std::endl;
#endif
 // Simulate an invalid worker reply at the exact socket boundary
 // without pretending this is neural inference.
 {
    // Self executable, special test mode used as a fake worker.
    Client badreply;
    assert(badreply.start("/proc/self/exe",argv[2],Role::decode));
    assert(!badreply.decode(w,h,z,reconstruction,3000,no)&&!badreply.active()&&reconstruction.empty());
 }
 // A cold request cancellation must also tear down the worker.
 assert(gen.start(argv[1],argv[2],Role::denoise,argv[3]));
 auto start=std::chrono::steady_clock::now();
 auto cancel=[&]{return std::chrono::steady_clock::now()-start>std::chrono::milliseconds(30);};
 assert(!gen.denoise(w,h,z,"test",42,.35f,1,repeat,15000,cancel)&&!gen.active()&&repeat.empty());
 std::cout<<"SD_WORKER_PASS=1 encode=1 decode=1 denoise=1 chained=1 cancel=1 restart=1 malformed=1 stream_rust=1\n";
}
