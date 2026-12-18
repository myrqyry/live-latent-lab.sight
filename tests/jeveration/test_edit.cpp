#include "engines/jeveration_native.hpp"
#include "engines/jeveration_prompt.hpp"
#include "engines/jeveration_worker.hpp"
#include "engines/jeveration_image_io.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <cmath>
using namespace lll::engines::jeveration;
using namespace std::chrono_literals;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class T> std::vector<T> read(const std::filesystem::path& p,size_t n){
    std::vector<T> v(n);std::ifstream f(p,std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T)))&&f.peek()==-1,"bad fixture");return v;
}
int main(int argc,char** argv){
 try{
    require(argc==2,"provide qualification cache root");
    std::filesystem::path root=argv[1];
    auto model=root/"687b4fe9993ade3525b54056708406152333bd27";
    auto dec=root/"source-decoder.F6YVJF";
    EditRequest edit;
    edit.assets={root/"extend-probe.zrkGOu/extended-copy",root/"vision-probe.A6qY1H",dec};
    edit.source_rgb=read<uint8_t>(dec/"cabin.rgb",512*512*3);
    edit.decoder_text="Convert this image into a clean modern anime illustration, keep the same composition.";
    edit.instruction="Edit the image: "+edit.decoder_text;
    require(read_source_rgb(root/"first-image-42.png")==edit.source_rgb,"real PNG decode differs");
    bool invalid_file=false;try{read_source_rgb(dec/"cabin.rgb");}catch(const std::exception&){invalid_file=true;}
    require(invalid_file,"invalid image file accepted");
    auto patches=patchify_rgb(edit.source_rgb);
    require(patches==read<float>(root/"vision-probe.A6qY1H/cabin-patches.bin",1024*1536),"patchification mismatch");
    std::string too_long;for(int i=0;i<160;i++)too_long+="a ";
    bool rejected=false;try{prepare_verified_edit(model,too_long,edit.decoder_text,42);}catch(const std::exception&){rejected=true;}
    require(rejected,"oversize instruction accepted");
    auto in=prepare_verified_edit(model,edit.instruction,edit.decoder_text,42);
    std::ifstream f(root/"conditional-codes.M5Jpfa/anime.bin",std::ios::binary);
    uint32_t n;f.read(reinterpret_cast<char*>(&n),4);
    std::vector<int64_t> ids(n);f.read(reinterpret_cast<char*>(ids.data()),n*8);
    require(in.prompt_ids==ids,"conditional prompt IDs mismatch");
    require(in.clip_ids==read<int64_t>(dec/"anime-clip.bin",77),"decoder IDs mismatch");
    NativeEngine e;require(e.initialize(model),"initialization failed");
    auto bad=edit;bad.source_rgb.pop_back();
    require(e.generate_edit(bad,42).status==Status::error,"invalid image accepted");
    bad=edit;bad.assets.vision="/nonexistent-jeveration-vision";
    require(e.generate_edit(bad,42).status==Status::error,"missing asset accepted");
    int stages=0;bool cancelled=false;
    auto aborted=e.generate_edit(edit,42,[&]{return cancelled;},[&](int n,int total){require(total==14,"bad stage total");stages=n;cancelled=true;});
    require(aborted.status==Status::cancelled&&aborted.rgb.empty()&&stages==1,"cancelled conditional job published");
    auto expected=read<float>(dec/"native-anime/image.bin",512*512*3);
    auto codes=read<int64_t>(root/"conditional-codes.M5Jpfa/a/codes.bin",128);
    require(e.generate(in).status==Status::error,"conditional inputs reached plain decoder");
    auto result=e.generate_edit(edit,42,{},[&](int n,int total){require(total==14,"bad stage total");stages=n;});
    if(result.status!=Status::success)throw std::runtime_error(result.error);
    require(stages==14&&result.codes==codes&&result.rgb.size()==512*512*3,"conditional reference codes/stages mismatch");
    size_t changed=0;double error=0;
    for(size_t i=0;i<512*512;i++)for(size_t c=0;c<3;c++){
        auto want=uint8_t(std::round(double(std::clamp(expected[c*512*512+i],0.f,1.f))*255.));
        auto diff=std::abs(int(result.rgb[3*i+c])-int(want));changed+=diff!=0;error+=diff;
    }
    std::cout<<"EDIT_REFERENCE changed_channels="<<changed<<" mae="<<error/result.rgb.size()<<std::endl;
    require(error/result.rgb.size()<0.1,"native reference RGB mismatch");
    // Exercise the exact reusable worker dispatch, not just direct calls.
    NativeJobRunner runner;GeneratorWorker worker([&](const Job& job,Cancelled c,Progress p){return runner(job,std::move(c),std::move(p));});
    Job job{model.string(),edit.instruction,42,edit,root/"first-image-42.png"};
    job.edit->source_rgb.clear();
    require(worker.submit(job),"conditional worker rejected request");
    auto deadline=std::chrono::steady_clock::now()+120s;
    while(worker.busy()&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(20ms);
    require(!worker.busy(),"conditional worker did not retire");
    auto rgba=worker.take_image();
    if(rgba.size()!=512*512*4)throw std::runtime_error(worker.status());
    for(size_t i=0;i<512*512;i++)require(rgba[4*i+3]==255&&std::equal(result.rgb.begin()+3*i,result.rgb.begin()+3*i+3,rgba.begin()+4*i),"worker pixels differ");
    std::cout<<"EDIT_WORKER_EXACT=1"<<std::endl;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
