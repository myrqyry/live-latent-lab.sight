#include "engines/jeveration_worker.hpp"
#include <chrono>
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace lll::engines::jeveration;
using namespace std::chrono_literals;
static void require(bool b,const char* message){if(!b)throw std::runtime_error(message);}
static void wait_idle(GeneratorWorker& w){
    const auto deadline=std::chrono::steady_clock::now()+5s;
    while(w.busy()&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(1ms);
    require(!w.busy(),"worker did not retire");
}
int main(){
    try{
        auto roots=resolve_model_roots("/local/bundle","/legacy/edit","/legacy/dense",true);
        require(roots.edit.backbone=="/local/bundle/conditional/backbone"&&roots.edit.vision=="/local/bundle/conditional/vision"&&roots.edit.decoder=="/local/bundle/conditional/decoder","bundle edit paths");
        require(roots.dense.backbone=="/local/bundle/dense/backbone"&&roots.dense.vision==roots.edit.vision&&roots.dense.heads=="/local/bundle/dense/heads","bundle dense paths");
        roots=resolve_model_roots("/local/base","/legacy/edit","/legacy/dense",false);
        require(roots.edit.vision=="/legacy/edit/vision"&&roots.dense.vision=="/legacy/dense/vision","manual layout changed");
        std::atomic<bool> entered{false},finish{false};
        GeneratorWorker worker([&](const Job& job,Cancelled cancel,Progress progress){
            entered=true;progress(1,13);
            while(!finish.load()&&!cancel())std::this_thread::sleep_for(1ms);
            if(job.prompt=="fail")return Result{Status::error,{},{},"fixture failure"};
            // Deliberately return success even after cancellation to exercise stale suppression.
            return Result{Status::success,std::vector<uint8_t>(512*512*3,uint8_t(job.seed)),{},{}};
        });
        require(!worker.submit({"","test",42}),"empty directory accepted");
        require(worker.submit({"/local","test",42}),"job not accepted");
        const auto deadline=std::chrono::steady_clock::now()+5s;
        while(!entered&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(1ms);
        require(entered,"worker never entered");
        require(!worker.submit({"/local","other",1}),"concurrent submit accepted");
        worker.cancel();wait_idle(worker);
        require(worker.take_image().empty(),"cancelled image published");
        finish=true;
        require(worker.submit({"/local","test",7}),"retry not accepted");
        wait_idle(worker);
        auto pixels=worker.take_image();require(pixels.size()==512*512*4&&pixels.front()==7&&pixels[3]==255,"retry image missing");
        require(worker.take_image().empty(),"image delivered twice");
        require(worker.submit({"/local","fail",1}),"failure job not accepted");
        wait_idle(worker);require(worker.take_image().empty(),"failed image published");
        require(worker.status().find("fixture failure")!=std::string::npos,"failure status missing");
        auto make_map=[](DenseTask task){
            DenseResult map{Status::success,{0,12},2,1,1,{}};
            return DensePublication{task,std::move(map)};
        };
        auto surface=make_map(DenseTask::seg);
        prepare_dense_surface(surface,{12,34,56,78,90,123});
        require(surface.photo_rgba==std::vector<uint8_t>({12,34,56,255,78,90,123,255}),"original RGB not preserved");
        require(surface.map.values==std::vector<float>({0,12})&&surface.normal_rgba.empty(),"scalar map changed");
        DensePublication normals{DenseTask::normal,{Status::success,{1,0,0,0,0,-1},2,1,3,{}}};
        prepare_dense_surface(normals,{12,34,56,78,90,123});
        require(normals.normal_rgba==std::vector<float>({1,0,0,1,0,0,-1,1}),"normal float packing");
        bool bad_surface=false;try{prepare_dense_surface(surface,{0});}catch(...){bad_surface=true;}
        require(bad_surface,"mismatched source accepted");
        auto preview=dense_preview(make_map(DenseTask::seg));
        require(preview.size()==512*512*3&&preview[0]==0,"letterbox");
        auto top=(128*512)*3;
        require(preview[top]==230&&preview[top+1]==159&&preview[top+768]==110,"class palette and aspect");
        auto depth=dense_preview({DenseTask::depth,{Status::success,{1,5},2,1,1,{}}});
        require(depth[top]==255&&depth[top+768]==0,"near white depth");
        bool invalid=false;try{dense_preview({DenseTask::seg,{Status::success,{13},1,1,1,{}}});}catch(...){invalid=true;}
        require(invalid,"invalid class accepted");
        std::atomic<bool> dense_finish{true};
        GeneratorWorker dense_worker([&](const Job& job,Cancelled cancel,Progress){
            while(!dense_finish&&!cancel())std::this_thread::sleep_for(1ms);
            Result r{Status::success,std::vector<uint8_t>(512*512*3,42),{},{}};
            if(job.dense)r.dense=std::make_shared<const DensePublication>(make_map(job.dense->task));
            if(job.prompt=="fail")r.status=Status::error;
            return r;
        });
        Job job{"/local","",42};job.dense=DenseRequest{};
        require(dense_worker.submit(job),"dense promptless job rejected");wait_idle(dense_worker);
        auto map=dense_worker.latest_dense();require(map&&map->map.values==std::vector<float>({0,12}),"typed result missing");
        std::shared_ptr<const DensePublication> snapshot;
        uint64_t sequence=0;
        require(dense_worker.try_dense_snapshot(snapshot,sequence)&&snapshot==map&&sequence==1,"initial snapshot");
        require(!dense_worker.take_image().empty(),"preview missing");
        dense_finish=false;require(dense_worker.submit(job),"second dense submit rejected");dense_worker.cancel();wait_idle(dense_worker);
        require(dense_worker.latest_dense()==map&&dense_worker.take_image().empty(),"cancelled map replaced");
        dense_finish=true;job.prompt="fail";require(dense_worker.submit(job),"failure submit");wait_idle(dense_worker);
        require(dense_worker.latest_dense()==map&&dense_worker.take_image().empty(),"failed map replaced");
        require(dense_worker.try_dense_snapshot(snapshot,sequence)&&snapshot==map&&sequence==1,"failed map sequence changed");
        std::ostringstream bytes(std::ios::binary);
        write_dense_npy(bytes,*map,{});
        auto encoded=bytes.str();
        require(encoded.substr(0,8)==std::string("\x93NUMPY\x01\x00",8),"NPY magic");
        unsigned header=uint8_t(encoded[8])+256u*uint8_t(encoded[9]);
        require((10+header)%64==0&&encoded.size()==10+header+8,"NPY layout");
        require(encoded.substr(10,header).find("'shape': (1, 2)")!=std::string::npos,"NPY scalar shape");
        require(encoded.substr(10+header)==std::string("\0\0\0\0\0\0\x40\x41",8),"NPY little endian");
        std::ostringstream nbytes(std::ios::binary);write_dense_npy(nbytes,normals,{});
        require(nbytes.str().find("'shape': (1, 2, 3)")!=std::string::npos,"NPY XYZ shape");
        auto temp=std::filesystem::temp_directory_path()/("sight-npy-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(std::filesystem::create_directory(temp),"test temp directory");
        struct Cleanup{std::filesystem::path p;~Cleanup(){std::error_code e;std::filesystem::remove_all(p,e);}} cleanup{temp};
        auto dest=temp/"map.npy";
        require(dense_worker.submit_export(dest),"export rejected");
        wait_idle(dense_worker);
        require(dense_worker.status().find("Map saved")!=std::string::npos,"export failed");
        std::ifstream nf(dest,std::ios::binary);std::string actual((std::istreambuf_iterator<char>(nf)),{});nf.close();
        require(actual==encoded,"export contents differ");
        require(dense_worker.try_dense_snapshot(snapshot,sequence)&&snapshot==map&&sequence==1,"export changed publication");
        require(dense_worker.take_image().empty(),"export changed image");
        require(dense_worker.submit_export(dest),"existing path export not queued");
        wait_idle(dense_worker);
        require(dense_worker.status().find("Export failed")!=std::string::npos,"overwriting accepted");
        std::ifstream rf(dest,std::ios::binary);require(std::string((std::istreambuf_iterator<char>(rf)),{})==encoded,"existing file changed");rf.close();
        bool aborted=false;try{save_dense_npy(temp/"cancel.npy",*map,[]{return true;});}catch(...){aborted=true;}
        require(aborted&&!std::filesystem::exists(temp/"cancel.npy"),"cancel published file");
        unsigned checkpoints=0;aborted=false;
        try{save_dense_npy(temp/"mid-write.npy",*map,[&]{return ++checkpoints==4;});}catch(const ExportCancelled&){aborted=true;}
        require(aborted&&checkpoints==4&&!std::filesystem::exists(temp/"mid-write.npy"),"mid-write cancel published file");
        DensePublication invalid_depth{DenseTask::depth,{Status::success,{0,1},2,1,1,{}}};
        bool rejected=false;try{save_dense_npy(temp/"invalid.npy",invalid_depth,{});}catch(...){rejected=true;}
        require(rejected&&!std::filesystem::exists(temp/"invalid.npy"),"invalid depth exported");

        require(std::distance(std::filesystem::directory_iterator(temp),std::filesystem::directory_iterator{})==1,"temporary export leaked");
        require(dense_worker.submit({"/local","test",42}),"text retry rejected");wait_idle(dense_worker);
        require(!dense_worker.latest_dense(),"generation retained stale typed result");
        require(!dense_worker.submit_export(temp/"no-map.npy"),"export without map accepted");
        require(dense_worker.try_dense_snapshot(snapshot,sequence)&&!snapshot&&sequence==2,"generation did not invalidate map");
        std::cout<<"Worker contract passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
