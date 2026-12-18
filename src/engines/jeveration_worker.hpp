#pragma once
#include "jeveration_native.hpp"
#include "jeveration_image_io.hpp"
#include "jeveration_dense_preview.hpp"
#include "jeveration_npy.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace lll::engines::jeveration {
struct Job {
    std::string directory, prompt;
    uint32_t seed=42;
    std::optional<EditRequest> edit;
    std::filesystem::path source_file;
    std::optional<DenseRequest> dense;
};
// Shared dispatch for the production source and actual worker acceptance.
class NativeJobRunner {
public:
    Result operator()(const Job& job,Cancelled cancel,Progress progress){
        auto path=std::filesystem::path(job.directory);
        if(cancel&&cancel())return {Status::cancelled,{},{},{}};
        if(loaded_!=path){
            loaded_.clear();
            if(!engine_.initialize(path,cancel))return {cancel&&cancel()?Status::cancelled:Status::error,{},{},engine_.last_error()};
            loaded_=path;
        }
        if(job.dense){
            if(job.edit)return {Status::error,{},{}, "Conflicting job modes"};
            auto request=*job.dense;
            if(!job.source_file.empty()){
                auto source=read_dense_rgb(job.source_file);
                request.rgb=std::move(source.pixels);request.width=source.width;request.height=source.height;
            }
            auto map=engine_.predict_dense(request,cancel,progress);
            if(map.status!=Status::success)return {map.status,{},{},std::move(map.error)};
            if(cancel&&cancel())return {Status::cancelled,{},{},{}};
            auto pub=std::make_shared<DensePublication>(DensePublication{request.task,std::move(map)});
            prepare_dense_surface(*pub,request.rgb);
            return {Status::success,dense_preview(*pub),{},{},std::move(pub)};
        }
        if(job.edit){
            if(!job.source_file.empty()){
                auto edit=*job.edit;
                edit.source_rgb=read_source_rgb(job.source_file);
                return engine_.generate_edit(edit,job.seed,std::move(cancel),std::move(progress));
            }
            return engine_.generate_edit(*job.edit,job.seed,std::move(cancel),std::move(progress));
        }
        if(!job.source_file.empty())return {Status::error,{},{},"Source file requires edit mode"};
        return engine_.generate_prompt(job.prompt,job.seed,std::move(cancel),std::move(progress));
    }
private:
    NativeEngine engine_;
    std::filesystem::path loaded_;
};
class GeneratorWorker {
public:
    using Generate=std::function<Result(const Job&,Cancelled,Progress)>;
    explicit GeneratorWorker(Generate generate):generate_(std::move(generate)),thread_([this]{loop();}){}
    ~GeneratorWorker(){
        {std::lock_guard lock(mutex_);stop_=true;cancelled_=true;pending_.reset();export_.reset();}
        cv_.notify_one();
        thread_.join();
    }
    GeneratorWorker(const GeneratorWorker&)=delete;
    GeneratorWorker& operator=(const GeneratorWorker&)=delete;
    bool submit(Job job){
        std::lock_guard lock(mutex_);
        if(busy_||stop_||job.directory.empty()||(!job.dense&&job.prompt.empty())||job.prompt.size()>8192)return false;
        cancelled_=false;busy_=true;pending_=std::move(job);status_="Preparing local model…";
        cv_.notify_one();return true;
    }
    bool submit_export(std::filesystem::path path){
        std::lock_guard lock(mutex_);
        if(busy_||stop_||!dense_||path.empty())return false;
        cancelled_=false;busy_=true;export_=Export{std::move(path),dense_};status_="Saving numerical map…";
        cv_.notify_one();return true;
    }
    void cancel(){
        std::lock_guard lock(mutex_);
        if(busy_){cancelled_=true;status_="Cancelling…";}
    }
    bool busy() const {std::lock_guard lock(mutex_);return busy_;}
    std::string status() const {std::lock_guard lock(mutex_);return status_;}
    std::shared_ptr<const DensePublication> latest_dense() const {std::lock_guard lock(mutex_);return dense_;}
    // Nonblocking immutable snapshot. Sequence changes on every successful
    // publication (including generation which invalidates the dense map).
    bool try_dense_snapshot(std::shared_ptr<const DensePublication>& out,uint64_t& sequence) const{
        std::unique_lock lock(mutex_,std::try_to_lock);
        if(!lock)return false;
        out=dense_;sequence=sequence_;return true;
    }
    std::vector<uint8_t> take_image(){std::unique_lock lock(mutex_,std::try_to_lock);return lock.owns_lock()?std::exchange(image_,{}):std::vector<uint8_t>{};}
private:
    struct Export {std::filesystem::path path;std::shared_ptr<const DensePublication> map;};
    void loop(){
        for(;;){
            Job job;
            std::optional<Export> export_job;
            {std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return stop_||pending_.has_value()||export_.has_value();});
             if(stop_)return;
             if(export_){export_job=std::move(export_);export_.reset();}
             else {job=std::move(*pending_);pending_.reset();}}
            if(export_job){
                std::string status;
                try{
                    save_dense_npy(export_job->path,*export_job->map,[&]{return cancelled_.load();});
                    status="Map saved (.npy)";
                }catch(const ExportCancelled&){status="Export cancelled";}
                catch(const std::exception& e){status="Export failed: "+std::string(e.what());}
                catch(...){status="Export failed: unknown error";}
                {std::lock_guard lock(mutex_);if(stop_)return;status_=std::move(status);busy_=false;}
                continue;
            }
            Result result;
            try{
                if(!cancelled_)result=generate_(job,[&]{return cancelled_.load();},[&](int n,int total){
                    std::lock_guard lock(mutex_);
                    if(!cancelled_)status_=std::string(job.dense?"Analyzing: ":"Generating: ")+
                        std::to_string(n)+" / "+std::to_string(total)+" graphs";
                });
            }catch(const std::exception& e){result.error=e.what();}
            catch(...){result.error="Unknown generation failure";}
            std::vector<uint8_t> rgba;
            if(!cancelled_&&result.status==Status::success&&result.rgb.size()==512*512*3){
                try{rgba.resize(512*512*4);for(size_t i=0;i<512*512;i++){rgba[i*4]=result.rgb[i*3];rgba[i*4+1]=result.rgb[i*3+1];rgba[i*4+2]=result.rgb[i*3+2];rgba[i*4+3]=255;}}
                catch(const std::exception& e){rgba.clear();result.error=e.what();}
            }
            {std::lock_guard lock(mutex_);
             if(stop_)return;
             if(cancelled_||result.status==Status::cancelled)status_="Cancelled";
             else if(!rgba.empty()){
                 image_=std::move(rgba);dense_=std::move(result.dense);++sequence_;
                 status_=dense_?"Analysis ready":"Image ready (seed "+std::to_string(job.seed)+")";
             }else status_="Generation failed: "+(result.error.empty()?std::string("invalid result"):result.error);
             busy_=false;}
        }
    }
    Generate generate_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_=false,busy_=false;
    std::atomic<bool> cancelled_{false};
    std::optional<Job> pending_;
    std::optional<Export> export_;
    std::vector<uint8_t> image_;
    std::shared_ptr<const DensePublication> dense_;
    uint64_t sequence_=0;
    std::string status_="Ready — choose the pinned model directory";
    std::thread thread_;
};
}
