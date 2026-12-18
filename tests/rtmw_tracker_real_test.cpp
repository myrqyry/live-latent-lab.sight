#include "core/rtmw_tracker.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <sys/file.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
int main(int argc,char** argv){
    if(argc!=5&&argc!=6)return 2;
    const bool yolo=argc==6;
    const size_t expected_compiles=yolo?2:1;
    std::ifstream f(argv[4],std::ios::binary);
    constexpr unsigned w=512,h=512;
    std::vector<uint8_t> pixels(w*h*4);
    if(!f.read(reinterpret_cast<char*>(pixels.data()),pixels.size()))return 2;
    char tmp[]="/tmp/sight-rtmw-init-XXXXXX";
    if(!mkdtemp(tmp))return 16;
    struct TempDir { std::filesystem::path path; ~TempDir(){std::error_code ec;std::filesystem::remove_all(path,ec);} } temp{tmp};
    const auto backend=yolo?sight::RtmwPersonBackend::YoloX:sight::RtmwPersonBackend::EfficientDet;
    sight::RtmwTracker tracker;
    auto load=[&]{return tracker.load(argv[1],argv[2],argv[3],backend,.35f,temp.path);};
    const auto admission=temp.path/"admission";
    std::filesystem::create_directory(admission);
    std::filesystem::permissions(admission,std::filesystem::perms::owner_all);
    setenv("LLL_GPU_INIT_LOCK_DIR",admission.c_str(),1);
    const auto lock_path=admission/"lll-gpu-init-v1.lock";
    int admission_fd=open(lock_path.c_str(),O_CREAT|O_RDWR|O_CLOEXEC,0600);
    if(admission_fd<0||flock(admission_fd,LOCK_EX|LOCK_NB))return 25;
    if(load()||tracker.compilation_count()!=0||tracker.last_error().find("GPU initialization busy")==std::string::npos)return 26;
    close(admission_fd);
    if(!load()){std::cerr<<tracker.last_error()<<"\n";return 3;}
    std::filesystem::path marker;
    for(const auto& entry:std::filesystem::directory_iterator(temp.path)){
        if(entry.is_directory())continue;
        if(!marker.empty())return 17;
        marker=entry.path();
    }
    if(marker.empty()||std::filesystem::file_size(marker)!=0)return 18;
    admission_fd=open(lock_path.c_str(),O_RDWR|O_CLOEXEC);
    if(admission_fd<0||flock(admission_fd,LOCK_EX|LOCK_NB))return 27;
    close(admission_fd);
    // A separate process owns a live load marker; it is not an earlier crash.
    int fd=open(marker.c_str(),O_RDWR|O_CLOEXEC);
    if(fd<0||flock(fd,LOCK_EX|LOCK_NB))return 19;
    if(load()||tracker.last_error().find("already in progress")==std::string::npos)return 20;
    close(fd);
    // Abrupt process exit deliberately bypasses cleanup, without crashing OBS.
    const auto child=fork();
    if(child<0)return 21;
    if(child==0){int f=open(marker.c_str(),O_RDWR|O_CLOEXEC);if(f<0||flock(f,LOCK_EX|LOCK_NB)||write(f,"1",1)!=1||fsync(f))_exit(1);_exit(0);}
    int status=0;if(waitpid(child,&status,0)!=child||!WIFEXITED(status)||WEXITSTATUS(status))return 22;
    if(load()||tracker.compilation_count()!=0||tracker.last_error().find("interrupted") == std::string::npos)return 23;
    // Recovery must target precisely the blocked identity, under its lock.
    const auto blocked=tracker.interrupted_marker();
    if(blocked!=marker.string())return 28;
    auto recover=[&](const std::string& expected){return tracker.load(argv[1],argv[2],argv[3],backend,.35f,temp.path,expected);};
    if(recover(blocked+".wrong")||std::filesystem::file_size(marker)!=1)return 29;
    fd=open(marker.c_str(),O_RDWR|O_CLOEXEC);
    if(fd<0||flock(fd,LOCK_EX|LOCK_NB))return 30;
    if(recover(blocked)||std::filesystem::file_size(marker)!=1)return 31;
    close(fd);
    if(!recover(blocked)||std::filesystem::file_size(marker)!=0)return 24;
    std::cout<<"SIGHT_RTMW_INIT_GUARD busy=1 interrupted=1 retry=1\n";
    sight::TrackingData result;
    auto run=[&](const std::vector<uint8_t>& source,int frame){
        if(!tracker.detect(source.data(),w,h,33*frame,result)){
            std::cerr<<tracker.last_error()<<"\n";return false;
        }
        return true;
    };
    if(!run(pixels,1)||result.landmarks.size()!=133)return 4;
    const auto original=result.landmarks;
    unsigned confident=0;
    for(auto& p:original){
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||p.confidence<0||p.confidence>1)return 5;
        if(p.confidence>=.45f)++confident;
    }
    if(confident<10)return 6;
    // Real transformed image, person is moved sideways within the frame.
    auto shifted=std::vector<uint8_t>(pixels.size(),0);
    for(unsigned y=0;y<h;++y)
        std::memcpy(shifted.data()+(y*w+32)*4,pixels.data()+y*w*4,(w-32)*4);
    if(!run(shifted,2)||result.landmarks.size()!=133)return 7;
    float sum=0;unsigned count=0;
    for(unsigned i=0;i<17;++i)
        if(original[i].confidence>=.45f&&result.landmarks[i].confidence>=.45f){
            sum+=result.landmarks[i].x-original[i].x;++count;
        }
    if(count<4||sum/count<.025f||sum/count>.12f)return 8;
    // No person: genuine detector output must clear the published points.
    std::vector<uint8_t> empty(pixels.size(),0);
    if(!run(empty,3)||!result.landmarks.empty())return 9;
    if(!run(pixels,4)||result.landmarks.size()!=133)return 10;
    if(tracker.compilation_count()!=expected_compiles)return 11;
    // The same 512px real photo in a wider 768x512 capture.
    constexpr unsigned wide=768,offset=128;
    std::vector<uint8_t> padded(wide*h*4,0);
    for(unsigned y=0;y<h;++y)std::memcpy(padded.data()+(size_t(y)*wide+offset)*4,pixels.data()+size_t(y)*w*4,w*4);

    std::vector<double> times;
    for(int i=5;i<20;++i){
        auto start=std::chrono::steady_clock::now();
        if(!run(i%2?pixels:shifted,i)||result.landmarks.size()!=133)return 12;
        times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    }
    if(!tracker.detect(padded.data(),wide,h,33*20,result)||result.landmarks.size()!=133)return 13;
    float error=0;unsigned compared=0;
    for(unsigned i=0;i<17;++i)
        if(original[i].confidence>=.45f&&result.landmarks[i].confidence>=.45f){
            const auto expected=(offset+original[i].x*w)/wide;
            error+=std::hypot(result.landmarks[i].x-expected,result.landmarks[i].y-original[i].y);++compared;
        }
    if(compared<4||error/compared>.055f){
        std::cerr<<"wide letterbox error "<<(compared?error/compared:1)<<" count "<<compared<<"\n";return 14;
    }
    if(tracker.compilation_count()!=expected_compiles)return 15;
    // Both alternate selections exercise the same trained detector and pose
    // sessions. A black interstitial must not emit old pose data.
    using Selection=sight::RtmwPersonSelection;
    const auto lock=Selection::LockSubject;
    if(!tracker.detect(pixels.data(),w,h,700,result,Selection::NearestCenter)||result.landmarks.size()!=133)return 32;
    if(!tracker.detect(pixels.data(),w,h,733,result,lock)||result.landmarks.size()!=133)return 33;
    if(!tracker.detect(shifted.data(),w,h,766,result,lock)||result.landmarks.size()!=133)return 34;
    if(!tracker.detect(empty.data(),w,h,799,result,lock)||!result.landmarks.empty())return 35;
    if(!tracker.detect(shifted.data(),w,h,832,result,lock)||result.landmarks.size()!=133)return 36;
    if(tracker.compilation_count()!=expected_compiles)return 37;
    std::cout<<"RTMW_SUBJECT_POLICY_GPU_PASS center=1 lock=1 loss=1 recovery=1 compile_count="<<tracker.compilation_count()<<"\n";

    std::sort(times.begin(),times.end());
    std::cout<<"SIGHT_RTMW_PERSON_GPU_NATIVE_20261118_R62 points=133 confident="<<confident
             <<" shift="<<sum/count<<" loss=1 recovery=1 compile_count="<<tracker.compilation_count()
             <<" wide_error="<<error/compared<<" detector="<<(yolo?"yolox-gpu":"efficientdet-cpu")
             <<" pipeline_p50_ms="<<times[times.size()/2]<<" pipeline_p95_ms="<<times[times.size()-1]<<"\n";
}
