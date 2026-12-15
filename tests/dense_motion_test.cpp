#include "core/dense_motion.hpp"
#include "core/subject_matte_history.hpp"
#include "core/matte_local_motion.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <cmath>
#include <chrono>
int main(){
    cv::Mat a(179,319,CV_8U),b,cut;
    cv::RNG rng(42);rng.fill(a,cv::RNG::UNIFORM,0,256);cv::GaussianBlur(a,a,{5,5},1);
    cv::Mat M=(cv::Mat_<double>(2,3)<<1,0,5,0,1,-3);
    cv::warpAffine(a,b,M,a.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
    sight::DenseMotion flow;sight_flow_v1 out{};
    bool moved=flow.estimate(a,b,out);double err=0;unsigned n=0;
    for(unsigned y=2;y<16;++y)for(unsigned x=2;x<30;++x){
        auto c=out.cells[y*32+x];if(c.confidence>.5){err+=std::hypot(c.dx*a.cols+5,c.dy*a.rows-3);++n;}
    }
    moved=moved&&n>300&&err/std::max(1u,n)<.5;
    std::cout<<"translation n="<<n<<" endpoint_error="<<err/std::max(1u,n)<<" coverage="<<out.coverage<<"\n";
    cv::Mat local=a.clone();
    // Separate regions shift left and right; ignore the seam and borders.
    for(int half=0;half<2;++half){
        cv::Rect region(half?160:0,0,half?159:160,179);
        cv::Mat translated;
        cv::Mat transform=(cv::Mat_<double>(2,3)<<1,0,half?-5:5,0,1,0);
        cv::warpAffine(a(region),translated,transform,region.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
        translated.copyTo(local(region));
    }
    bool spatial=flow.estimate(a,local,out);
    double left=0,right=0;unsigned nl=0,nr=0;
    for(unsigned y=2;y<16;++y)for(unsigned x=2;x<30;++x){
        const auto c=out.cells[y*32+x];if(c.confidence<.5)continue;
        if(x<13){left+=c.dx*a.cols;++nl;}
        if(x>18){right+=c.dx*a.cols;++nr;}
    }
    spatial=spatial&&nl>100&&nr>100&&std::abs(left/std::max(1u,nl)+5)<.5&&std::abs(right/std::max(1u,nr)-5)<.5;
    // Exercise production history against two independently moving regions.
    cv::Mat ar,br;cv::cvtColor(a,ar,cv::COLOR_GRAY2RGB);cv::cvtColor(local,br,cv::COLOR_GRAY2RGB);
    std::vector<uint8_t> oldrgb(ar.data,ar.data+ar.total()*3),newrgb(br.data,br.data+br.total()*3);
    std::vector<uint8_t> old(a.total(),200),fresh(a.total(),188);
    sight::SubjectMatteHistory history;
    sight::LocalMatteMotion local_motion;
    auto t=std::chrono::steady_clock::now();
    history.apply_local(old,oldrgb,a.cols,a.rows,.5f,t,local_motion);
    auto result=fresh;
    history.apply_local(result,newrgb,a.cols,a.rows,.5f,t+std::chrono::milliseconds(33),local_motion);
    unsigned left_corrected=0,right_corrected=0;
    for(int y=20;y<a.rows-20;++y)for(int x=20;x<a.cols-20;++x){
        const auto k=size_t(y)*a.cols+x;
        if(result[k]>188){left_corrected+=x<130;right_corrected+=x>190;}
        if(result[k]<188||result[k]>194)return 1;
    }
    bool localized=left_corrected>300&&right_corrected>300&&local_motion.runs()==1&&local_motion.accepted()==1;
    // Identical frame bypasses the expensive estimator and settles to raw.
    result=fresh;history.apply_local(result,newrgb,a.cols,a.rows,.5f,t+std::chrono::milliseconds(66),local_motion);
    localized &= result==fresh&&local_motion.runs()==1&&local_motion.accepted()==1;
    std::cout<<"LOCAL_MATTE left="<<left_corrected<<" right="<<right_corrected<<" passed="<<localized<<"\n";
    std::cout<<"local_backward_dx left="<<left/std::max(1u,nl)<<" right="<<right/std::max(1u,nr)<<"\n";
    auto begin=std::chrono::steady_clock::now();
    for(int i=0;i<20;++i)flow.estimate(a,b,out);
    std::cout<<"bidirectional_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/20<<"\n";
    // Exact equal captures can establish zero motion without DIS, but
    // must still reject textureless cells and preserve the coverage contract.
    cv::Mat padded(a.rows+2,a.cols+7,CV_8U,cv::Scalar(255));
    cv::Mat roi=padded(cv::Rect(3,1,a.cols,a.rows));a.copyTo(roi);
    bool exact=flow.estimate(a,roi,out);
    unsigned exact_cells=0;
    for(auto c:out.cells){
        exact&=c.dx==0.f&&c.dy==0.f&&(c.confidence==0.f||c.confidence==1.f);
        exact_cells+=c.confidence==1.f;
    }
    exact&=exact_cells>300&&out.coverage==float(exact_cells)/SIGHT_FLOW_CELLS;
    // The timing probe is descriptive; do not gate CI on host speed.
    begin=std::chrono::steady_clock::now();
    for(int i=0;i<100;++i)exact&=flow.estimate(a,roi,out);
    std::cout<<"exact_static_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/100<<" exact="<<exact<<"\n";
    bool still=flow.estimate(a,a,out);
    for(auto c:out.cells)still&=std::hypot(c.dx,c.dy)<.001;
    cv::Mat flat(a.size(),CV_8U,cv::Scalar(90));
    bool blank=!flow.estimate(flat,flat,out);
    rng.fill(cut=cv::Mat(a.size(),CV_8U),cv::RNG::UNIFORM,0,256);
    bool scene_cut=!flow.estimate(a,cut,out);
    bool bad=!flow.estimate(a,cv::Mat(),out)&&!flow.estimate(a,cv::Mat(20,20,CV_8U),out);
    std::cout<<"DENSE_MOTION translate="<<moved<<" spatial="<<spatial<<" still="<<still<<" flat="<<blank<<" cut="<<scene_cut<<" invalid="<<bad<<"\n";
    return !(moved&&spatial&&still&&blank&&scene_cut&&bad&&exact&&localized);
}
