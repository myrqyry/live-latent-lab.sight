#pragma once
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
namespace sight {
struct CameraProfile {
    int width=0,height=0;
    double fx=0,fy=0,cx=0,cy=0;
    std::array<double,5> d{};
    bool valid()const{
        if(width<8||height<8||width>8192||height>8192||
           !std::isfinite(fx)||!std::isfinite(fy)||!std::isfinite(cx)||!std::isfinite(cy)||
           fx<width*.1||fx>width*10.||fy<height*.1||fy>height*10.||
           cx<0||cx>=width||cy<0||cy>=height)return false;
        for(size_t i=0;i<d.size();++i)if(!std::isfinite(d[i])||std::abs(d[i])>(i==2||i==3?.25:2.))return false;
        return true;
    }
    bool fits(cv::Size size)const{
        return valid()&&size.width>0&&size.height>0&&
            int64_t(size.width)*height==int64_t(size.height)*width;
    }
    cv::Mat matrix(cv::Size size)const{
        const double sx=double(size.width)/width,sy=double(size.height)/height;
        return (cv::Mat_<double>(3,3)<<fx*sx,0,(cx+.5)*sx-.5,0,fy*sy,(cy+.5)*sy-.5,0,0,1);
    }
    cv::Mat distortion()const{return cv::Mat(1,5,CV_64F,const_cast<double*>(d.data())).clone();}
    bool operator==(const CameraProfile& p)const{
        return width==p.width&&height==p.height&&fx==p.fx&&fy==p.fy&&cx==p.cx&&cy==p.cy&&d==p.d;
    }
};
inline bool read_camera_profile(std::istream& in,CameraProfile& out){
    in.imbue(std::locale::classic());
    std::string magic;CameraProfile p;
    if(!(in>>magic>>p.width>>p.height>>p.fx>>p.fy>>p.cx>>p.cy)||magic!="SIGHT_CAMERA_V1")return false;
    for(auto& d:p.d)if(!(in>>d))return false;
    in>>std::ws;
    if(in.peek()!=std::char_traits<char>::eof()||!p.valid())return false;
    out=p;return true;
}
inline bool load_camera_profile(const std::filesystem::path& path,CameraProfile& out){
    std::error_code e;
    if(!path.is_absolute()||!std::filesystem::is_regular_file(path,e)||e)return false;
    std::ifstream in(path,std::ios::binary);
    if(!in)return false;
    std::array<char,4097> buffer{};
    in.read(buffer.data(),buffer.size());
    if(in.bad()||in.gcount()>4096)return false;
    std::istringstream text(std::string(buffer.data(),size_t(in.gcount())));
    return read_camera_profile(text,out);
}
class LensCorrector {
    CameraProfile profile_;
    cv::Mat map1_,map2_;
    double strength_=-1,zoom_=-1;
public:
    bool process(const cv::Mat& input,const CameraProfile& profile,double strength,double zoom,cv::Mat& out){
        if(input.empty()||input.type()!=CV_8UC4||input.total()>3840u*2160u||
           !std::isfinite(strength)||strength<0||strength>1||
           !std::isfinite(zoom)||zoom<1||zoom>2)return false;
        if(strength==0){input.copyTo(out);return true;}
        if(!profile.fits(input.size()))return false;
        try{
            if(map1_.size()!=input.size()||!(profile==profile_)||strength!=strength_||zoom!=zoom_){
                auto k=profile.matrix(input.size()),target=k.clone();
                target.at<double>(0,0)*=zoom;target.at<double>(1,1)*=zoom;
                cv::Mat d=profile.distortion()*strength;
                cv::initUndistortRectifyMap(k,d,cv::Mat(),target,input.size(),CV_16SC2,map1_,map2_);
                profile_=profile;strength_=strength;zoom_=zoom;
            }
            // RGB and alpha undergo the same spatial mapping.
            cv::remap(input,out,map1_,map2_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar());
            return true;
        }catch(const cv::Exception&){map1_.release();map2_.release();return false;}
    }
};
struct StereoProfile {
    CameraProfile left,right;
    cv::Matx33d rotation=cv::Matx33d::eye();
    cv::Vec3d translation{};
    bool valid()const{
        if(!left.valid()||!right.valid()||left.width!=right.width||left.height!=right.height)return false;
        for(double v:rotation.val)if(!std::isfinite(v))return false;
        for(double v:translation.val)if(!std::isfinite(v))return false;
        const double baseline=cv::norm(translation);
        return baseline>=.001&&baseline<=10&&translation[0]<0&&
            std::abs(translation[0])>std::abs(translation[1])*2&&
            cv::norm(rotation.t()*rotation-cv::Matx33d::eye())<.001&&
            std::abs(cv::determinant(rotation)-1)<.001;
    }
    bool operator==(const StereoProfile& p)const{
        return left==p.left&&right==p.right&&cv::norm(rotation-p.rotation)==0&&cv::norm(translation-p.translation)==0;
    }
};
inline bool read_stereo_profile(std::istream& in,StereoProfile& out){
    in.imbue(std::locale::classic());
    std::string magic;StereoProfile p;
    if(!(in>>magic>>p.left.width>>p.left.height)||magic!="SIGHT_STEREO_V1")return false;
    p.right.width=p.left.width;p.right.height=p.left.height;
    for(auto* cam:{&p.left,&p.right}){
        if(!(in>>cam->fx>>cam->fy>>cam->cx>>cam->cy))return false;
        for(auto& d:cam->d)if(!(in>>d))return false;
    }
    for(double& v:p.rotation.val)if(!(in>>v))return false;
    for(double& v:p.translation.val)if(!(in>>v))return false;
    in>>std::ws;if(in.peek()!=std::char_traits<char>::eof()||!p.valid())return false;
    out=p;return true;
}
inline bool load_stereo_profile(const std::filesystem::path& path,StereoProfile& out){
    std::error_code e;
    if(!path.is_absolute()||!std::filesystem::is_regular_file(path,e)||e)return false;
    std::ifstream in(path,std::ios::binary);if(!in)return false;
    std::array<char,4097> buffer{};
    in.read(buffer.data(),buffer.size());
    if(in.bad()||in.gcount()>4096)return false;
    std::istringstream text(std::string(buffer.data(),size_t(in.gcount())));
    return read_stereo_profile(text,out);
}
class StereoRectifier {
    StereoProfile profile_;
    cv::Mat l1_,l2_,r1_,r2_,left_,right_;
    double focal_=0,baseline_=0;
public:
    bool process(const cv::Mat& pair,const StereoProfile& p,cv::Mat& out,double& focal,double& baseline){
        if(pair.empty()||pair.type()!=CV_8UC4||pair.cols%2||pair.cols>3840||pair.rows>1080||!p.valid())return false;
        cv::Size size(pair.cols/2,pair.rows);
        if(!p.left.fits(size)||!p.right.fits(size))return false;
        try{
            if(l1_.size()!=size||!(profile_==p)){
                auto kl=p.left.matrix(size),kr=p.right.matrix(size);
                cv::Mat r1,r2,p1,p2,q;
                cv::stereoRectify(kl,p.left.distortion(),kr,p.right.distortion(),size,
                    p.rotation,p.translation,r1,r2,p1,p2,q,cv::CALIB_ZERO_DISPARITY,0,size);
                focal_=p1.at<double>(0,0);
                baseline_=-p2.at<double>(0,3)/focal_;
                if(!std::isfinite(focal_)||!std::isfinite(baseline_)||focal_<=0||baseline_<=0||
                    std::abs(p2.at<double>(1,3))>1e-6){l1_.release();return false;}
                cv::initUndistortRectifyMap(kl,p.left.distortion(),r1,p1,size,CV_16SC2,l1_,l2_);
                cv::initUndistortRectifyMap(kr,p.right.distortion(),r2,p2,size,CV_16SC2,r1_,r2_);
                profile_=p;
            }
            cv::remap(pair(cv::Rect(0,0,size.width,size.height)),left_,l1_,l2_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar());
            cv::remap(pair(cv::Rect(size.width,0,size.width,size.height)),right_,r1_,r2_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar());
            cv::hconcat(left_,right_,out);
            focal=focal_;baseline=baseline_;return true;
        }catch(const cv::Exception&){l1_.release();return false;}
    }
};
class StereoDepth {
public:
    struct Settings {int search=64;bool metric=false;double focal_px=0,baseline_m=0,near_m=.3,far_m=5;};
private:
    cv::Ptr<cv::StereoSGBM> matcher_;
    int search_=0;
    size_t valid_=0;
    cv::Mat meters_;
public:
    size_t valid_pixels()const noexcept{return valid_;}
    const cv::Mat& meters()const noexcept{return meters_;}
    bool process(const cv::Mat& pair,const Settings& s,cv::Mat& out){
        valid_=0;meters_.release();
        if(pair.empty()||pair.type()!=CV_8UC4||pair.cols%2||pair.cols>3840||pair.rows>1080)return false;
        const int w=pair.cols/2,h=pair.rows;
        if(w<96||h<32||s.search<16||s.search>128||s.search%16||
           !std::isfinite(s.focal_px)||!std::isfinite(s.baseline_m)||!std::isfinite(s.near_m)||!std::isfinite(s.far_m))return false;
        if(s.metric&&(s.focal_px<w*.1||s.focal_px>w*10.||s.baseline_m<=0||s.baseline_m>10||
                      s.near_m<.01||s.far_m<=s.near_m||s.far_m>1000))return false;
        const double scale=std::min({1.,640./w,480./h});
        const cv::Size size(int(std::round(w*scale)),int(std::round(h*scale)));
        const int search=s.search; // pixels at analysis resolution
        if(size.width<search*2+8||size.height<32)return false;
        try{
            if(!matcher_||search_!=search){
                matcher_=cv::StereoSGBM::create(0,search,5,8*25,32*25,1,31,12,40,2,cv::StereoSGBM::MODE_SGBM);
                search_=search;
            }
            cv::Mat l,r,lf,rf,dl,dr,la,ra;
            cv::cvtColor(pair(cv::Rect(0,0,w,h)),l,cv::COLOR_RGBA2GRAY);
            cv::cvtColor(pair(cv::Rect(w,0,w,h)),r,cv::COLOR_RGBA2GRAY);
            cv::resize(l,l,size,0,0,cv::INTER_AREA);cv::resize(r,r,size,0,0,cv::INTER_AREA);
            cv::extractChannel(pair(cv::Rect(0,0,w,h)),la,3);
            cv::extractChannel(pair(cv::Rect(w,0,w,h)),ra,3);
            cv::resize(la,la,size,0,0,cv::INTER_AREA);cv::resize(ra,ra,size,0,0,cv::INTER_AREA);
            matcher_->compute(l,r,dl);
            cv::flip(r,rf,1);cv::flip(l,lf,1);matcher_->compute(rf,lf,dr);cv::flip(dr,dr,1);
            cv::Mat display(size,CV_8U,cv::Scalar(0)),mask(size,CV_8U,cv::Scalar(0));
            if(s.metric)meters_=cv::Mat(size,CV_32F,cv::Scalar(0));
            for(int y=2;y<size.height-2;++y)for(int x=2;x<size.width-2;++x){
                const float d=dl.at<int16_t>(y,x)/16.f;
                const int rx=int(std::lround(x-d));
                if(d<1||d>=search||rx<2||rx>=size.width-2||std::abs(dr.at<int16_t>(y,rx)/16.f-d)>1.5f)continue;
                // Texture and photometric gates reject flat/occluded regions.
                int lo=255,hi=0,residual=0;
                for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){
                    const int a=l.at<uint8_t>(y+dy,x+dx),b=r.at<uint8_t>(y+dy,rx+dx);
                    lo=std::min(lo,a);hi=std::max(hi,a);residual+=std::abs(a-b);
                }
                if(hi-lo<12||residual>25*24)continue;
                if(la.at<uint8_t>(y,x)!=255||ra.at<uint8_t>(y,rx)!=255)continue;
                double value=d/search;
                if(s.metric){
                    const double meters=s.focal_px*(double(size.width)/w)*s.baseline_m/d;
                    meters_.at<float>(y,x)=float(meters);
                    value=(s.far_m-meters)/(s.far_m-s.near_m);
                }
                display.at<uint8_t>(y,x)=cv::saturate_cast<uint8_t>(255*std::clamp(value,0.,1.));
                mask.at<uint8_t>(y,x)=255;++valid_;
            }
            cv::resize(display,display,{w,h},0,0,cv::INTER_NEAREST);
            cv::resize(mask,mask,{w,h},0,0,cv::INTER_NEAREST);
            cv::Mat a,b;cv::cvtColor(display,a,cv::COLOR_GRAY2RGBA);cv::cvtColor(mask,b,cv::COLOR_GRAY2RGBA);
            cv::hconcat(a,b,out);
            return true;
        }catch(const cv::Exception&){valid_=0;meters_.release();return false;}
    }
};
}
