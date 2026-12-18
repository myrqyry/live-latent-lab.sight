#pragma once
#include "tasks_tracker.hpp"
#include "common/mesh_renderer.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sight {
// Native monochrome conditioning map, not a claim of ControlNet Aux
// pixel/color parity. No face is a valid, empty (black) control map.
inline bool face_control_map(const std::vector<uint8_t>& rgba,uint32_t w,uint32_t h,
                             const TrackingData& data,std::vector<uint8_t>& output)
{
    if(!w||!h||w>8192||h>8192||rgba.size()!=size_t(w)*h*4||
       (!data.landmarks.empty()&&data.landmarks.size()!=478))return false;
    cv::Mat gray(int(h),int(w),CV_8UC1,cv::Scalar(0));
    if(!data.landmarks.empty()){
        std::vector<cv::Point> points;
        points.reserve(data.landmarks.size());
        for(const auto& p:data.landmarks){
            if(!std::isfinite(p.x)||!std::isfinite(p.y)||std::abs(p.x)>4||std::abs(p.y)>4)
                return false;
            points.emplace_back(int(std::lround(p.x*(w-1))),int(std::lround(p.y*(h-1))));
        }
        const int thickness=std::clamp(int(std::max(w,h)/320),1,8);
        // Draw detected points and the established contour topology; don't
        // connect arbitrary successive landmark indices.
        for(const auto& p:points)cv::circle(gray,p,thickness,cv::Scalar(255),cv::FILLED,cv::LINE_AA);
        auto contour=[&](const auto& indices,bool closed){
            std::vector<cv::Point> line;
            for(int i:indices)line.push_back(points[size_t(i)]);
            cv::polylines(gray,line,closed,cv::Scalar(255),thickness,cv::LINE_AA);
        };
        using T=lll::FaceMeshTopology;
        contour(T::FACE_OVAL,true);contour(T::LIPS_OUTER,true);
        contour(T::LEFT_EYE,true);contour(T::RIGHT_EYE,true);
        contour(T::LEFT_EYEBROW,false);contour(T::RIGHT_EYEBROW,false);
        contour(T::NOSE,false);
    }
    std::vector<uint8_t> next(rgba.size());
    for(size_t i=0;i<size_t(w)*h;++i){
        next[4*i]=next[4*i+1]=next[4*i+2]=gray.data[i];
        next[4*i+3]=rgba[4*i+3];
    }
    output.swap(next);return true;
}
}
