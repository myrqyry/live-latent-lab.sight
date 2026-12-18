#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
namespace sight::sd {
// Spherical interpolation of direction, with linear interpolation of
// the two actual radii. Degenerate directions use the previous
// variance-normalized blend, avoiding unstable division by sin(theta).
inline bool spherical_noise_mix(float* a,const float* b,std::size_t n,float t){
    if(!a||!b||!n||!std::isfinite(t)||t<0||t>1)return false;
    double aa=0,bb=0,ab=0;
    for(std::size_t i=0;i<n;++i){
        if(!std::isfinite(a[i])||!std::isfinite(b[i]))return false;
        aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];ab+=double(a[i])*b[i];
    }
    if(t==0)return true;
    if(t==1){std::copy_n(b,n,a);return true;}
    double u=1.-t,v=t;
    const double na=std::sqrt(aa),nb=std::sqrt(bb);
    if(na>0&&nb>0){
        const double dot=std::clamp(ab/(na*nb),-1.,1.);
        const double angle=std::acos(dot),sin_angle=std::sin(angle);
        if(std::abs(sin_angle)>1e-5){
            const double radius=u*na+v*nb;
            u=radius*std::sin((1.-t)*angle)/(na*sin_angle);
            v=radius*std::sin(t*angle)/(nb*sin_angle);
        }else if(dot>0){
            // Near-parallel vectors: their straight blend has the
            // correct limiting radius, without angular singularities.
        }else{
            const double norm=std::hypot(u,v);u/=norm;v/=norm;
        }
    }
    // Validate before mutation, including out-of-range FP32 output.
    for(std::size_t i=0;i<n;++i)
        if(!std::isfinite(float(u*a[i]+v*b[i])))return false;
    for(std::size_t i=0;i<n;++i)a[i]=float(u*a[i]+v*b[i]);
    return true;
}
}
