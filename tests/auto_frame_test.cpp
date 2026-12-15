#include "core/auto_frame.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>
using namespace sight;
#define CHECK(x) do { if(!(x)){std::cerr<<"FAIL line "<<__LINE__<<": "<<#x<<"\n";return 1;} }while(0)
static bool near(float a,float b,float eps=.001f){return std::abs(a-b)<eps;}
int main(){
    std::vector<TrackedPoint> points{{.2f,.3f,0,1},{.4f,.3f,0,1},{.3f,.5f,0,1},{.99f,.99f,0,.1f}};
    auto box=subject_bounds(points);
    CHECK(box&&near(box->x,.2f)&&near(box->w,.2f)&&near(box->h,.2f));
    CHECK(!subject_bounds(std::vector<TrackedPoint>{{.2f,.2f,0,1}}));
    AutoFrame c;AutoFrameConfig cfg;
    cfg.margin=.5f;cfg.max_zoom=4;cfg.pan_seconds=.3f;cfg.zoom_seconds=.3f;cfg.dead_zone=.1f;cfg.hold_seconds=.5f;
    CHECK(!c.tracking()&&!c.holding());
    c.step({},.01f,cfg);CHECK(!c.tracking()&&!c.holding());
    auto initial=c.step(box,0,cfg);CHECK(near(initial.w,1));
    FrameRect r{};
    for(int i=0;i<180;i++)r=c.step(box,1.f/60,cfg);
    CHECK(near(r.w,.4f)&&near(r.x,.1f)&&near(r.y,.2f));
    // Intentional edits bypass the subject-motion hysteresis.
    cfg.margin=.55f;
    for(int i=0;i<180;i++)r=c.step(box,1.f/60,cfg);
    CHECK(near(r.w,.42f));
    CHECK(c.tracking()&&!c.holding());
    auto settled=r;
    auto tiny=*box;tiny.x+=.005f;
    for(int i=0;i<120;i++)r=c.step(tiny,1.f/60,cfg);
    CHECK(near(r.x,settled.x));
    for(int i=0;i<20;i++)r=c.step({},1.f/60,cfg);
    CHECK(near(r.w,settled.w));
    CHECK(!c.tracking()&&c.holding());
    for(int i=0;i<240;i++)r=c.step({},1.f/60,cfg);
    CHECK(near(r.x,0)&&near(r.y,0)&&near(r.w,1));
    CHECK(!c.tracking()&&!c.holding());
    // Same normalized width/height means no aspect distortion at any source ratio.
    cfg.max_zoom=2;cfg.pan_seconds=0;cfg.zoom_seconds=0;
    r=c.step(FrameRect{.94f,.90f,.06f,.1f},.016f,cfg);
    CHECK(near(r.w,.5f)&&near(r.h,.5f)&&near(r.x,.5f)&&near(r.y,.5f));
    // Invalid input never causes a nonfinite crop.
    r=c.step(FrameRect{0,0,std::numeric_limits<float>::quiet_NaN(),1},.016f,cfg);
    CHECK(std::isfinite(r.x)&&std::isfinite(r.w));
    // Frame-rate independence with the same static target and elapsed time.
    AutoFrame a,b;cfg.pan_seconds=.4f;cfg.zoom_seconds=.4f;cfg.max_zoom=4;
    for(int i=0;i<30;i++)r=a.step(box,1.f/30,cfg);
    auto r2=r;for(int i=0;i<120;i++)r2=b.step(box,1.f/120,cfg);
    CHECK(near(r.w,r2.w,.002f)&&near(r.x,r2.x,.002f));
    // Region placement is normalized to available travel, not full source.
    AutoFrame region;AutoFrameConfig rc;
    rc.area_scale=.8f;rc.area_x=1;rc.area_y=-1;
    rc.pan_seconds=0;rc.zoom_seconds=0;rc.margin=.5f;rc.max_zoom=4;rc.hold_seconds=0;
    r=region.step({},.016f,rc);
    CHECK(near(r.x,.2f)&&near(r.y,0)&&near(r.w,.8f));
    r=region.step(FrameRect{.4f,.3f,.2f,.2f},.016f,rc);
    CHECK(near(r.w,.4f)&&near(r.x,.3f)&&near(r.y,.2f));
    rc.subject_y=-.25f;
    r=region.step(FrameRect{.4f,.3f,.2f,.2f},.016f,rc);
    CHECK(near(r.y,.3f)); // Negative subject offset moves subject up in the crop.
    rc.pan_seconds=.35f;rc.zoom_seconds=.55f;rc.area_scale=.7f;
    r=region.step(FrameRect{.4f,.3f,.2f,.2f},.016f,rc);
    CHECK(r.w<.45f&&r.x>=.3f&&r.x+r.w<=1.00001f&&r.y+r.h<=.70001f);
    rc.pan_seconds=0;rc.zoom_seconds=0;
    r=region.step(FrameRect{.01f,.85f,.1f,.1f},.016f,rc);
    CHECK(near(r.x,.3f)&&near(r.y,0)&&near(r.w,.7f));
    rc.area_scale=std::numeric_limits<float>::quiet_NaN();rc.area_x=5;rc.subject_y=9;
    r=region.step({},.016f,rc);CHECK(near(r.x,0)&&near(r.w,1));
    // Rectangular normalized crop produces the exact output pixel ratio.
    const auto portrait=frame_output_size(640,360,OutputAspect::Portrait);
    CHECK(portrait.w==198&&portrait.h==352);
    const auto landscape=frame_output_size(360,640,OutputAspect::Landscape);
    CHECK(landscape.w==352&&landscape.h==198);
    CHECK(frame_output_size(1,1,OutputAspect::Portrait).w==1);
    AutoFrame rectangular;AutoFrameConfig aspect;
    aspect.crop_x=float(portrait.w)/640;aspect.crop_y=float(portrait.h)/360;
    aspect.pan_seconds=aspect.zoom_seconds=0;aspect.margin=0;
    r=rectangular.step(FrameRect{.1f,.1f,.1f,.2f},.016f,aspect);
    CHECK(near((r.w*640)/(r.h*360),9.f/16));
    CHECK(r.x>=0&&r.y>=0&&r.x+r.w<=1.00001&&r.y+r.h<=1.00001);
    rectangular.reset();r=rectangular.step({},.016f,aspect);
    CHECK(near(r.w,aspect.crop_x)&&near(r.h,aspect.crop_y));
    const auto close=framing_preset(1);
    const auto wide=framing_preset(2);
    CHECK(close&&wide&&close->margin<wide->margin&&close->max_zoom>wide->max_zoom);
    CHECK(!framing_preset(0)&&!framing_preset(99));
    std::cout<<"SIGHT_AUTO_FRAME motion, intentional settings, dead zone, loss, bounds and cadence passed\n";
}
