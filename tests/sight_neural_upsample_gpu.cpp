#include <obs.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <util/bmem.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
namespace {
constexpr unsigned W=128,H=96,PW=32,PH=24;
using Frame=std::vector<uint8_t>;
struct Finish {
    float highlights=0,shadows=0,guard=0,texture=0,radius=4;
    int region=0;
    float cx=.5f,cy=.5f,width=.5f,height=.5f,feather=.1f;
    gs_texture_t* matte=nullptr;
    float peak_protection=0;
};
Frame render(gs_effect_t*fx,gs_texture_t*src,gs_texture_t*delta,float guided,float strength=1.f,gs_texture_t*depth=nullptr,float depth_strength=0.f,float hud=0.f,Finish finish={}){
    auto*target=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    auto*stage=gs_stagesurface_create(W,H,GS_RGBA);
    Frame out;
    gs_set_cull_mode(GS_NEITHER);
    if(target&&stage&&gs_texrender_begin(target,W,H)){
        gs_projection_push();gs_matrix_push();gs_matrix_identity();
        gs_ortho(0,float(W),0,float(H),-100,100);
        gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
        for(auto name:{"image","correction","reference_image","motion_grid"})
            gs_effect_set_texture(gs_effect_get_param_by_name(fx,name),std::strcmp(name,"image")==0?src:delta);
        for(auto [name,value]:{std::pair{"strength",strength},{"relighting",1.f},{"surface_detail",1.f},
                {"color_strength",1.f},{"highlight_protection",finish.peak_protection},{"flow_enabled",0.f},{"edge_aware",guided}})
            if(auto*p=gs_effect_get_param_by_name(fx,name))gs_effect_set_float(p,value);
        if(auto*p=gs_effect_get_param_by_name(fx,"depth_image"))gs_effect_set_texture(p,depth?depth:src);
        if(auto*p=gs_effect_get_param_by_name(fx,"depth_guidance"))gs_effect_set_float(p,depth_strength);
        for(auto [name,value]:{std::pair{"preserve_highlights",finish.highlights},{"preserve_shadows",finish.shadows},
                {"artifact_guard",finish.guard},{"texture_hold",finish.texture},{"grading_radius",finish.radius},
                {"region_x",finish.cx},{"region_y",finish.cy},{"region_width",finish.width},
                {"region_height",finish.height},{"region_feather",finish.feather}})
            if(auto*p=gs_effect_get_param_by_name(fx,name))gs_effect_set_float(p,value);
        if(auto*p=gs_effect_get_param_by_name(fx,"grading_region"))gs_effect_set_int(p,finish.region);
        if(auto*p=gs_effect_get_param_by_name(fx,"grading_matte"))gs_effect_set_texture(p,finish.matte?finish.matte:src);
        if(auto*p=gs_effect_get_param_by_name(fx,"matte_available"))gs_effect_set_float(p,finish.matte?1.f:0.f);
        gs_effect_set_int(gs_effect_get_param_by_name(fx,"sync_mode"),2);
        vec2 size{};vec2_set(&size,PW,PH);
        gs_effect_set_vec2(gs_effect_get_param_by_name(fx,"correction_size"),&size);
        gs_effect_set_vec2(gs_effect_get_param_by_name(fx,"proxy_size"),&size);
        if(auto*p=gs_effect_get_param_by_name(fx,"hud_protection"))gs_effect_set_float(p,hud);
        vec2_set(&size,W,H);
        if(auto*p=gs_effect_get_param_by_name(fx,"source_size"))gs_effect_set_vec2(p,&size);
        while(gs_effect_loop(fx,"Draw"))gs_draw_sprite(src,0,W,H);
        gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(target);
        gs_stage_texture(stage,gs_texrender_get_texture(target));
        uint8_t*bytes=nullptr;uint32_t pitch=0;
        if(gs_stagesurface_map(stage,&bytes,&pitch)){
            out.resize(W*H*4);
            for(unsigned y=0;y<H;++y)std::memcpy(out.data()+y*W*4,bytes+y*pitch,W*4);
            gs_stagesurface_unmap(stage);
        }
    }
    if(stage)gs_stagesurface_destroy(stage);
    if(target)gs_texrender_destroy(target);
    return out;
}
}
int main(int argc,char**argv){
    if(argc!=2||!obs_startup("en-US",nullptr,nullptr))return 2;
    obs_video_info v{};v.graphics_module="libobs-opengl";v.fps_num=30;v.fps_den=1;
    v.base_width=v.output_width=W;v.base_height=v.output_height=H;v.output_format=VIDEO_FORMAT_RGBA;v.scale_type=OBS_SCALE_DISABLE;
    if(obs_reset_video(&v)!=OBS_VIDEO_SUCCESS){obs_shutdown();return 2;}
    obs_enter_graphics();
    char*errors=nullptr;auto*fx=gs_effect_create_from_file(argv[1],&errors);
    if(errors){std::cerr<<errors<<"\n";bfree(errors);}
    Frame src(W*H*4);
    std::vector<float> correction(PW*PH*4),constant(PW*PH*4);
    for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x){
        size_t i=(y*W+x)*4;
        // Sharp RGB edge aligned to proxy cell boundary; fine detail in blue.
        src[i]=x<W/2?50:190;src[i+1]=x<W/2?65:175;
        src[i+2]=uint8_t((x<W/2?70:165)+(y%2)*10);src[i+3]=255;
    }
    for(unsigned y=0;y<PH;++y)for(unsigned x=0;x<PW;++x)for(unsigned c=0;c<3;++c){
        correction[(y*PW+x)*4+c]=x<PW/2?.12f:-.12f;
        constant[(y*PW+x)*4+c]=.04f;
    }
    const uint8_t*p=src.data(),*q=reinterpret_cast<const uint8_t*>(correction.data()),*k=reinterpret_cast<const uint8_t*>(constant.data());
    auto*image=gs_texture_create(W,H,GS_RGBA,1,&p,0);
    auto*residual=gs_texture_create(PW,PH,GS_RGBA32F,1,&q,0);
    auto*flat=gs_texture_create(PW,PH,GS_RGBA32F,1,&k,0);
    bool pass=false;
    if(fx&&image&&residual&&flat){
        auto a=render(fx,image,residual,0),b=render(fx,image,residual,1);
        auto neutral=render(fx,image,residual,1,0);
        auto half=render(fx,image,residual,.5f);
        auto fa=render(fx,image,flat,0),fb=render(fx,image,flat,1);
        if(a.size()==src.size()&&b.size()==src.size()&&neutral.size()==src.size()&&half.size()==src.size()&&fa.size()==src.size()&&fb.size()==src.size()){
            double before=0,after=0;size_t n=0;
            bool unchanged=true,constant_ok=true,alpha=true,half_ok=true;
            for(unsigned y=8;y<H-8;++y)for(unsigned x=0;x<W;++x){
                size_t i=(y*W+x)*4;
                alpha&=b[i+3]==src[i+3];
                for(unsigned c=0;c<3;++c){
                    const auto j=i+c;double expected=src[j]+(x<W/2?1:-1)*.12*255;
                    if(x>=W/2-2&&x<W/2+2){before+=std::abs(a[j]-expected);after+=std::abs(b[j]-expected);++n;}
                    else unchanged&=std::abs(int(a[j])-int(b[j]))<=1;
                    constant_ok&=std::abs(int(fa[j])-int(fb[j]))<=1;
                    half_ok&=std::abs(2*int(half[j])-int(a[j])-int(b[j]))<=2;
                }
            }
            const bool zero=neutral==src;
            std::cout<<"edge_mae_linear="<<before/n<<" edge_mae_guided="<<after/n
                <<" interior_unchanged="<<unchanged<<" constant_preserved="<<constant_ok<<" alpha="<<alpha<<" halfway="<<half_ok<<" zero="<<zero<<"\n";
            pass=before/n>3&&after<before*.35&&unchanged&&constant_ok&&alpha&&half_ok&&zero;
        }
    }
    // Identical colors on opposite sides: RGB guidance cannot detect this edge.
    Frame uniform_src(W*H*4,128);
    for(size_t i=3;i<uniform_src.size();i+=4)uniform_src[i]=255;
    std::vector<uint8_t> depths(PW*PH);
    for(unsigned y=0;y<PH;++y)for(unsigned x=0;x<PW;++x)depths[y*PW+x]=x<PW/2?230:25;
    const uint8_t* u=uniform_src.data(),* z=depths.data();
    auto*uniform=gs_texture_create(W,H,GS_RGBA,1,&u,0);
    auto*depth=gs_texture_create(PW,PH,GS_R8,1,&z,0);
    bool depth_ok=false;
    if(fx&&uniform&&depth&&residual&&flat){
        auto linear=render(fx,uniform,residual,1,1,depth,0);
        auto guided=render(fx,uniform,residual,1,1,depth,1);
        auto constant_a=render(fx,uniform,flat,0,1,depth,0);
        auto constant_b=render(fx,uniform,flat,1,1,depth,1);
        if(linear.size()==uniform_src.size()&&guided.size()==linear.size()){
            double before=0,after=0;size_t n=0;
            for(unsigned y=8;y<H-8;++y)for(unsigned x=W/2-2;x<W/2+2;++x)
                for(unsigned c=0;c<3;++c){
                    auto i=(y*W+x)*4+c;double expected=128+(x<W/2?1:-1)*.12*255;
                    before+=std::abs(linear[i]-expected);after+=std::abs(guided[i]-expected);++n;
                }
            depth_ok=before/n>3&&after<before*.35&&constant_a==constant_b;
            std::cout<<"depth_edge_linear="<<before/n<<" depth_edge_guided="<<after/n
                <<" depth_constant="<<(constant_a==constant_b)<<"\n";
        }
    }
    // Small high-contrast light/dark strokes on midtone backgrounds; broad
    // scene edge and smooth areas must remain enhanced. Include half-strength.
    Frame hud_src(W*H*4,100);
    for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x){
        const auto i=(y*W+x)*4;const int bg=x<64?100:160;
        for(unsigned c=0;c<3;++c)hud_src[i+c]=x==20&&y>=8&&y<40?220:
            x>=90&&x<=92&&y>=8&&y<40?30:bg;
        hud_src[i+3]=255;
    }
    const uint8_t*hp=hud_src.data();auto*hud_image=gs_texture_create(W,H,GS_RGBA,1,&hp,0);
    bool hud_ok=false;
    if(fx&&hud_image&&flat){
        auto normal=render(fx,hud_image,flat,0);
        auto protected_frame=render(fx,hud_image,flat,0,1,nullptr,0,1);
        auto partial=render(fx,hud_image,flat,0,1,nullptr,0,.5f);
        if(normal.size()==hud_src.size()&&protected_frame.size()==normal.size()&&partial.size()==normal.size()){
            double strokes=0,remaining=0,scene=0;bool same_alpha=true,half=true;
            for(unsigned y=12;y<36;++y)for(unsigned x=0;x<W;++x){
                auto i=(y*W+x)*4;const bool stroke=x==20||(x>=90&&x<=92);
                same_alpha&=protected_frame[i+3]==hud_src[i+3];
                for(unsigned c=0;c<3;++c){auto j=i+c;
                    if(stroke){strokes+=std::abs(int(normal[j])-int(hud_src[j]));remaining+=std::abs(int(protected_frame[j])-int(hud_src[j]));}
                    if(x==40||x==63||x==64||x==110)scene+=std::abs(int(normal[j])-int(protected_frame[j]));
                    half&=std::abs(2*int(partial[j])-int(normal[j])-int(protected_frame[j]))<=2;
                }
            }
            hud_ok=strokes>0&&remaining<strokes*.2&&scene==0&&same_alpha&&half;
            std::cout<<"hud_delta_before="<<strokes<<" hud_delta_after="<<remaining<<" scene_difference="<<scene<<" alpha="<<same_alpha<<" halfway="<<half<<" pass="<<hud_ok<<"\n";
        }
    }
    // Independent range protection, bounded artifact correction, and
    // selective residual compositing using actual shader pixels.
    Frame tones(W*H*4,255);
    for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x){
        auto i=(y*W+x)*4;const uint8_t value=x<W/3?20:x<2*W/3?128:242;
        for(int c=0;c<3;++c)tones[i+c]=value;
    }
    const uint8_t*tp=tones.data();auto*tones_image=gs_texture_create(W,H,GS_RGBA,1,&tp,0);
    bool finishing_ok=false;
    if(fx&&tones_image&&flat&&uniform){
        Finish protect;protect.highlights=protect.shadows=1;
        Finish guard;guard.guard=1;
        Finish inside;inside.region=1;inside.feather=0;
        Finish outside=inside;outside.region=2;
        auto base=render(fx,tones_image,flat,0);
        auto held=render(fx,tones_image,flat,0,1,nullptr,0,0,protect);
        auto unguarded=render(fx,uniform,flat,0,5);
        auto guarded=render(fx,uniform,flat,0,5,nullptr,0,0,guard);
        auto in=render(fx,uniform,flat,0,1,nullptr,0,0,inside);
        auto out=render(fx,uniform,flat,0,1,nullptr,0,0,outside);
        if(base.size()==tones.size()&&held.size()==base.size()&&unguarded.size()==base.size()&&
           guarded.size()==base.size()&&in.size()==base.size()&&out.size()==base.size()){
            auto at=[](const Frame& f,unsigned x,unsigned y){return int(f[(y*W+x)*4]);};
            const auto center=at(in,W/2,H/2),corner=at(in,4,4);
            const auto center_out=at(out,W/2,H/2),corner_out=at(out,4,4);
            bool alpha=true;
            for(size_t i=3;i<in.size();i+=4)alpha&=in[i]==255&&out[i]==255&&held[i]==255&&guarded[i]==255;
            finishing_ok=at(held,8,48)<at(base,8,48)-5&&at(held,120,48)<at(base,120,48)-5&&
                at(held,64,48)==at(base,64,48)&&at(guarded,64,48)>128&&at(guarded,64,48)<at(unguarded,64,48)-20&&
                center>128&&corner==128&&center_out==128&&corner_out>128&&alpha;
            std::cout<<"finish shadows="<<at(base,8,48)<<"/"<<at(held,8,48)
                <<" highlights="<<at(base,120,48)<<"/"<<at(held,120,48)
                <<" guard="<<at(unguarded,64,48)<<"/"<<at(guarded,64,48)
                <<" region="<<center<<"/"<<corner<<" inverse="<<center_out<<"/"<<corner_out
                <<" alpha="<<alpha<<" pass="<<finishing_ok<<"\n";
        }
    }
    bool texture_ok=false;
    if(fx&&uniform&&residual&&flat){
        Finish hold;hold.texture=1;
        Finish narrow=hold;narrow.radius=.5f;
        Finish wide=hold;wide.radius=16.f;
        Finish feather;feather.region=1;feather.feather=.5f;
        Finish hard=feather;hard.feather=0;
        auto normal=render(fx,uniform,residual,0);
        auto preserved=render(fx,uniform,residual,0,1,nullptr,0,0,hold);
        auto a=render(fx,uniform,residual,0,1,nullptr,0,0,narrow);
        auto b=render(fx,uniform,residual,0,1,nullptr,0,0,wide);
        auto plain=render(fx,uniform,flat,0);
        auto constant=render(fx,uniform,flat,0,1,nullptr,0,0,hold);
        auto soft_region=render(fx,uniform,flat,0,1,nullptr,0,0,feather);
        auto hard_region=render(fx,uniform,flat,0,1,nullptr,0,0,hard);
        if(normal.size()==uniform_src.size()&&preserved.size()==normal.size()&&a.size()==normal.size()&&
           b.size()==normal.size()&&constant.size()==normal.size()&&plain.size()==normal.size()&&
           soft_region.size()==normal.size()&&hard_region.size()==normal.size()){
            auto at=[](const Frame&f,unsigned x,unsigned y){return int(f[(y*W+x)*4]);};
            const int unheld=at(normal,56,48),held=at(preserved,56,48);
            const int narrow_value=at(a,56,48),wide_value=at(b,56,48);
            const int soft=at(soft_region,88,48),hard_value=at(hard_region,88,48);
            texture_ok=unheld>held+5&&narrow_value>wide_value+5&&constant==plain&&
                soft>128&&soft<hard_value&&at(soft_region,64,48)==at(hard_region,64,48);
            std::cout<<"texture residual="<<unheld<<"/"<<held<<" radius="<<narrow_value<<"/"<<wide_value
                <<" constant="<<(constant==plain)<<" feather="<<soft<<"/"<<hard_value<<" pass="<<texture_ok<<"\n";
        }
    }
    pass&=texture_ok;
    // Foreground/background selection has a fail-closed missing-map path.
    bool matte_ok=false;
    std::vector<uint8_t> matte_pixels(PW*PH);
    for(unsigned y=0;y<PH;++y)for(unsigned x=0;x<PW;++x)matte_pixels[y*PW+x]=x<PW/2?255:0;
    const uint8_t*mp=matte_pixels.data();auto*matte=gs_texture_create(PW,PH,GS_R8,1,&mp,0);
    if(fx&&uniform&&flat&&matte){
        Finish subject;subject.region=3;subject.matte=matte;
        Finish background=subject;background.region=4;
        Finish absent=subject;absent.matte=nullptr;
        auto a=render(fx,uniform,flat,0,1,nullptr,0,0,subject);
        auto b=render(fx,uniform,flat,0,1,nullptr,0,0,background);
        auto c=render(fx,uniform,flat,0,1,nullptr,0,0,absent);
        if(a.size()==uniform_src.size()&&b.size()==a.size()&&c.size()==a.size()){
            auto at=[](const Frame&f,unsigned x){return int(f[(H/2*W+x)*4]);};
            matte_ok=at(a,16)>128&&at(a,112)==128&&at(b,16)==128&&at(b,112)>128&&c==uniform_src;
            std::cout<<"matte subject="<<at(a,16)<<"/"<<at(a,112)
                <<" background="<<at(b,16)<<"/"<<at(b,112)<<" absent_dry="<<(c==uniform_src)<<" pass="<<matte_ok<<"\n";
        }
    }
    Frame translucent(W*H*4);
    std::vector<float> bright_delta(PW*PH*4,.6f);
    for(size_t i=0;i<translucent.size();i+=4){
        const auto x=(i/4)%W;
        const uint8_t alpha=x<W/4?0:(x<3*W/4?128:255);
        translucent[i+3]=alpha;
        for(unsigned c=0;c<3;++c)translucent[i+c]=uint8_t(alpha*.8f);
    }
    const uint8_t*tr=translucent.data(),*dr=reinterpret_cast<const uint8_t*>(bright_delta.data());
    auto*thin=gs_texture_create(W,H,GS_RGBA,1,&tr,0);
    auto*bright=gs_texture_create(PW,PH,GS_RGBA32F,1,&dr,0);
    bool premultiplied=false;
    if(fx&&thin&&bright){
        auto unprotected=render(fx,thin,bright,0);
        Finish protected_finish;protected_finish.peak_protection=1.f;
        auto protected_frame=render(fx,thin,bright,0,1.f,nullptr,0,0,protected_finish);
        auto check=[&](const Frame&f){
            if(f.size()!=translucent.size())return false;
            for(size_t i=0;i<f.size();i+=4){
                if(f[i+3]!=translucent[i+3])return false;
                for(unsigned c=0;c<3;++c)if(f[i+c]>f[i+3])return false;
            }
            return true;
        };
        if(unprotected.size()==translucent.size()&&protected_frame.size()==translucent.size()){
            const auto at=(H/2*W+W/2)*4;
            std::cout<<"semi_alpha="<<int(translucent[at+3])
                <<" no_protection_red="<<int(unprotected[at])
                <<" protected_red="<<int(protected_frame[at])<<"\n";
            premultiplied=check(unprotected)&&check(protected_frame)
                &&unprotected[at]==128&&protected_frame[at]>translucent[at]
                &&protected_frame[at]<unprotected[at];
        }
    }
    if(thin)gs_texture_destroy(thin);
    if(bright)gs_texture_destroy(bright);
    pass&=premultiplied;
    if(matte)gs_texture_destroy(matte);pass&=matte_ok;
    if(tones_image)gs_texture_destroy(tones_image);
    pass&=finishing_ok;
    if(hud_image)gs_texture_destroy(hud_image);pass&=hud_ok;
    if(depth)gs_texture_destroy(depth);if(uniform)gs_texture_destroy(uniform);
    pass &= depth_ok;
    if(flat)gs_texture_destroy(flat);if(residual)gs_texture_destroy(residual);if(image)gs_texture_destroy(image);
    if(fx)gs_effect_destroy(fx);
    obs_leave_graphics();obs_shutdown();return pass?0:1;
}
