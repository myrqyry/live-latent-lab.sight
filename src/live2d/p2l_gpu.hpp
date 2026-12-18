#pragma once
// CPU-owned immutable geometry and pose snapshots; all GS resources belong
// to the graphics callback. Normal-over and legacy Cubism blends only.
#include <obs-module.h>
#include <graphics/graphics.h>
#include "vrm/vendor/stb_image.h"
#include <p2l_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace sight::p2l_gpu {
struct Page { uint32_t w=0,h=0; std::vector<uint8_t> pixels; };
struct Mesh {
    uint32_t texture=0,vertex_count=0;
    bool cull=false,invert=false;
    int blend=P2L_BLEND_NORMAL;
    int mask=-1;
    std::vector<uint32_t> indices;
    std::vector<float> uv;
};
struct Model {
    std::vector<Page> pages;
    std::vector<Mesh> meshes;
    std::vector<std::vector<uint32_t>> masks;
};
struct PoseMesh {
    std::vector<float> xy;
    float opacity=0;
    std::array<float,3> multiply{1,1,1},screen{0,0,0};
};
struct Pose {
    std::shared_ptr<const Model> model;
    std::vector<PoseMesh> meshes;
    std::vector<int32_t> order;
};
template<class R> std::shared_ptr<const Model> load(R& r){
    auto out=std::make_shared<Model>();
    const auto count=r.p2l_mesh_count(r.rig),pages=r.p2l_texture_count(r.rig);
    if(!count||count>512||!pages||pages>8)return {};
    size_t total_pixels=0,total_indices=0,total_vertices=0;
    for(uint32_t i=0;i<pages;++i){
        size_t n=0;uint32_t w=0,h=0;
        const auto* png=r.p2l_texture_png(r.rig,i,&n,&w,&h);
        if(!png||!n||n>64*1024*1024||!w||!h||w>4096||h>4096||size_t(w)*h>16777216-total_pixels)return {};
        int iw=0,ih=0,channels=0;
        if(!stbi_info_from_memory(png,int(n),&iw,&ih,&channels)||iw!=int(w)||ih!=int(h))return {};
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> decoded(stbi_load_from_memory(png,int(n),&iw,&ih,&channels,4),stbi_image_free);
        if(!decoded||iw!=int(w)||ih!=int(h))return {};
        Page p;p.w=w;p.h=h;p.pixels.assign(decoded.get(),decoded.get()+size_t(w)*h*4);
        // Reference rasterizer bilinearly interpolates premultiplied texels.
        for(size_t k=0;k<p.pixels.size();k+=4)
            for(unsigned c=0;c<3;++c)p.pixels[k+c]=uint8_t((unsigned(p.pixels[k+c])*p.pixels[k+3]+127)/255);
        total_pixels+=size_t(w)*h;out->pages.push_back(std::move(p));
    }
    for(uint32_t i=0;i<count;++i){
        Mesh m;
        m.blend=r.p2l_mesh_blend(r.rig,i,&m.cull);
        const auto alpha=r.p2l_mesh_alpha_blend(r.rig,i);
        // The ABI defines legacy Cubism add/multiply to ignore alpha mode.
        // Extended W3C color modes and non-over normal alpha still fall back.
        if(alpha<P2L_ALPHA_OVER||alpha>P2L_ALPHA_DISJOINT_OVER||
           !((m.blend==P2L_BLEND_NORMAL&&alpha==P2L_ALPHA_OVER)||
             m.blend==P2L_BLEND_CUBISM_ADD||m.blend==P2L_BLEND_CUBISM_MULTIPLY))return {};
        const int32_t page=r.p2l_mesh_texture(r.rig,i);
        m.vertex_count=r.p2l_mesh_vertex_count(r.rig,i);
        uint32_t n=0;const auto* idx=r.p2l_mesh_indices(r.rig,i,&n);
        const auto* uv=r.p2l_mesh_uvs(r.rig,i);
        if(!n){out->meshes.push_back(std::move(m));continue;}
        if(page<0||uint32_t(page)>=pages||!idx||!uv||!m.vertex_count||m.vertex_count>100000||m.vertex_count>300000-total_vertices||n%3||n>300000-total_indices)return {};
        m.texture=uint32_t(page);
        m.indices.assign(idx,idx+n);m.uv.assign(uv,uv+size_t(m.vertex_count)*2);
        if(std::any_of(m.indices.begin(),m.indices.end(),[&](uint32_t v){return v>=m.vertex_count;})||
           std::any_of(m.uv.begin(),m.uv.end(),[](float v){return !std::isfinite(v);}))return {};
        const auto nm=r.p2l_mesh_masks(r.rig,i,nullptr,0,&m.invert);
        if(nm>64)return {};
        if(nm){
            std::vector<uint32_t> ids(nm);
            if(r.p2l_mesh_masks(r.rig,i,ids.data(),nm,&m.invert)!=nm||
               std::any_of(ids.begin(),ids.end(),[&](uint32_t v){return v>=count;}))return {};
            auto it=std::find(out->masks.begin(),out->masks.end(),ids);
            if(it==out->masks.end()){
                if(out->masks.size()>=16)return {};
                m.mask=int(out->masks.size());out->masks.push_back(std::move(ids));
            }else m.mask=int(it-out->masks.begin());
        }
        total_indices+=n;total_vertices+=m.vertex_count;out->meshes.push_back(std::move(m));
    }
    return out;
}
template<class R> std::shared_ptr<const Pose> snapshot(R& r,std::shared_ptr<const Model> model,uint32_t w,uint32_t h){
    auto p=std::make_shared<Pose>();p->model=std::move(model);
    const auto& m=*p->model;
    const auto n=r.p2l_render_commands(r.rig,nullptr,0);
    if(n>m.meshes.size())return {};
    p->order.resize(n);
    if(r.p2l_render_commands(r.rig,p->order.data(),n)!=n)return {};
    for(auto id:p->order)if(id<0||size_t(id)>=m.meshes.size())return {};
    const float scale=std::min(w/r.cw,h/r.ch);
    const float tx=(w-r.cw*scale)*.5f,ty=(h-r.ch*scale)*.5f;
    for(uint32_t i=0;i<m.meshes.size();++i){
        const auto& mesh=m.meshes[i];PoseMesh x;
        if(mesh.indices.empty()){p->meshes.push_back(std::move(x));continue;}
        const float* v=r.p2l_mesh_vertices(r.rig,i);
        if(!v)return {};
        x.opacity=r.p2l_mesh_opacity(r.rig,i);
        r.p2l_mesh_colors(r.rig,i,x.multiply.data(),x.screen.data());
        if(!std::isfinite(x.opacity))return {};
        for(float c:x.multiply)if(!std::isfinite(c))return {};
        for(float c:x.screen)if(!std::isfinite(c))return {};
        // One position per unique mesh vertex. The immutable index
        // buffer is uploaded once by Graphics, and culling is per primitive.
        x.xy.resize(size_t(mesh.vertex_count)*2);
        for(size_t k=0;k<mesh.vertex_count;++k){
            float px=(v[k*2]*scale+tx)/w,py=(v[k*2+1]*scale+ty)/h;
            if(!std::isfinite(px)||!std::isfinite(py)||std::abs(px)>10000||std::abs(py)>10000)return {};
            x.xy[k*2]=px;x.xy[k*2+1]=py;
        }
        p->meshes.push_back(std::move(x));
    }
    return p;
}
inline constexpr char shader[]=R"EFFECT(
uniform float4x4 ViewProj;
uniform texture2d atlas;
uniform texture2d clip_image;
uniform float opacity;
uniform float4 multiply_color;
uniform float4 screen_color;
uniform int clip_mode;
sampler_state linear_clamp {Filter=Linear;AddressU=Clamp;AddressV=Clamp;};
struct Vert {float4 pos:POSITION;float2 uv:TEXCOORD0;};
struct Out {float4 pos:POSITION;float2 uv:TEXCOORD0;float2 screen_uv:TEXCOORD1;};
Out VS(Vert v){Out o;o.pos=mul(float4(v.pos.xyz,1),ViewProj);o.uv=v.uv;o.screen_uv=v.pos.xy;return o;}
float4 Mask(Out v):TARGET {
    float a=atlas.Sample(linear_clamp,v.uv).a;
    return float4(a,a,a,a);
}
float4 Color(Out v):TARGET {
    float4 c=atlas.Sample(linear_clamp,v.uv);
    c.rgb=c.rgb*multiply_color.rgb;
    c.rgb=c.rgb+screen_color.rgb*c.a-c.rgb*screen_color.rgb;
    float mask=1.0;
    if(clip_mode!=0){
        mask=clip_image.Sample(linear_clamp,v.screen_uv).a;
        if(clip_mode==2)mask=1-mask;
    }
    return saturate(c)*saturate(opacity)*mask;
}
// The reference RGBA8 exporter discards color at zero alpha. Preserve
// internal additive color until ALL mesh compositing has finished.
float4 Present(Out v):TARGET {
    float4 c=atlas.Sample(linear_clamp,v.uv);
    return c.a>0.0?c:float4(0.0,0.0,0.0,0.0);
}
technique PresentDraw {pass {vertex_shader=VS(v);pixel_shader=Present(v);}}
technique MaskDraw {pass {vertex_shader=VS(v);pixel_shader=Mask(v);}}
technique Draw {pass {vertex_shader=VS(v);pixel_shader=Color(v);}}
)EFFECT";
class Graphics {
    std::vector<gs_texture_t*> images;
    std::vector<gs_vertbuffer_t*> streams;
    std::vector<gs_indexbuffer_t*> index_buffers;
    struct Uniforms {
        gs_eparam_t *atlas=nullptr,*clip_image=nullptr,*opacity=nullptr,
            *multiply=nullptr,*screen=nullptr,*clip_mode=nullptr;
    } uniforms;
    std::vector<gs_texrender_t*> masks;
    gs_effect_t* effect=nullptr;
    gs_texrender_t* target=nullptr;
public:
    std::shared_ptr<const Model> model;
    ~Graphics(){
        for(auto* x:images)if(x)gs_texture_destroy(x);
        for(auto* x:streams)if(x)gs_vertexbuffer_destroy(x);
        for(auto* x:index_buffers)if(x)gs_indexbuffer_destroy(x);
        for(auto* x:masks)if(x)gs_texrender_destroy(x);
        if(effect)gs_effect_destroy(effect);
        if(target)gs_texrender_destroy(target);
    }
    bool init(std::shared_ptr<const Model> source){
        model=std::move(source);
        char* err=nullptr;effect=gs_effect_create(shader,"sight-p2l-mesh.effect",&err);
        if(err){blog(LOG_WARNING,"[Sight/P2L] %s",err);bfree(err);}
        if(!effect)return false;
        auto param=[&](const char* name){return gs_effect_get_param_by_name(effect,name);};
        uniforms={param("atlas"),param("clip_image"),param("opacity"),param("multiply_color"),param("screen_color"),param("clip_mode")};
        if(!uniforms.atlas||!uniforms.clip_image||!uniforms.opacity||
           !uniforms.multiply||!uniforms.screen||!uniforms.clip_mode)return false;
        target=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
        if(!target)return false;
        for(const auto& p:model->pages){
            const uint8_t* pixels=p.pixels.data();
            auto* t=gs_texture_create(p.w,p.h,GS_RGBA,1,&pixels,0);
            if(!t)return false;images.push_back(t);
        }
        size_t uploaded_vertices=0,uploaded_indices=0;
        for(const auto& m:model->meshes){
            if(m.indices.empty()){streams.push_back(nullptr);index_buffers.push_back(nullptr);continue;}
            auto* v=gs_vbdata_create();v->num=m.vertex_count;
            v->points=static_cast<vec3*>(bzalloc(v->num*sizeof(vec3)));
            v->num_tex=1;v->tvarray=static_cast<gs_tvertarray*>(bzalloc(sizeof(gs_tvertarray)));
            v->tvarray[0].width=2;v->tvarray[0].array=bzalloc(v->num*sizeof(vec2));
            auto* uv=static_cast<vec2*>(v->tvarray[0].array);
            for(size_t i=0;i<v->num;++i)vec2_set(uv+i,m.uv[i*2],m.uv[i*2+1]);
            auto* buffer=gs_vertexbuffer_create(v,GS_DYNAMIC);
            if(!buffer)return false;streams.push_back(buffer);
            auto* indices=bmalloc(m.indices.size()*sizeof(uint32_t));
            std::memcpy(indices,m.indices.data(),m.indices.size()*sizeof(uint32_t));
            auto* ib=gs_indexbuffer_create(GS_UNSIGNED_LONG,indices,m.indices.size(),0);
            if(!ib)return false;
            index_buffers.push_back(ib);
            uploaded_vertices+=gs_vertexbuffer_get_data(buffer)->num;
            uploaded_indices+=gs_indexbuffer_get_num_indices(ib);
        }
        for(size_t i=0;i<model->masks.size();++i){
            auto* rt=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
            if(!rt)return false;masks.push_back(rt);
        }
        blog(LOG_INFO,"[Sight/P2L] SIGHT_P2L_INDEXED vertices=%zu indices=%zu",uploaded_vertices,uploaded_indices);
        return true;
    }
    bool update(const Pose& p,uint32_t w,uint32_t h){
        if(p.model!=model||p.meshes.size()!=streams.size())return false;
        for(size_t i=0;i<streams.size();++i){
            if(!streams[i])continue;
            auto* data=gs_vertexbuffer_get_data(streams[i]);
            const auto& xy=p.meshes[i].xy;
            if(xy.size()!=data->num*2)return false;
            for(size_t j=0;j<data->num;++j)vec3_set(data->points+j,xy[j*2],xy[j*2+1],0);
            gs_vertexbuffer_flush(streams[i]);
        }
        auto begin=[&](gs_texrender_t* rt){
            gs_texrender_reset(rt);if(!gs_texrender_begin(rt,w,h))return false;
            vec4 clear{};gs_clear(GS_CLEAR_COLOR,&clear,0,0);
            gs_matrix_push();gs_matrix_identity();gs_projection_push();gs_ortho(0,1,0,1,-100,100);
            return true;
        };
        auto end=[&](gs_texrender_t* rt){
            gs_load_indexbuffer(nullptr);gs_load_vertexbuffer(nullptr);gs_projection_pop();gs_matrix_pop();gs_texrender_end(rt);
        };
        auto mesh=[&](size_t i,const char* pass){
            if(!streams[i])return;
            gs_load_vertexbuffer(streams[i]);gs_load_indexbuffer(index_buffers[i]);
            // Canvas Y increases downwards; the reference accepts negative
            // signed area. GS front faces under the render-target projection
            // must match that convention (including the mask pass).
            gs_set_cull_mode(model->meshes[i].cull?GS_BACK:GS_NEITHER);
            gs_effect_set_texture(uniforms.atlas,images[model->meshes[i].texture]);
            while(gs_effect_loop(effect,pass))gs_draw(GS_TRIS,0,uint32_t(model->meshes[i].indices.size()));
        };
        gs_blend_state_push();gs_enable_blending(true);gs_blend_function(GS_BLEND_ONE,GS_BLEND_INVSRCALPHA);
        const auto old_cull=gs_get_cull_mode();gs_set_cull_mode(GS_NEITHER);
        bool ok=true;
        for(size_t i=0;i<masks.size();++i){
            if(!begin(masks[i])){ok=false;break;}
            for(auto j:model->masks[i])mesh(j,"MaskDraw");
            end(masks[i]);
        }
        if(ok){
            ok=begin(target);
            if(ok){
                for(auto i:p.order){
                    const auto& m=model->meshes[i];const auto& x=p.meshes[i];
                    if(!streams[i]||x.opacity<=0)continue;
                    gs_effect_set_float(uniforms.opacity,x.opacity);
                    vec4 mul,screen;vec4_set(&mul,x.multiply[0],x.multiply[1],x.multiply[2],1);
                    vec4_set(&screen,x.screen[0],x.screen[1],x.screen[2],1);
                    gs_effect_set_vec4(uniforms.multiply,&mul);gs_effect_set_vec4(uniforms.screen,&screen);
                    gs_effect_set_int(uniforms.clip_mode,m.mask<0?0:m.invert?2:1);
                    gs_effect_set_texture(uniforms.clip_image,m.mask<0?images[m.texture]:gs_texrender_get_texture(masks[m.mask]));
                    if(m.blend==P2L_BLEND_CUBISM_ADD)
                        gs_blend_function_separate(GS_BLEND_ONE,GS_BLEND_ONE,GS_BLEND_ZERO,GS_BLEND_ONE);
                    else if(m.blend==P2L_BLEND_CUBISM_MULTIPLY)
                        gs_blend_function_separate(GS_BLEND_DSTCOLOR,GS_BLEND_INVSRCALPHA,GS_BLEND_ZERO,GS_BLEND_ONE);
                    else
                        gs_blend_function(GS_BLEND_ONE,GS_BLEND_INVSRCALPHA);
                    mesh(i,"Draw");
                }
                end(target);
            }
        }
        gs_set_cull_mode(old_cull);gs_blend_state_pop();return ok;
    }
    void present(uint32_t w,uint32_t h){
        auto* t=gs_texrender_get_texture(target);if(!t)return;
        gs_blend_state_push();gs_enable_blending(true);gs_blend_function(GS_BLEND_ONE,GS_BLEND_INVSRCALPHA);
        gs_effect_set_texture(uniforms.atlas,t);
        while(gs_effect_loop(effect,"PresentDraw"))gs_draw_sprite(t,0,w,h);
        gs_blend_state_pop();
    }
};
}
