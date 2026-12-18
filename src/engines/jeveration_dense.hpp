#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace lll::engines::jeveration {
enum class DenseTask {seg,depth,normal};
inline int dense_channels(DenseTask t){
 switch(t){case DenseTask::seg:return 13;case DenseTask::depth:return 1;case DenseTask::normal:return 3;}
 throw std::runtime_error("Unsupported dense task");
}
inline const char* dense_name(DenseTask t){
 switch(t){case DenseTask::seg:return "seg";case DenseTask::depth:return "depth";case DenseTask::normal:return "normal";}
 throw std::runtime_error("Unsupported dense task");
}
inline const char* dense_instruction(DenseTask t){
 switch(t){
 case DenseTask::seg:return "Segment the image: give every pixel one of these classes: bed, books, ceiling, chair, floor, furniture, objects, picture, sofa, table, tv, wall, window.";
 case DenseTask::depth:return "Estimate the depth of every pixel of the image, in meters.";
 case DenseTask::normal:return "Estimate the surface normal of every pixel of the image.";
 }
 throw std::runtime_error("Unsupported dense task");
}
inline bool dense_dimensions(int w,int h){return w>0&&h>0&&w<=4096&&h<=4096&&int64_t(w)*h<=4096*2160;}
struct Sample {int a,b;float f;};
inline Sample sample_axis(int i,int source,int dest){
 float p=std::clamp((float(i)+.5f)*(float(source)/dest)-.5f,0.f,float(source-1));
 int a=int(p);return {a,std::min(a+1,source-1),p-a};
}
inline std::vector<float> dense_patchify(const std::vector<uint8_t>& rgb,int w,int h){
 if(!dense_dimensions(w,h)||rgb.size()!=size_t(w)*h*3)throw std::runtime_error("Invalid dense RGB dimensions");
 constexpr int W=768,H=576;
 std::vector<uint8_t> resized(W*H*3);
 for(int y=0;y<H;y++){auto v=sample_axis(y,h,H);
  for(int x=0;x<W;x++){auto u=sample_axis(x,w,W);
   for(int c=0;c<3;c++){
    auto a=rgb[(v.a*w+u.a)*3+c]*(1-u.f)+rgb[(v.a*w+u.b)*3+c]*u.f;
    auto b=rgb[(v.b*w+u.a)*3+c]*(1-u.f)+rgb[(v.b*w+u.b)*3+c]*u.f;
    float value=a*(1-v.f)+b*v.f;
    int n=int(value);float f=value-n;
    resized[(y*W+x)*3+c]=uint8_t(n+(f>.5f||(f==.5f&&(n&1))));
   }
  }
 }
 std::vector<float> out(1728*1536);size_t i=0;
 for(int r=0;r<36;r+=2)for(int c=0;c<48;c+=2)
 for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
 for(int ch=0;ch<3;ch++)for(int frame=0;frame<2;frame++)
 for(int y=0;y<16;y++)for(int x=0;x<16;x++)
  out[i++]=float(resized[((r+dy)*16+y)*W*3+((c+dx)*16+x)*3+ch])/127.5f-1.f;
 return out;
}
inline std::vector<int64_t> dense_positions(int64_t text){
 constexpr int64_t q=432,head=4,cols=24;
 auto prefix=text+q,length=prefix+q;
 if(text<15||text>160)throw std::runtime_error("Unsupported dense sequence");
 std::vector<int64_t> p(3*length);
 for(int axis=0;axis<3;axis++)for(int64_t i=0;i<length;i++){
  auto v=i;
  if(i>=head&&i<head+q){auto cell=i-head;v=head+(axis==0?0:axis==1?cell/cols:cell%cols);}
  else if(i>=head+q&&i<prefix)v=head+cols+i-head-q;
  else if(i>=prefix){auto cell=i-prefix;v=axis==0?cols+text:head+(axis==1?cell/cols:cell%cols);}
  p[axis*length+i]=v;
 }
 return p;
}
// CHW raw logits: tent-weighted overlap/add, then half-pixel resize.
inline std::vector<float> assemble_dense(const std::vector<float>& windows,int channels,int w,int h){
 if(!dense_dimensions(w,h)||(channels!=1&&channels!=3&&channels!=13)||windows.size()!=432*256*size_t(channels)||
    !std::all_of(windows.begin(),windows.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Invalid dense windows");
 constexpr int W=192,H=144,PW=200,PH=152;
 std::vector<float> num(PW*PH*channels),den(PW*PH);
 float tent[16];for(int k=0;k<16;k++)tent[k]=1-std::abs(k+.5f-8)/8;
 for(int r=0;r<18;r++)for(int c=0;c<24;c++)for(int y=0;y<16;y++)for(int x=0;x<16;x++){
  float weight=tent[y]*tent[x];int pos=(r*8+y)*PW+c*8+x;
  den[pos]+=weight;
  for(int ch=0;ch<channels;ch++)num[pos*channels+ch]+=windows[(((r*24+c)*16+y)*16+x)*channels+ch]*weight;
 }
 std::vector<float> raw(size_t(w)*h*channels);
 auto at=[&](int y,int x,int ch){int p=(y+4)*PW+x+4;return num[p*channels+ch]/den[p];};
 for(int y=0;y<h;y++){auto v=sample_axis(y,H,h);for(int x=0;x<w;x++){auto u=sample_axis(x,W,w);
  for(int ch=0;ch<channels;ch++){
   float a=at(v.a,u.a,ch)*(1-u.f)+at(v.a,u.b,ch)*u.f,b=at(v.b,u.a,ch)*(1-u.f)+at(v.b,u.b,ch)*u.f;
   raw[(size_t(ch)*h+y)*w+x]=a*(1-v.f)+b*v.f;
  }
 }}
 return raw;
}
// Pixel-interleaved typed values: class indices, metric depth or XYZ normals.
inline std::vector<float> convert_dense(DenseTask task,const std::vector<float>& raw,int w,int h){
 int channels=dense_channels(task);size_t n=size_t(w)*h;
 if(!dense_dimensions(w,h)||raw.size()!=n*channels||!std::all_of(raw.begin(),raw.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Invalid dense raw map");
 std::vector<float> out(n*(task==DenseTask::normal?3:1));
 for(size_t i=0;i<n;i++){
  if(task==DenseTask::seg){int best=0;for(int j=1;j<channels;j++)if(raw[j*n+i]>raw[best*n+i])best=j;out[i]=float(best);}
  else if(task==DenseTask::depth)out[i]=std::exp(std::clamp(raw[i],-5.f,5.f));
  else{float x=raw[i],y=raw[n+i],z=raw[2*n+i],d=std::max(std::sqrt(x*x+y*y+z*z),1e-12f);out[3*i]=x/d;out[3*i+1]=y/d;out[3*i+2]=z/d;}
 }
 return out;
}
}
