#include "../src/core/render-pressure-cadence.hpp"
#include <cstdio>
#define CHECK(x) do{if(!(x)){std::fprintf(stderr,"failed %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(){
 using namespace std::chrono_literals;
 using Policy=sight::RenderPressureCadence;
 Policy p;
 auto t=Policy::Clock::time_point{}+1s;
 CHECK(!p.observe(89.,t));
 CHECK(p.observe(90.,t));
 CHECK(p.observe(85.,t+250ms));
 CHECK(p.observe(79.,t+500ms));
 CHECK(p.observe(79.,t+749ms));
 CHECK(p.observe(79.,t+750ms));
 CHECK(!p.observe(79.,t+1000ms));
 CHECK(p.observe(100.,t+1100ms));
 CHECK(!p.observe(std::nullopt,t+1200ms));
 CHECK(!p.observe(89.,t+1300ms));
 CHECK(p.observe(90.,t+1400ms));
 p.reset();
 CHECK(!p.observe(85.,t+1500ms));
 // Neural governor: sustained pressure, slow recovery, no override of a lower manual ceiling.
 sight::NeuralPressureGovernor g;
 CHECK(g.observe(95.,t)==0);
 CHECK(g.observe(95.,t+1s)==0);
 CHECK(g.observe(95.,t+2s)==0);
 CHECK(g.observe(95.,t+3s)==10);
 CHECK(g.observe(85.,t+4s)==10);
 CHECK(g.observe(75.,t+5s)==10);
 for(int i=6;i<=14;++i) CHECK(g.observe(75.,t+std::chrono::seconds(i))==10);
 CHECK(g.observe(75.,t+15s)==0);
 CHECK(g.observe(95.,t+16s)==0);
 CHECK(g.observe(85.,t+17s)==0);
 CHECK(g.observe(95.,t+18s)==0);
 CHECK(g.observe(95.,t+19s)==0);
 CHECK(g.observe(95.,t+20s)==0);
 CHECK(g.observe(95.,t+21s)==10);
 CHECK(g.observe(std::nullopt,t+22s)==0);
 CHECK(g.observe(95.,t+23s)==0);
 CHECK(g.observe(95.,t+30s)==0); // unsampled interval is not sustained pressure
 CHECK(sight::combine_inference_limits(0,10)==10);
 CHECK(sight::combine_inference_limits(5,10)==5);
 CHECK(sight::combine_inference_limits(30,10)==10);
 CHECK(sight::combine_inference_limits(30,0)==30);
 sight::FrameMissPressure missed;
 CHECK(!missed.observe({100,20},t)); // historical misses are not current pressure
 CHECK(missed.observe({130,20},t+1s)==0.);
 CHECK(missed.observe({160,21},t+2s)==100.);
 CHECK(!missed.observe({160,21},t+3s)); // idle counter
 CHECK(!missed.observe({3,0},t+4s)); // reset/wrap
 CHECK(missed.observe({33,0},t+5s)==0.);
 CHECK(!missed.observe({33,1},t+6s)); // inconsistent snapshots
 CHECK(!missed.observe({63,2},t+9s)); // stale interval
 CHECK(sight::merge_pressure(20.,100.)==100.);
 CHECK(sight::merge_pressure(95.,0.)==95.);
 CHECK(sight::merge_pressure(std::nullopt,100.)==100.);
 CHECK(!sight::merge_pressure(std::nullopt,std::nullopt));
 CHECK(sight::adaptive_neural_edge(640,1920,false)==640);
 CHECK(sight::adaptive_neural_edge(640,1920,true)==320);
 CHECK(sight::adaptive_neural_edge(960,1920,true)==640);
 CHECK(sight::adaptive_neural_edge(1280,1920,true)==960);
 CHECK(sight::adaptive_neural_edge(0,1920,true)==1280);
 CHECK(sight::adaptive_neural_edge(0,640,true)==320);
 CHECK(sight::adaptive_neural_edge(1280,800,true)==640);
 CHECK(sight::adaptive_neural_edge(320,1920,true)==320);
 CHECK(sight::adaptive_neural_edge(0,200,true)==200);
 CHECK(sight::adaptive_neural_edge(0,1920,false)==1920);
 CHECK(sight::adaptive_neural_edge(640,640,true,40)==640); // 320 proxy would be below worker minimum
 CHECK(sight::adaptive_neural_edge(640,640,true,66)==320);
 return 0;
}
