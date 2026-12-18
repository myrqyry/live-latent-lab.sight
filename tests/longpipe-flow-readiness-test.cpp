#include "core/longpipe-flow.hpp"
#include <iostream>
#include <string_view>

int main(int argc,char**argv)
{
    if(argc!=3)return 2;
    sight::LongpipeFlow flow;
    auto has=[&](std::string_view word){return flow.status().find(word)!=std::string::npos;};
    auto check=[&](const char* name,bool result){
        std::cout<<name<<" "<<result<<" — "<<flow.status()<<"\n";
        return result;
    };
    flow.load("",384,240,false,false);
    bool ok=check("no flow",!flow.ready()&&has("No Longpipe flow selected"));
    flow.load(argv[1],384,240,false,false);
    ok&=check("matching canvas",flow.ready()&&flow.runs()==0&&has("XS landscape")&&has("384x240"));
    ok&=check("retention gate",flow.detail(0).find("not running")!=std::string::npos&&
        flow.detail(.6f).find("not running")==std::string::npos);
    flow.load(argv[1],240,384,false,false);
    ok&=check("wrong orientation",!flow.ready()&&flow.runs()==0&&has("XS portrait")&&has("240x384")&&has("ordinary stabilization"));
    flow.load(argv[1],640,400,false,false);
    ok&=check("wrong tier",!flow.ready()&&flow.runs()==0&&has("Large landscape")&&has("640x400")&&has("ordinary stabilization"));
    flow.load(argv[2],384,240,false,false);
    ok&=check("matte selected as flow",!flow.ready()&&flow.runs()==0&&has("XS landscape")&&has("frames")&&has("ordinary stabilization"));
    flow.load(argv[1],384,240,false,false);
    ok&=check("restored pair",flow.ready()&&has("XS landscape"));
    flow.load("",384,240,false,false);
    ok&=check("cleared selection",!flow.ready()&&flow.runs()==0&&has("No Longpipe flow selected"));
    return ok?0:1;
}
