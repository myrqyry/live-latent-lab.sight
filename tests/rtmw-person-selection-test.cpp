#include "core/rtmw-person-selection.hpp"
#include <cstdio>
#include <limits>
using namespace sight;
#define CHECK(x) do { if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;} }while(false)

ObjectDetection person(float cx,float score,int category=0)
{
    return {cx-.05f,.30f,.10f,.40f,score,"person",category};
}

int main()
{
    RtmwPersonSelector s;
    auto pick=[&](RtmwPersonSelection mode,int64_t at,std::initializer_list<ObjectDetection> boxes){
        return s.select({boxes.begin(),boxes.size()},at,mode);
    };
    const auto high=RtmwPersonSelection::HighestConfidence;
    const auto centered=RtmwPersonSelection::NearestCenter;
    const auto lock=RtmwPersonSelection::LockSubject;
    CHECK(pick(high,0,{person(.91f,.9f),person(.54f,.5f)})==0);
    CHECK(pick(high,1,{person(.91f,.9f),person(.54f,.9f)})==0); // default tie remains first
    CHECK(pick(centered,2,{person(.91f,.9f),person(.54f,.5f)})==1);
    CHECK(pick(centered,3,{person(.6f,.8f),person(.4f,.6f)})==0);
    auto dog=person(.50f,.99f);dog.label="dog";
    auto broken=person(.50f,.99f);broken.w=std::numeric_limits<float>::quiet_NaN();
    CHECK(pick(centered,4,{dog,broken,person(.7f,.6f)})==2);
    CHECK(!pick(high,5,{dog,broken}));
    CHECK(pick(lock,100,{person(.78f,.95f),person(.49f,.55f)})==1);
    CHECK(pick(lock,130,{person(.73f,.98f),person(.53f,.50f)})==1);
    CHECK(pick(lock,160,{person(.57f,.50f),person(.68f,.99f)})==0); // fluctuating confidence/order
    CHECK(pick(lock,190,{person(.61f,.51f),person(.65f,.97f)})==0);
    CHECK(pick(lock,220,{person(.60f,.99f),person(.65f,.55f)})==1); // crossing
    CHECK(!pick(lock,250,{person(.40f,.99f)})); // brief loss: do not substitute another subject
    CHECK(pick(lock,300,{person(.40f,.98f),person(.72f,.57f)})==1);
    CHECK(!pick(lock,350,{}));
    CHECK(pick(lock,1100,{person(.13f,.99f),person(.45f,.57f)})==1); // expired: recenter
    CHECK(!pick(lock,1110,{person(.9f,.97f)}));
    s.reset();
    CHECK(pick(lock,1120,{person(.9f,.97f)})==0); // source/geometry change
    CHECK(pick(lock,0,{person(.2f,.91f)})==0); // restarted clock
    std::puts("RTMW_SUBJECT_SELECTION_PASS=1");
}
