#include "core/mlvc_tensor_bus.hpp"
#include <cassert>
#include <iostream>
using namespace sight::mlvc;
int main(){
    TensorBus bus;
    sight_tensor_v1 out{.abi_version=1,.struct_size=sizeof(out)};
    uint8_t bytes[16]{};
    auto read=[&](uint32_t kind,uint64_t g,uint64_t p,uint64_t now,size_t n=16){
        return bus.read(out,bytes,n,kind,g,p,now,500000000);
    };
    assert(!read(2,1,1,10));
    auto item=std::make_shared<TensorPublication>();
    item->meta={.abi_version=1,.struct_size=sizeof(out),.kind=2,.dtype=1,.channels=1,.height=2,.width=2,.bytes=16,.sequence=1,.published_ns=100};
    item->generation=1;item->presentation=1;item->data.assign(16,42);
    bus.publish(std::move(item));
    assert(read(2,1,1,101)&&out.sequence==1&&bytes[15]==42);
    assert(!read(3,1,1,101)&&out.sequence==0);
    assert(!read(2,2,1,101)&&out.sequence==0);
    assert(!read(2,1,2,101)&&out.sequence==0);
    assert(!bus.read(out,bytes,16,2,1,1,101,500000000,8)&&out.sequence==0);
    assert(!read(2,1,1,500000101)&&out.sequence==0);
    assert(!read(2,1,1,99)&&out.sequence==0);
    bytes[0]=91;
    assert(!read(2,1,1,101,15)&&bytes[0]==91&&out.sequence==0);
    out.abi_version=2;assert(!read(2,1,1,101)&&out.abi_version==2);
    out.abi_version=1;
    bus.clear();assert(!read(2,1,1,101));
    std::cout<<"MLVC_TENSOR_BUS_UNIT_PASS=1\n";
}
