#include "core/mlvc_tensor_preview.hpp"
#include <cassert>
#include <iostream>
using namespace sight::mlvc;
using namespace mlvc_live;
int main(){
    TensorSnapshot t; t.header={Residual0,Int32,2,1,2,16};
    int32_t values[]={-4,4,0,2};
    t.bytes.resize(sizeof(values));std::memcpy(t.bytes.data(),values,sizeof(values));
    std::vector<uint8_t> image;
    assert(preview_tensor(t,0,4,4,2,image));
    assert(image.size()==32&&image[2]>image[0]&&image[8]>image[10]&&image[3]==255);
    assert(preview_tensor(t,1,4,4,2,image)&&image[0]==128&&image[1]==128&&image[2]==128);
    assert(preview_tensor(t,99,4,4,2,image)&&image[0]==128);
    assert(!preview_tensor(t,0,0,4,2,image)&&image.empty());
    t.header={ReferenceOut,Float16,1,1,3,6};
    uint16_t half[]={0xbc00,0,0x3c00};t.bytes.resize(6);std::memcpy(t.bytes.data(),half,6);
    assert(preview_tensor(t,0,1,3,1,image)&&image[2]>image[0]&&image[4]==128&&image[8]>image[10]);
    half[0]=0x7c00;std::memcpy(t.bytes.data(),half,6);
    assert(!preview_tensor(t,0,1,3,1,image)&&image.empty());
    std::cout<<"MLVC_PREVIEW_UNIT_PASS=1\n";
}
