#pragma once
#include "core/sight_tensor_v1.h"
#include <vector>
#include <memory>
#include <mutex>
#include <cstring>
namespace sight::mlvc {
struct TensorPublication {
    sight_tensor_v1 meta{};
    uint64_t generation=0,presentation=0,configuration=0;
    std::vector<uint8_t> data;
};
class TensorBus {
    std::mutex mutex_;
    std::shared_ptr<const TensorPublication> latest_;
public:
    void publish(std::shared_ptr<const TensorPublication> item){
        std::lock_guard lock(mutex_);latest_=std::move(item);
    }
    void clear(){publish({});}
    bool read(sight_tensor_v1& out,void* data,size_t capacity,uint32_t kind,uint64_t generation,
              uint64_t presentation,uint64_t now,uint64_t age,uint64_t configuration=0){
        if(out.abi_version!=SIGHT_TENSOR_ABI_V1||out.struct_size!=sizeof(out))return false;
        out={};out.abi_version=SIGHT_TENSOR_ABI_V1;out.struct_size=sizeof(out);
        std::shared_ptr<const TensorPublication> item;
        {std::unique_lock lock(mutex_,std::try_to_lock);if(!lock)return false;item=latest_;}
        if(!item||!data||kind!=item->meta.kind||generation!=item->generation||
           presentation!=item->presentation||configuration!=item->configuration||now<item->meta.published_ns||
           now-item->meta.published_ns>age||item->data.empty()||
           item->data.size()>SIGHT_TENSOR_MAX_BYTES||item->data.size()>capacity||
           item->meta.bytes!=item->data.size())return false;
        std::memcpy(data,item->data.data(),item->data.size());
        out=item->meta;return true;
    }
};
}
