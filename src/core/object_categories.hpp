#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sight {
enum class ObjectCategoryMode { All, Only, Exclude };
struct ObjectCategories {
    ObjectCategoryMode mode=ObjectCategoryMode::All;
    std::vector<std::string> names;
    bool valid=true;
    bool operator==(const ObjectCategories&) const=default;
    bool accepts(std::string_view name) const {
        if(!valid)return false;
        if(mode==ObjectCategoryMode::All)return true;
        const bool found=std::find(names.begin(),names.end(),name)!=names.end();
        return mode==ObjectCategoryMode::Only?found:!found;
    }
};
inline ObjectCategories parse_object_categories(int64_t mode,std::string_view input) {
    if(mode==0)return {};
    ObjectCategories result;
    if(mode!=1&&mode!=2){result.valid=false;return result;}
    result.mode=mode==1?ObjectCategoryMode::Only:ObjectCategoryMode::Exclude;
    if(input.empty()||input.size()>4096){result.valid=false;return result;}
    for(;;){
        const auto comma=input.find(',');
        auto name=input.substr(0,comma);
        const auto first=name.find_first_not_of(" \t");
        if(first!=std::string_view::npos)
            name=name.substr(first,name.find_last_not_of(" \t")-first+1);
        if(first==std::string_view::npos||name.size()>128||
           std::any_of(name.begin(),name.end(),[](unsigned char c){return c<32||c==127;})){
            result.valid=false;return result;
        }
        if(std::find(result.names.begin(),result.names.end(),name)==result.names.end()){
            if(result.names.size()>=128){result.valid=false;return result;}
            result.names.emplace_back(name);
        }
        if(comma==std::string_view::npos)break;
        input.remove_prefix(comma+1);
    }
    std::sort(result.names.begin(),result.names.end());
    return result;
}
}
