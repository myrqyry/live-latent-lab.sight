#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <optional>
#include <vector>
namespace lll::engines::jeveration {
// Task IDs and default wording from the pinned official config.py / pipeline.py.
enum class EditTask : int64_t { edge=1, depth=2, colorize=3, style=4 };
inline bool valid_edit_task(EditTask task){
    switch(task){case EditTask::edge:case EditTask::depth:case EditTask::colorize:case EditTask::style:return true;}
    return false;
}
inline std::optional<EditTask> task_for_mode(std::string_view mode){
    if(mode=="hed")return EditTask::edge;
    if(mode=="depth")return EditTask::depth;
    if(mode=="colorize")return EditTask::colorize;
    if(mode=="style")return EditTask::style;
    return std::nullopt;
}
// Match PIL RGB -> L luminance conversion used by official colorize preprocessing.
// The same conditioned pixels must reach both vision and source decoder.
inline std::vector<uint8_t> condition_source_rgb(EditTask task,const std::vector<uint8_t>& rgb){
    if(!valid_edit_task(task)||rgb.empty()||rgb.size()%3!=0)throw std::runtime_error("Invalid RGB source or task");
    auto result=rgb;
    if(task==EditTask::colorize)for(size_t i=0;i<result.size();i+=3){
        auto gray=uint8_t((19595u*rgb[i]+38470u*rgb[i+1]+7471u*rgb[i+2]+32768u)>>16);
        result[i]=result[i+1]=result[i+2]=gray;
    }
    return result;
}
struct EditTexts {std::string instruction,decoder_text;};
inline EditTexts edit_texts(EditTask task,const std::string& caption){
    if(task==EditTask::colorize)return {"Colorize this black-and-white photo.","Colorize this black-and-white photo."};
    if(!valid_edit_task(task))throw std::runtime_error("Unsupported conditional task");
    if(caption.empty()||caption.size()>8192||std::all_of(caption.begin(),caption.end(),[](char c){return c==' '||c=='\t'||c=='\r'||c=='\n';}))
        throw std::runtime_error("Enter a nonempty caption or style instruction");
    switch(task){
    case EditTask::edge:return {"Generate an image that follows this soft edge map. "+caption,caption};
    case EditTask::depth:return {"Generate an image with this depth map. "+caption,caption};
    case EditTask::style:return {"Edit the image: "+caption,caption};
    default:throw std::runtime_error("Unsupported conditional task");
    }
}
}
