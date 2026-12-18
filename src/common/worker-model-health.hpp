#pragma once
#include <obs-module.h>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace sight_worker_health {
enum class Issue { None, MissingModel, MissingWorker, StartFailed, FrameFailed, MissingShader };
inline const char* message(Issue issue){
    switch(issue){
        case Issue::MissingModel:return "Selected model file is missing or unreadable.";
        case Issue::MissingWorker:return "Installed worker is missing; check the Sight runtime.";
        case Issue::StartFailed:return "Local worker could not load the model or its runtime. See OBS log.";
        case Issue::FrameFailed:return "Local worker stopped during inference. Original video retained.";
        case Issue::MissingShader:return "Effect shader could not be loaded. Original video retained.";
        default:return "";
    }
}
inline Issue before_start(const std::string&worker,const std::string&model){
    std::error_code ec;
    if(!std::filesystem::is_regular_file(model,ec))return Issue::MissingModel;
    if(!std::filesystem::is_regular_file(worker,ec))return Issue::MissingWorker;
    return Issue::None;
}
struct Snapshot {
    std::string model;
    const char*backend;
    Issue issue;
    bool enabled,ready;
    uint64_t now,output;
    uint64_t max_age;
};
inline const char* phase(const Snapshot&s){
    if(!s.enabled)return "off";
    if(s.model.empty())return "unselected";
    if(s.issue!=Issue::None)return "failed";
    return s.ready?"loaded":"loading";
}
inline const char* health(const Snapshot&s){
    if(!s.enabled||!s.ready||s.issue!=Issue::None)return "unavailable";
    return !s.output||s.now<s.output?"waiting":s.now-s.output<=s.max_age?"recent":"quiet";
}
inline std::string description(const Snapshot&s){
    const auto p=phase(s);
    if(std::string_view(p)=="off")return "Effect disabled.";
    if(std::string_view(p)=="unselected")return "Choose a local model.";
    if(s.issue!=Issue::None)return message(s.issue);
    if(!s.ready)return "Starting local model worker…";
    return std::string(s.backend)+
        (std::string_view(health(s))=="recent"?" · Recent output.":
         s.output?" · No recent output.":" · Waiting for first output.");
}
inline void write(const Snapshot&s,calldata_t*out){
    const auto basename=std::filesystem::path(s.model).filename().string();
    calldata_set_string(out,"phase",phase(s));
    calldata_set_string(out,"health",health(s));
    calldata_set_string(out,"backend",s.ready?s.backend:"");
    calldata_set_string(out,"error",message(s.issue));
    calldata_set_string(out,"model",basename.c_str());
    calldata_set_int(out,"age_ms",s.ready&&s.output&&s.now>=s.output?static_cast<long long>(s.now-s.output):-1);
    calldata_set_float(out,"rate",0);
}
inline constexpr const char* signature=
    "void sight_model_health_v1(out string phase, out string backend, out string health, out string error, out string model, out int age_ms, out float rate)";
template<class Filter,Snapshot (*Read)(Filter*)>
void add(obs_properties_t*props,Filter*f){
    auto*text=obs_properties_add_text(props,"sight_process_health","Status is available on an applied source.",OBS_TEXT_INFO);
    obs_property_text_set_info_word_wrap(text,true);
    if(!f)return;
    obs_property_set_description(text,description(Read(f)).c_str());
    obs_properties_add_button2(props,"sight_process_health_refresh","Refresh model health",
        [](obs_properties_t*p,obs_property_t*,void*d){
            auto*label=obs_properties_get(p,"sight_process_health");
            if(!label||!d)return false;
            obs_property_set_description(label,description(Read(static_cast<Filter*>(d))).c_str());
            return true;
        },f);
}
}
