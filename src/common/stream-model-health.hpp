#pragma once
#include <obs-module.h>
#include <cstdint>
#include <string>

namespace sight_stream_health {
inline constexpr const char* signature =
    "void sight_model_health_v1(out string phase, out string backend, out string health, out string error, out string model, out int age_ms, out float rate)";
struct Snapshot {
    bool online,worker,failed;
    uint64_t age_ms;
    const char* backend;
    std::string stream;
};
inline const char* phase(const Snapshot&s)
{
    return s.online?"loaded":s.failed?"failed":s.worker?"loaded":"idle";
}
inline const char* status(const Snapshot&s)
{
    return s.online?(s.age_ms<500?"recent":"quiet"):s.worker?"waiting":"unavailable";
}
inline std::string description(const Snapshot&s)
{
    std::string result=s.online?(s.age_ms<500?"Output received recently.":"Last output is stale."):
        s.failed?"Last worker or stream operation failed; see OBS log.":s.worker?"Worker running; waiting for output.":"Waiting for input or inactive; no worker is running.";
    if(!s.stream.empty())result+=" Stream: "+s.stream.substr(0,160);
    for(auto& c:result)if(c=='<'||c=='>'||static_cast<unsigned char>(c)<32)c=' ';
    return result;
}
inline void write(const Snapshot&s,calldata_t*out)
{
    calldata_set_string(out,"phase",phase(s));
    calldata_set_string(out,"health",status(s));
    calldata_set_string(out,"backend",s.worker?s.backend:"");
    const auto label=s.stream.empty()?std::string{}:"Stream: "+s.stream.substr(0,160);
    calldata_set_string(out,"model",label.c_str());
    calldata_set_string(out,"error",!s.online&&s.failed?"Last worker or stream operation failed; see OBS log.":"");
    calldata_set_int(out,"age_ms",s.online?static_cast<long long>(s.age_ms):-1);
    calldata_set_float(out,"rate",0);
}
template<class T,Snapshot (*Read)(T*)>
void add(obs_properties_t*props,T*state)
{
    auto*label=obs_properties_add_text(props,"sight_stream_health","Stream health is available on an applied source.",OBS_TEXT_INFO);
    obs_property_text_set_info_word_wrap(label,true);
    if(!state)return;
    obs_property_set_description(label,description(Read(state)).c_str());
    obs_properties_add_button2(props,"sight_stream_health_refresh","Refresh stream health",
        [](obs_properties_t*props,obs_property_t*,void* data){
            auto*target=obs_properties_get(props,"sight_stream_health");
            if(!target||!data)return false;
            obs_property_set_description(target,description(Read(static_cast<T*>(data))).c_str());
            return true;
        },state);
}
}
