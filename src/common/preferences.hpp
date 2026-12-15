#pragma once
#include <string>
#include <filesystem>
#include <obs-module.h>
#include <util/bmem.h>
namespace sight_preferences {
inline std::string default_directory(bool runtime=false){
    char* raw=obs_module_config_path(runtime?"runtimes":"models");
    std::string result=raw?raw:"";bfree(raw);
    if(result.empty())return {};
    auto path=std::filesystem::u8path(result);
    if(!path.is_absolute())return {};
    std::error_code ec;
    std::filesystem::create_directories(path,ec);
    ec.clear();
    return std::filesystem::is_directory(path,ec)?result:std::string{};
}
#ifdef SIGHT_WITH_SETTINGS_PAGE
std::string configured_directory(bool runtime=false);
// One optional, installation-wide MediaPipe 1.2.3 path.
std::string managed_mediapipe_runtime();
inline std::string directory(bool runtime=false){auto configured=configured_directory(runtime);return configured.empty()?default_directory(runtime):configured;}
#else
inline std::string directory(bool runtime=false){return default_directory(runtime);}
#endif
inline std::string tracking_runtime_override(){
#ifdef SIGHT_WITH_SETTINGS_PAGE
    return managed_mediapipe_runtime();
#else
    return {};
#endif
}
inline std::string browse(std::string fallback={},bool runtime=false){
 #ifdef SIGHT_WITH_SETTINGS_PAGE
    auto configured=configured_directory(runtime);
    if(!configured.empty())return configured;
#endif
    if(!fallback.empty())return fallback;
    auto owned=default_directory(runtime);
    return owned.empty()?fallback:owned;
}
}
