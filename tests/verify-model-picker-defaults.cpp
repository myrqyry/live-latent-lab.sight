#include <obs.h>
#include <obs-module.h>
#include <util/bmem.h>
#include <filesystem>
#include <cstdio>
#include <string>
namespace fs=std::filesystem;
int main(int argc,char**argv){
 if(argc!=4||!obs_startup("en-US",argv[3],nullptr))return 1;
 obs_module_t*m=nullptr;
 if(obs_open_module(&m,argv[1],argv[2])!=MODULE_SUCCESS||!obs_init_module(m))return 2;
 char* raw=obs_module_get_config_path(m,"models"); if(!raw)return 3;
 fs::path expected(raw);bfree(raw);
 auto check=[&](const char* id,const char* key){
   auto* props=obs_get_source_properties(id);
   auto* p=props?obs_properties_get(props,key):nullptr;
   const char* path=p?obs_property_path_default_path(p):nullptr;
   bool ok=path&&expected==fs::path(path)&&fs::is_directory(expected);
   printf("%s %s: %s pass=%d\n",id,key,path?path:"(null)",ok);
   if(props)obs_properties_destroy(props);
   return ok;
 };
 bool ok=check("lll.sight.depth_filter","model_path");
 ok=check("lll.sight.neural_enhance_filter","model_path")&&ok;
 ok=check("lll.sight.native_vrm_source","model_path")&&ok;
 obs_shutdown();return ok?0:4;
}
