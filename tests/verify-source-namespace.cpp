#include <obs.h>
#include <cstdio>
#include <set>
#include <string>
using IDs=std::set<std::string>;
static IDs enumerate(){
 IDs ids;const char* id=nullptr;
 for(size_t i=0;obs_enum_input_types(i,&id);++i)ids.insert(id);
 for(size_t i=0;obs_enum_filter_types(i,&id);++i)ids.insert(id);
 return ids;
}
int main(int argc,char**argv){
 if(argc!=5||!obs_startup("en-US",nullptr,nullptr))return 2;
 const auto prior=enumerate();
 obs_module_t* m=nullptr;
 if(obs_open_module(&m,argv[1],argv[2])!=MODULE_SUCCESS||!obs_init_module(m))return 3;
 const auto after=enumerate();const std::string prefix=std::string(argv[3])+".";
 size_t count=0;bool ok=true;
 for(const auto& id:after)if(!prior.count(id)){
  ++count;const auto* display=obs_source_get_display_name(id.c_str());
  const bool good=id.rfind(prefix,0)==0&&display;
  std::printf("%s : %s pass=%d\n",id.c_str(),display?display:"(null)",good);ok&=good;
 }
 ok&=count>=std::stoul(argv[4]);
 std::printf("LLL_NAMESPACE count=%zu pass=%d\n",count,ok);
 obs_shutdown();return ok?0:1;
}
