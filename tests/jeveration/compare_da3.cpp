// Compare the existing deployed DA3 worker on the same source image.
// Its near-white normalized mask is not a metric-depth reference.
#include "core/da3_client.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv){
 try{
  if(argc!=5)throw std::runtime_error("Usage: compare-da3 WORKER MODEL ROOM_392x294_RGB NEW_MASK");
  std::vector<uint8_t> rgb(392*294*3),mask,first;
  std::ifstream f(argv[3],std::ios::binary);
  if(!f.read(reinterpret_cast<char*>(rgb.data()),rgb.size())||f.peek()!=-1)throw std::runtime_error("Invalid input");
  lll::Da3Client client;
  using Clock=std::chrono::steady_clock;
  auto start=Clock::now();
  if(!client.load(argv[1],argv[2]))throw std::runtime_error(client.last_error());
  std::cout<<"DA3_LOAD_MS "<<std::chrono::duration<double,std::milli>(Clock::now()-start).count()<<std::endl;
  for(int i=0;i<4;i++){
   start=Clock::now();
   if(!client.estimate(rgb.data(),392,294,mask))throw std::runtime_error(client.last_error());
   std::cout<<"DA3_RUN_MS "<<i<<" "<<std::chrono::duration<double,std::milli>(Clock::now()-start).count()<<std::endl;
   if(mask.size()!=392*294)throw std::runtime_error("Wrong output size");
   if(!i)first=mask;else if(mask!=first)throw std::runtime_error("Repeat differs");
  }
  client.close();
  auto [mn,mx]=std::minmax_element(mask.begin(),mask.end());
  if(*mn!=0||*mx!=255||std::filesystem::exists(argv[4]))throw std::runtime_error("Degenerate mask or output exists");
  std::ofstream out(argv[4],std::ios::binary);out.write(reinterpret_cast<const char*>(mask.data()),mask.size());
  if(!out)throw std::runtime_error("Output write failed");
  std::cout<<"DA3_ROOM_REPEAT_EXACT=1"<<std::endl;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
