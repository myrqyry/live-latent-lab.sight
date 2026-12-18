#pragma once
#include "jeveration_native.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace lll::engines::jeveration {
struct ExportCancelled : std::runtime_error {
    ExportCancelled():std::runtime_error("Export cancelled"){}
};
inline void check_export_cancel(const Cancelled& cancel){
    if(cancel&&cancel())throw ExportCancelled();
}
// NumPy v1.0, C-order little-endian IEEE float32. Keep the raw typed
// values, not normalized previews or padded GPU normal textures.
inline void write_dense_npy(std::ostream& out,const DensePublication& pub,const Cancelled& cancel){
    static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
    const auto& m=pub.map;
    const int c=pub.task==DenseTask::normal?3:1;
    dense_channels(pub.task);
    if(m.status!=Status::success||!dense_dimensions(m.width,m.height)||m.channels!=c||
       m.values.size()!=size_t(m.width)*m.height*c)
        throw std::runtime_error("Invalid numerical map");
    check_export_cancel(cancel);
    std::string header="{'descr': '<f4', 'fortran_order': False, 'shape': ("+
        std::to_string(m.height)+", "+std::to_string(m.width)+(c==3?", 3":"")+"), }";
    header.append((64-(10+header.size()+1)%64)%64,' ');
    header.push_back('\n');
    const char magic[]={char(0x93),'N','U','M','P','Y',1,0,char(header.size()&255),char(header.size()>>8)};
    out.write(magic,sizeof(magic));out.write(header.data(),header.size());
    std::array<char,64*1024> buffer{};
    for(size_t base=0;base<m.values.size();base+=buffer.size()/4){
        check_export_cancel(cancel);
        const size_t count=std::min(buffer.size()/4,m.values.size()-base);
        for(size_t i=0;i<count;i++){
            float v=m.values[base+i];
            if(!std::isfinite(v)||(pub.task==DenseTask::seg&&(v<0||v>12||std::floor(v)!=v))||
               (pub.task==DenseTask::depth&&v<=0))
                throw std::runtime_error("Invalid numerical map value");
            uint32_t bits=0;std::memcpy(&bits,&v,4);
            for(int b=0;b<4;b++)buffer[i*4+b]=char((bits>>(8*b))&255);
        }
        out.write(buffer.data(),count*4);
        if(!out)throw std::runtime_error("Numerical map write failed");
    }
    check_export_cancel(cancel);
}
// Stage in an exclusively-created sibling directory. Publish with an
// atomic no-replace hard link; never truncate a user file. Unsupported
// filesystems fail explicitly, rather than falling back to a partial copy.
inline void save_dense_npy(const std::filesystem::path& path,const DensePublication& pub,const Cancelled& cancel){
    namespace fs=std::filesystem;
    check_export_cancel(cancel);
    if(path.empty()||path.extension()!=".npy")throw std::runtime_error("Choose a new .npy file");
    auto dest=fs::absolute(path);
    if(!fs::is_directory(dest.parent_path()))throw std::runtime_error("Export directory does not exist");
    if(fs::exists(fs::symlink_status(dest)))throw std::runtime_error("Export file already exists");
    fs::path temporary;
    std::random_device rng;
    for(int attempt=0;attempt<16;attempt++){
        auto candidate=dest.parent_path()/(".sight-npy-"+std::to_string(rng())+"-"+std::to_string(rng()));
        if(fs::create_directory(candidate)){temporary=std::move(candidate);break;}
    }
    if(temporary.empty())throw std::runtime_error("Could not create export staging directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup(){std::error_code ec;fs::remove(path/"map.npy",ec);fs::remove(path,ec);}
    } cleanup{temporary};
    auto staged=temporary/"map.npy";
    std::ofstream out(staged,std::ios::binary|std::ios::trunc);
    if(!out)throw std::runtime_error("Could not open export staging file");
    write_dense_npy(out,pub,cancel);
    out.close();if(!out)throw std::runtime_error("Could not close export staging file");
    check_export_cancel(cancel);
    // Commit point: cancellation after this operation cannot undo the saved file.
    fs::create_hard_link(staged,dest);
}
}
