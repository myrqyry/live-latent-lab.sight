#pragma once
#include <filesystem>
#include <vector>
#include <cstdint>
namespace lll::engines::jeveration {
// Worker-only, bounded input. No implicit resize or auto-orientation.
struct SourceRgb {std::vector<uint8_t> pixels;int width=0,height=0;};
SourceRgb read_dense_rgb(const std::filesystem::path&);
std::vector<uint8_t> read_source_rgb(const std::filesystem::path&);
}
