#pragma once
#include "jeveration_native.hpp"
namespace lll::engines::jeveration {
// Internal: caller verifies the pinned, immutable checkpoint before calling.
Inputs prepare_verified_prompt(const std::filesystem::path&, const std::string&, uint32_t seed);
Inputs prepare_verified_edit(const std::filesystem::path&, const std::string& instruction, const std::string& decoder_text, uint32_t seed);
std::vector<int64_t> prepare_verified_dense(const std::filesystem::path&,DenseTask);
std::vector<float> patchify_rgb(const std::vector<uint8_t>&);
}
