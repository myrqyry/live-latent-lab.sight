#include <obs.h>
#include <cstdio>
#include <set>
#include <string_view>
int main(int argc, char** argv)
{
    if (argc != 3 || !obs_startup("en-US", nullptr, nullptr))
        return 2;
    obs_module_t* module = nullptr;
    if (obs_open_module(&module, argv[1], argv[2]) != MODULE_SUCCESS ||
        !obs_init_module(module)) {
        obs_shutdown();
        return 3;
    }
    const char* id = nullptr;
    std::set<std::string_view> inputs, filters;
    for (size_t i = 0; obs_enum_input_types(i, &id); ++i)
        inputs.insert(id);
    for (size_t i = 0; obs_enum_filter_types(i, &id); ++i)
        filters.insert(id);
    const bool ok =
        filters.contains("lll.sight.sd_latent_encoder_filter") &&
        inputs.contains("lll.sight.sd_latent_decoder_source") &&
        inputs.contains("lll.sight.sd_latent_processor_source") &&
        inputs.contains("lll.sight.sd_latent_denoiser_source");
    std::printf("SD_LATENT_IDS_PASS=%d\n", ok);
    obs_shutdown();
    return ok ? 0 : 1;
}
